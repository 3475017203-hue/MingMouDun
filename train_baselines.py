"""横向重型基线对比 + 零样本跨伪造方法泛化评测。

在完全相同的 data/faces 训练集与抗压缩增强策略下，训练主流重型基线：
  * ResNet-50 (~23.5M params)
  * EfficientNet-B0 (~4.0M params)
并统一评测 SF-LiteNet (1.13M) / ResNet-50 / EfficientNet-B0 在：
  1. 同分布测试集（Clean / JPEG30 / Down0.5 / Blur1.0）
  2. 零样本跨伪造方法测试集（未见 inpainting 扩散修复 / text2img 文生图）
  3. 端侧 ONNX FP32 CPU 单帧推理时延与模型磁盘体积
输出：runs/baseline_comparison.json
"""
import glob
import json
import os
import random
import time

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

from mmd.metrics import summarize
from mmd.models.sf_litenet import SFLiteNet
from train_video import FaceSet, list_split, predict

ROOT = os.path.dirname(os.path.abspath(__file__))


def build_baseline(name):
    if name == "resnet50":
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 1))
        return m
    if name == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
        return m
    raise ValueError(name)


class SqueezeWrap(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).squeeze(1)


def train_one(name, epochs=10, bs=48, lr=3e-4):
    out_dir = os.path.join(ROOT, "runs", f"baseline_{name}")
    ckpt = os.path.join(out_dir, "best.pt")
    dev = "cuda"
    model = SqueezeWrap(build_baseline(name)).to(dev)
    if os.path.exists(ckpt):
        print(f"[{name}] loading cached {ckpt}", flush=True)
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        return model

    os.makedirs(out_dir, exist_ok=True)
    tr = list_split(os.path.join(ROOT, "data", "faces"), "train")
    va = list_split(os.path.join(ROOT, "data", "faces"), "val")
    dl = DataLoader(FaceSet(tr, train=True), bs, shuffle=True, num_workers=0, drop_last=True, pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    lossf = nn.BCEWithLogitsLoss()
    best = -1.0
    for ep in range(epochs):
        model.train()
        t0, tl, nb = time.time(), 0.0, 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
            nb += 1
        yv, pv = predict(model, va)
        m = summarize(yv, pv)
        print(f"[{name}] ep={ep+1} loss={tl/nb:.4f} val_AUC={m['AUC']:.4f} val_EER={m['EER']:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if m["AUC"] > best:
            best = m["AUC"]
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    return model


def bench_onnx_cpu(model, onnx_rel_path):
    model_cpu = model.cpu().eval()
    dummy = torch.randn(1, 3, 224, 224)
    os.makedirs(os.path.dirname(onnx_rel_path), exist_ok=True)
    torch.onnx.export(
        model_cpu, dummy, onnx_rel_path,
        input_names=["image"], output_names=["logit"],
        opset_version=17, dynamo=False,
    )
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_rel_path, sess_options=so, providers=["CPUExecutionProvider"])
    inp = dummy.numpy()
    for _ in range(10):
        sess.run(None, {"image": inp})
    ts = []
    for _ in range(60):
        t0 = time.perf_counter()
        sess.run(None, {"image": inp})
        ts.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(ts)
    return {
        "mean_ms": float(arr.mean()),
        "fps": float(1000.0 / arr.mean()),
        "size_mb": float(os.path.getsize(onnx_rel_path) / (1024 * 1024)),
    }


def eval_all(model, name, te, cross_sets):
    model.cuda().eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    out = {"params_M": round(n_params, 3), "in_domain": {}, "cross_manipulation": {}}
    for cname, deg in [("clean", None), ("jpeg30", ("jpeg", 30)), ("down0.5", ("down", 0.5)), ("blur1.0", ("blur", 1.0))]:
        yt, pt = predict(model, te, deg)
        out["in_domain"][cname] = summarize(yt, pt)
    for mname, items in cross_sets.items():
        yt, pt = predict(model, items)
        out["cross_manipulation"][mname] = summarize(yt, pt)
    out["onnx_cpu"] = bench_onnx_cpu(model, f"weights/{name}_fp32.onnx")
    print(f"=== {name} ===", json.dumps({
        "params_M": out["params_M"],
        "clean_AUC": round(out["in_domain"]["clean"]["AUC"] * 100, 2),
        "jpeg30_AUC": round(out["in_domain"]["jpeg30"]["AUC"] * 100, 2),
        "down0.5_AUC": round(out["in_domain"]["down0.5"]["AUC"] * 100, 2),
        "cross": {k: round(v["AUC"] * 100, 2) for k, v in out["cross_manipulation"].items()},
        "cpu_ms": round(out["onnx_cpu"]["mean_ms"], 2),
        "size_mb": round(out["onnx_cpu"]["size_mb"], 2),
    }), flush=True)
    return out


def main():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    te = list_split(os.path.join(ROOT, "data", "faces"), "test")
    reals = [(p, 0) for p, y in te if y == 0]
    cross_sets = {}
    for mname in ("inpainting", "text2img"):
        fakes = sorted(glob.glob(os.path.join(ROOT, "data", "cross_eval", mname, "*.jpg")))
        if fakes:
            cross_sets[mname] = reals[: len(fakes)] + [(p, 1) for p in fakes]

    results = {}
    # 1. SF-LiteNet (Ours)
    sf = SFLiteNet("dual", pretrained=False)
    sf.load_state_dict(torch.load(os.path.join(ROOT, "runs", "video_dual", "best.pt"), map_location="cpu"))
    results["sf_litenet"] = eval_all(sf, "sf_litenet_cmp", te, cross_sets)

    # 2. EfficientNet-B0
    eff = train_one("efficientnet_b0", epochs=10, bs=48, lr=4e-4)
    results["efficientnet_b0"] = eval_all(eff, "efficientnet_b0", te, cross_sets)

    # 3. ResNet-50
    res50 = train_one("resnet50", epochs=10, bs=32, lr=3e-4)
    results["resnet50"] = eval_all(res50, "resnet50", te, cross_sets)

    out_path = os.path.join(ROOT, "runs", "baseline_comparison.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Saved", out_path, flush=True)


if __name__ == "__main__":
    main()
