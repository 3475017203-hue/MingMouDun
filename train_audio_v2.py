"""训练 RawAudio-Lite v2（SE + ASP + SpecAugment + RawBoost 信道增强 + Label Smoothing）。

自动导出 ONNX 并保存至 weights/rawaudio_lite_v2_fp32.onnx 与 runs/audio_v2_dual/results.json。
"""
import argparse
import json
import os
import random
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from mmd.metrics import summarize
from mmd.models.rawaudio_lite_v2 import RawAudioLiteV2
from train_audio import SEG, fix_len, load_meta

ROOT = os.path.dirname(os.path.abspath(__file__))


def rawboost_aug(w):
    """轻量级 RawBoost 风格通话信道增强：预加重滤波 + 带限 + 随机卷积平滑 + 加噪 + 增益。"""
    if random.random() < 0.35:  # 随机预加重/去加重（改变频谱倾斜，防过拟合录音设备）
        alpha = random.uniform(-0.4, 0.6)
        w = np.append(w[0], w[1:] - alpha * w[:-1]).astype(np.float32)
    if random.random() < 0.30:  # 8kHz 窄带电话模拟
        w = np.interp(np.arange(0, len(w), 2), np.arange(len(w)), w)
        w = np.interp(np.arange(len(w) * 2) / 2, np.arange(len(w)), w).astype(np.float32)
    if random.random() < 0.35:  # 随机短 FIR 卷积失真
        k = np.random.randn(5).astype(np.float32)
        k[2] += 3.0
        k /= (np.abs(k).sum() + 1e-6)
        w = np.convolve(w, k, mode="same").astype(np.float32)
    if random.random() < 0.40:  # 加性高斯噪声
        snr = random.uniform(12, 38)
        p = np.mean(w ** 2) + 1e-9
        w = w + np.random.randn(len(w)).astype(np.float32) * np.sqrt(p / 10 ** (snr / 10))
    if random.random() < 0.50:
        w = w * random.uniform(0.25, 1.0)
    return w.astype(np.float32)


class AudioSetV2(Dataset):
    def __init__(self, items, train=False):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y, _ = self.items[i]
        w, _ = sf.read(p, dtype="float32")
        if w.ndim > 1:
            w = w.mean(1)
        w = fix_len(w, self.train)
        if self.train:
            w = rawboost_aug(w)
        return torch.from_numpy(np.ascontiguousarray(w)), torch.tensor(y, dtype=torch.float32)


@torch.no_grad()
def predict(model, items, bs=64, dev="cuda"):
    dl = DataLoader(AudioSetV2(items, False), bs, shuffle=False, num_workers=0)
    model.eval()
    ys, ps = [], []
    for x, y in dl:
        p = torch.sigmoid(model(x.to(dev)).float())
        ys.append(y.numpy())
        ps.append(p.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out = os.path.join(ROOT, "runs", "audio_v2_dual")
    os.makedirs(out, exist_ok=True)
    dev = "cuda"
    tr, dv, ev = load_meta("train"), load_meta("dev"), load_meta("eval")
    print(f"[audio_v2_dual] train {len(tr)} dev {len(dv)} eval {len(ev)}", flush=True)

    ys = np.array([y for _, y, _ in tr])
    w = np.where(ys == 1, 0.5 / ys.mean(), 0.5 / (1 - ys.mean()))
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(tr), replacement=True)
    dl = DataLoader(AudioSetV2(tr, True), args.bs, sampler=sampler, num_workers=0, drop_last=True, pin_memory=True)

    model = RawAudioLiteV2("dual").to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(dl), pct_start=0.12)
    lossf = nn.BCEWithLogitsLoss()

    hist, best = [], 9.0
    for ep in range(args.epochs):
        model.train()
        t0, tl, nb = time.time(), 0.0, 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            y_smooth = y * 0.94 + 0.03  # Label Smoothing 0.06
            loss = lossf(model(x), y_smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tl += loss.item()
            nb += 1
        yv, pv = predict(model, dv)
        m = summarize(yv, pv)
        rec = {"epoch": ep + 1, "train_loss": tl / nb, "dev_EER": m["EER"], "dev_AUC": m["AUC"], "time_s": time.time() - t0}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if m["EER"] < best:
            best = m["EER"]
            torch.save(model.state_dict(), os.path.join(out, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=dev))
    res = {"tag": "audio_v2_dual", "params_M": n_params / 1e6, "history": hist}
    yd, pd_ = predict(model, dv)
    res["dev"] = summarize(yd, pd_)
    np.savez(os.path.join(out, "dev_scores.npz"), y=yd, p=pd_)
    ye, pe = predict(model, ev)
    res["eval"] = summarize(ye, pe)
    np.savez(os.path.join(out, "eval_scores.npz"), y=ye, p=pe, attack=np.array([a for _, _, a in ev]))
    att = np.array([a for _, _, a in ev])
    per = {}
    for a in sorted(set(att) - {"-"}):
        msk = (att == a) | (ye == 0)
        if (att == a).sum() >= 10:
            per[a] = summarize(ye[msk], pe[msk])["EER"]
    res["eval_per_attack_EER"] = per
    print("FINAL V2:", json.dumps({k: v for k, v in res.items() if k != "history"}, ensure_ascii=False), flush=True)
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    # 导出 ONNX FP32
    model.cpu().eval()
    dummy = torch.randn(1, SEG)
    torch.onnx.export(model, dummy, "weights/rawaudio_lite_v2_fp32.onnx",
                      input_names=["audio"], output_names=["logit"],
                      dynamic_axes={"audio": {0: "batch"}, "logit": {0: "batch"}},
                      opset_version=17, dynamo=False)
    print("Exported weights/rawaudio_lite_v2_fp32.onnx", flush=True)


if __name__ == "__main__":
    main()
