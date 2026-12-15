"""训练 / 评测 SF-LiteNet（视频换脸鉴伪分支）。

用法：
  python train_video.py --mode dual            # 双流 + 抗压缩增强（完整模型）
  python train_video.py --mode spatial         # 消融：仅空域流
  python train_video.py --mode freq            # 消融：仅频域流
  python train_video.py --mode dual --no-aug   # 消融：去掉抗压缩增强
"""
import argparse
import glob
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from mmd.metrics import summarize
from mmd.models.sf_litenet import SFLiteNet

ROOT = os.path.dirname(os.path.abspath(__file__))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def jpeg(img, q):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def degrade(img, kind, level):
    """测试期退化：模拟实时通话中的码率压缩 / 分辨率下降 / 模糊。"""
    if kind == "jpeg":
        return jpeg(img, level)
    if kind == "down":
        h, w = img.shape[:2]
        s = cv2.resize(img, (int(w * level), int(h * level)), interpolation=cv2.INTER_AREA)
        return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), level)
    return img


def self_blend_fake(img):
    """SBI（Self-Blended Image）自混合伪造增强：在真实人脸上合成换脸融合边界与色差/分辨率伪影。"""
    h, w = img.shape[:2]
    src = img.astype(np.float32)

    # 1. 几何微扰（模拟换脸对齐误差）
    ang = random.uniform(-5.0, 5.0)
    sc = random.uniform(0.94, 1.06)
    tx, ty = random.uniform(-5.0, 5.0), random.uniform(-5.0, 5.0)
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, sc)
    M[0, 2] += tx
    M[1, 2] += ty
    src = cv2.warpAffine(src, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # 2. 肤色/光照/通道微偏（模拟换脸颜色迁移不完美）
    if random.random() < 0.85:
        gain = np.array([random.uniform(0.88, 1.12) for _ in range(3)], np.float32)
        bias = np.array([random.uniform(-14, 14) for _ in range(3)], np.float32)
        src = np.clip(src * gain + bias, 0, 255)

    # 3. 清晰度/分辨率失配（模拟生成人脸与原图高频差异）
    if random.random() < 0.7:
        s = random.uniform(0.45, 0.85)
        small = cv2.resize(src, (max(16, int(w * s)), max(16, int(h * s))), interpolation=cv2.INTER_AREA)
        src = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    elif random.random() < 0.4:
        src = cv2.GaussianBlur(src, (0, 0), random.uniform(0.5, 1.5))

    # 4. 构造不规则羽化面部掩膜（覆盖五官/全脸不同区域）
    mask = np.zeros((h, w), np.float32)
    cx = int(w * random.uniform(0.45, 0.55))
    cy = int(h * random.uniform(0.46, 0.56))
    rx = int(w * random.uniform(0.20, 0.34))
    ry = int(h * random.uniform(0.24, 0.38))
    cv2.ellipse(mask, (cx, cy), (rx, ry), random.uniform(-12, 12), 0, 360, 1.0, -1)
    # 随机局部遮挡/边缘扰动，避免模型死记固定椭圆
    if random.random() < 0.5:
        k = random.choice([15, 21, 31])
        noise = cv2.GaussianBlur(np.random.rand(h, w).astype(np.float32), (k, k), 0)
        mask = np.clip(mask * (0.75 + 0.5 * noise), 0.0, 1.0)
    blur_sigma = random.uniform(4.0, 14.0)
    mask = cv2.GaussianBlur(mask, (0, 0), blur_sigma)[..., None]

    out = src * mask + img.astype(np.float32) * (1.0 - mask)
    return np.clip(out, 0, 255).astype(np.uint8)


def augment(img):
    """抗压缩增强：随机重压缩、降采样、模糊、亮度对比度扰动、翻转、轻微裁剪。"""
    if random.random() < 0.5:
        img = img[:, ::-1]
    if random.random() < 0.5:
        s = random.uniform(0.80, 1.0)
        h, w = img.shape[:2]
        ch, cw = int(h * s), int(w * s)
        y, x = random.randint(0, h - ch), random.randint(0, w - cw)
        img = cv2.resize(np.ascontiguousarray(img[y:y + ch, x:x + cw]), (w, h))
    if random.random() < 0.3:
        img = degrade(img, "down", random.uniform(0.35, 0.8))
    if random.random() < 0.2:
        img = degrade(img, "blur", random.uniform(0.3, 1.5))
    if random.random() < 0.3:
        a, b = random.uniform(0.75, 1.25), random.uniform(-25, 25)
        img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    if random.random() < 0.7:
        img = jpeg(np.ascontiguousarray(img), random.randint(30, 100))
    return np.ascontiguousarray(img)


def to_tensor(img_bgr):
    x = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def list_split(root, split):
    items = []
    for lab, y in (("real", 0), ("fake", 1)):
        items += [(p, y) for p in sorted(glob.glob(os.path.join(root, split, lab, "*.jpg")))]
    return items


class FaceSet(Dataset):
    def __init__(self, items, train=False, deg=None, sbi_prob=0.0):
        self.items, self.train, self.deg, self.sbi_prob = items, train, deg, sbi_prob

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img.shape[0] != 224 or img.shape[1] != 224:
            img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        if self.train:
            if y == 0 and self.sbi_prob > 0 and random.random() < self.sbi_prob:
                img = self_blend_fake(img)
                y = 1
            img = augment(img)
        elif self.deg is not None:
            img = degrade(img, *self.deg)
        return to_tensor(img), torch.tensor(y, dtype=torch.float32)


@torch.no_grad()
def predict(model, items, deg=None, bs=128, dev="cuda"):
    dl = DataLoader(FaceSet(items, False, deg), bs, shuffle=False, num_workers=0)
    model.eval()
    ys, ps = [], []
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.sigmoid(model(x.to(dev, non_blocking=True)).float())
        ys.append(y.numpy())
        ps.append(p.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="dual")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "faces"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--sbi-prob", type=float, default=0.0)
    ap.add_argument("--extra-fakes", nargs="*", default=[])
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tag = args.tag or f"video_{args.mode}{'_noaug' if args.no_aug else ''}"
    out_dir = os.path.join(ROOT, "runs", tag)
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda"

    tr, va, te = (list_split(args.data, s) for s in ("train", "val", "test"))
    for d in args.extra_fakes:
        d_abs = d if os.path.isabs(d) else os.path.join(ROOT, d)
        imgs = sorted(glob.glob(os.path.join(d_abs, "*.jpg")) + glob.glob(os.path.join(d_abs, "*.png")))
        if not imgs:
            continue
        rng = random.Random(args.seed)
        rng.shuffle(imgs)
        n_tr = int(len(imgs) * 0.8)
        tr += [(p, 1) for p in imgs[:n_tr]]
        va += [(p, 1) for p in imgs[n_tr:]]
    if args.sbi_prob > 0 or args.extra_fakes:
        # 平衡真/假样本数（同时补偿 SBI 把部分 real 转为 fake 带来的比例变化）
        reals = [it for it in tr if it[1] == 0]
        fakes = [it for it in tr if it[1] == 1]
        if reals and fakes:
            target_reals = int(round(len(fakes) / max(1e-6, 1.0 - 2.0 * args.sbi_prob))) if args.sbi_prob < 0.45 else len(fakes) * 2
            while len(reals) < target_reals:
                reals.append(random.choice(reals))
            tr = reals[:target_reals] + fakes
            random.shuffle(tr)
    print(f"[{tag}] train {len(tr)} (sbi={args.sbi_prob}) val {len(va)} test {len(te)}", flush=True)
    dl = DataLoader(FaceSet(tr, train=not args.no_aug, sbi_prob=args.sbi_prob), args.bs, shuffle=True, num_workers=0,
                    drop_last=True, pin_memory=True)

    model = SFLiteNet(args.mode, pretrained=True).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    backbone = [p for n, p in model.named_parameters() if n.startswith("spatial.")]
    others = [p for n, p in model.named_parameters() if not n.startswith("spatial.")]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.lr * 0.5}, {"params": others, "lr": args.lr}],
                            weight_decay=1e-4)
    total = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.5, args.lr], total_steps=total,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler()
    lossf = nn.BCEWithLogitsLoss()
    hist, best = [], -1
    for ep in range(args.epochs):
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
        rec = {"epoch": ep + 1, "train_loss": tl / nb, "val_AUC": m["AUC"], "val_ACC": m["ACC"],
               "val_EER": m["EER"], "time_s": time.time() - t0}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if m["AUC"] > best:
            best = m["AUC"]
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt"), map_location=dev))
    results = {"tag": tag, "params_M": n_params / 1e6, "history": hist, "test": {}}
    conds = [("clean", None), ("jpeg90", ("jpeg", 90)), ("jpeg70", ("jpeg", 70)), ("jpeg50", ("jpeg", 50)),
             ("jpeg30", ("jpeg", 30)), ("down0.5", ("down", 0.5)), ("down0.35", ("down", 0.35)),
             ("blur1.0", ("blur", 1.0))]
    for name, deg in conds:
        yt, pt = predict(model, te, deg)
        results["test"][name] = summarize(yt, pt)
        if name == "clean":
            np.savez(os.path.join(out_dir, "test_scores.npz"), y=yt, p=pt)
        print(name, json.dumps(results["test"][name]), flush=True)
    xs = os.path.join(ROOT, "data", "faces_cross")
    if os.path.isdir(xs):
        items = list_split(xs, "test")
        if items:
            yt, pt = predict(model, items)
            results["cross_dataset"] = summarize(yt, pt)
            np.savez(os.path.join(out_dir, "cross_scores.npz"), y=yt, p=pt)
            print("cross", json.dumps(results["cross_dataset"]), flush=True)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
