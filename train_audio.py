"""训练 / 评测 RawAudio-Lite（语音克隆 / TTS 伪造检测分支）。

数据：data/asv/{train,dev,eval}/meta.csv，列 = file,label(bonafide/spoof),attack
  * train/dev：ASVspoof2019 LA 训练/开发集子集（攻击 A01–A06）
  * eval     ：评测集子集（含训练未见攻击 A07–A19，检验泛化）
用法：python train_audio.py --mode dual|mel|raw
"""
import argparse
import csv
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
from mmd.models.rawaudio_lite import RawAudioLite

ROOT = os.path.dirname(os.path.abspath(__file__))
SEG = 64000  # 4 秒 @16kHz


def load_meta(split):
    d = os.path.join(ROOT, "data", "asv", split)
    p = os.path.join(d, "meta.csv")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [(os.path.join(d, r["file"]), 1 if r["label"] == "spoof" else 0, r.get("attack", "-"))
                for r in csv.DictReader(f)]


def fix_len(w, train):
    if len(w) >= SEG:
        s = random.randint(0, len(w) - SEG) if train else 0
        return w[s:s + SEG]
    reps = int(np.ceil(SEG / max(len(w), 1)))
    return np.tile(w, reps)[:SEG]


def codec_like(w):
    """通话信道模拟：随机带限（8kHz 窄带电话）、加噪、增益变化。"""
    if random.random() < 0.3:  # 窄带：先降到 8k 再升回 16k
        w = np.interp(np.arange(0, len(w), 2), np.arange(len(w)), w)
        w = np.interp(np.arange(len(w) * 2) / 2, np.arange(len(w)), w).astype(np.float32)
    if random.random() < 0.3:
        snr = random.uniform(15, 40)
        p = np.mean(w ** 2) + 1e-9
        w = w + np.random.randn(len(w)).astype(np.float32) * np.sqrt(p / 10 ** (snr / 10))
    if random.random() < 0.5:
        w = w * random.uniform(0.3, 1.0)
    return w.astype(np.float32)


class AudioSet(Dataset):
    def __init__(self, items, train=False, cache=None):
        self.items, self.train = items, train
        self.cache = cache

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y, _ = self.items[i]
        w, sr = sf.read(p, dtype="float32")
        if w.ndim > 1:
            w = w.mean(1)
        w = fix_len(w, self.train)
        if self.train:
            w = codec_like(w)
        return torch.from_numpy(np.ascontiguousarray(w)), torch.tensor(y, dtype=torch.float32)


@torch.no_grad()
def predict(model, items, bs=64, dev="cuda"):
    dl = DataLoader(AudioSet(items), bs, shuffle=False, num_workers=0)
    model.eval()
    ys, ps = [], []
    for x, y in dl:
        p = torch.sigmoid(model(x.to(dev)).float())
        ys.append(y.numpy())
        ps.append(p.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="dual")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    tag = f"audio_{args.mode}"
    out = os.path.join(ROOT, "runs", tag)
    os.makedirs(out, exist_ok=True)
    dev = "cuda"
    tr, dv, ev = load_meta("train"), load_meta("dev"), load_meta("eval")
    print(f"[{tag}] train {len(tr)} dev {len(dv)} eval {len(ev)}", flush=True)

    # 类别不平衡（spoof 远多于 bonafide）：加权采样
    ys = np.array([y for _, y, _ in tr])
    w = np.where(ys == 1, 0.5 / ys.mean(), 0.5 / (1 - ys.mean()))
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(tr), replacement=True)
    dl = DataLoader(AudioSet(tr, train=True), args.bs, sampler=sampler, num_workers=0,
                    drop_last=True, pin_memory=True)
    model = RawAudioLite(args.mode).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(dl), pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss()
    hist, best = [], 9
    for ep in range(args.epochs):
        model.train()
        t0, tl, nb = time.time(), 0.0, 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tl += loss.item()
            nb += 1
        yv, pv = predict(model, dv)
        m = summarize(yv, pv)
        rec = {"epoch": ep + 1, "train_loss": tl / nb, "dev_EER": m["EER"], "dev_AUC": m["AUC"],
               "time_s": time.time() - t0}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if m["EER"] < best:
            best = m["EER"]
            torch.save(model.state_dict(), os.path.join(out, "best.pt"))
    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=dev))
    res = {"tag": tag, "params_M": n_params / 1e6, "history": hist}
    yd, pd_ = predict(model, dv)
    res["dev"] = summarize(yd, pd_)
    np.savez(os.path.join(out, "dev_scores.npz"), y=yd, p=pd_)
    if ev:
        ye, pe = predict(model, ev)
        res["eval"] = summarize(ye, pe)
        np.savez(os.path.join(out, "eval_scores.npz"), y=ye, p=pe, attack=np.array([a for _, _, a in ev]))
        # 分攻击类型 EER（每类攻击 vs 全部真实语音）
        att = np.array([a for _, _, a in ev])
        per = {}
        for a in sorted(set(att) - {"-"}):
            msk = (att == a) | (ye == 0)
            if (att == a).sum() >= 10:
                per[a] = summarize(ye[msk], pe[msk])["EER"]
        res["eval_per_attack_EER"] = per
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, ensure_ascii=False), flush=True)
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
