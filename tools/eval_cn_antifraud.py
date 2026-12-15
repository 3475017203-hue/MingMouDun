"""中科院自动化所 CFAD（Chinese Fake Audio Detection）中文伪造语音零样本跨语种专项评测。

直接从 CFAD 未见测试分片抽取：
  * 分片 13 (test_unseen_clean/real_clean/magicconversa)：100 条中文真实对话人声
  * 分片 10 (test_unseen_clean/fake_clean/fasthifigan)  ：100 条中文神经声码器伪造语音
在不经任何中文微调的严格零样本条件下评测 RawAudio-Lite v2，并保存样本供 Demo 现场演示。
"""
import io
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmd.metrics import summarize
from mmd.models.rawaudio_lite_v2 import RawAudioLiteV2
from train_audio import fix_len

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "cfad_cn")


def fetch_shard(shard_idx, sub, prefix, n=100):
    d = os.path.join(OUT, sub)
    os.makedirs(d, exist_ok=True)
    existing = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".wav"))
    if len(existing) >= n:
        return existing[:n]
    ds = load_dataset(
        "SpeechAntiSpoofingBenchmarks/CFAD",
        data_files=f"data/test-{shard_idx:05d}-of-00014.parquet",
        split="train",
        streaming=True,
    )
    ds = ds.cast_column("audio", Audio(decode=False))
    paths = list(existing)
    for row in ds:
        if len(paths) >= n:
            break
        a = row["audio"]
        if isinstance(a, dict) and a.get("bytes"):
            w, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        else:
            w, sr = np.asarray(a["array"], dtype=np.float32), int(a["sampling_rate"])
        if w.ndim > 1:
            w = w.mean(1)
        if sr != 16000:
            m = int(round(len(w) * 16000 / sr))
            w = np.interp(np.linspace(0, len(w) - 1, m), np.arange(len(w)), w).astype(np.float32)
        p = os.path.join(d, f"{prefix}_{len(paths)+1:04d}.wav")
        sf.write(p, w, 16000, subtype="PCM_16")
        paths.append(p)
    print(f"[CFAD {sub}] ready: {len(paths)} files", flush=True)
    return paths


@torch.no_grad()
def main():
    reals = fetch_shard(13, "real", "cfad_real", 100)
    fakes = fetch_shard(10, "fake", "cfad_fake", 100)

    ckpt = os.path.join(ROOT, "runs", "audio_v2_dual", "best.pt")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = RawAudioLiteV2("dual").to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.eval()

    ys, ps = [], []
    for lab, plist in ((0, reals), (1, fakes)):
        for p in plist:
            w, _ = sf.read(p, dtype="float32")
            w = fix_len(w, False)
            prob = float(torch.sigmoid(model(torch.from_numpy(w).unsqueeze(0).to(dev))).item())
            ys.append(lab)
            ps.append(prob)

    res = summarize(ys, ps)
    res["dataset"] = "CFAD Unseen (MagicConversa Real vs FastHiFiGAN Fake)"
    res["tts_recall_at_0.5"] = float(np.mean([p >= 0.5 for y, p in zip(ys, ps) if y == 1]))
    res["real_specificity_at_0.5"] = float(np.mean([p < 0.5 for y, p in zip(ys, ps) if y == 0]))
    out_p = os.path.join(ROOT, "runs", "cn_antifraud_results.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("CFAD Zero-Shot Results:", json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
