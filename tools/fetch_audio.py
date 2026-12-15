"""按需流式抽取 ASVspoof 2019 LA 语音子集（train / dev / eval）。

确保 train/dev 均匀覆盖全部 6 种已知攻击类型 (A01-A06)，
eval 覆盖 13 种未见攻击类型 (A07-A19)，用于严谨评测泛化能力。
"""
import csv
import io
import os
import sys

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "asv")

TARGETS = {
    "train": ("train", 1200, 200, ["A01", "A02", "A03", "A04", "A05", "A06"]),
    "validation": ("dev", 350, 60, ["A01", "A02", "A03", "A04", "A05", "A06"]),
    "test": ("eval", 400, 600, None),
}


def decode_audio(item):
    a = item["audio"]
    if isinstance(a, dict) and "bytes" in a and a["bytes"] is not None:
        wav, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
    else:
        wav, sr = np.asarray(a["array"], dtype=np.float32), int(a["sampling_rate"])
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        n = int(round(len(wav) * 16000 / sr))
        wav = np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype(np.float32)
    return wav


def fetch_balanced(hf_split, local_split, n_bona, per_atk, attacks):
    dst_dir = os.path.join(OUT, local_split)
    os.makedirs(dst_dir, exist_ok=True)
    # 复用已保存的 bonafide
    rows = []
    c_b = 0
    for i in range(1, n_bona + 1):
        fn = f"bonafide_{i:05d}.wav"
        if os.path.exists(os.path.join(dst_dir, fn)):
            rows.append({"file": fn, "label": "bonafide", "attack": "-"})
            c_b += 1

    atk_counts = {a: 0 for a in attacks}
    c_s = 0
    ds = load_dataset("Bisher/ASVspoof_2019_LA", split=hf_split, streaming=True)
    try:
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception:
        pass

    for idx, row in enumerate(ds):
        lbl = str(row.get("key", row.get("label", ""))).lower()
        atk = str(row.get("system_id", row.get("attack", "-")))
        is_bona = ("bonafide" in lbl) or (lbl == "0")
        if is_bona:
            if c_b >= n_bona:
                continue
            c_b += 1
            fn = f"bonafide_{c_b:05d}.wav"
            sf.write(os.path.join(dst_dir, fn), decode_audio(row), 16000, subtype="PCM_16")
            rows.append({"file": fn, "label": "bonafide", "attack": "-"})
        else:
            if atk not in atk_counts or atk_counts[atk] >= per_atk:
                continue
            atk_counts[atk] += 1
            c_s += 1
            fn = f"spoof_{atk}_{atk_counts[atk]:04d}.wav"
            sf.write(os.path.join(dst_dir, fn), decode_audio(row), 16000, subtype="PCM_16")
            rows.append({"file": fn, "label": "spoof", "attack": atk})
            if c_s % 200 == 0:
                print(f"  [{local_split}] spoof={c_s} {atk_counts} (scanned {idx+1})", flush=True)
        if c_b >= n_bona and all(v >= per_atk for v in atk_counts.values()):
            break

    meta_path = os.path.join(dst_dir, "meta.csv")
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "attack"])
        w.writeheader()
        w.writerows(rows)
    print(f"[{local_split}] balanced done: bonafide={c_b}, spoof={atk_counts}", flush=True)


def main():
    for sp in (sys.argv[1:] or ["train", "validation"]):
        local_sp, nb, pa, atks = TARGETS[sp]
        fetch_balanced(sp, local_sp, nb, pa, atks)


if __name__ == "__main__":
    main()
