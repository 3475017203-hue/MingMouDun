"""按需抽取 OpenRL/DeepFakeFace 子集（wiki=真实, insight=InsightFace 换脸）。

优先复用已下载的 fake 子目录，补齐对应的 real 子目录，实现真假一一配对。
"""
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(__file__))
from remote_io import RemoteFile

BASE = "https://huggingface.co/datasets/OpenRL/DeepFakeFace/resolve/main/{}.zip"
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "dff")


def main():
    fake_dir = os.path.join(OUT, "fake")
    if len(sys.argv) > 1 and sys.argv[1] == "--match-existing" and os.path.isdir(fake_dir):
        target_folders = sorted(d for d in os.listdir(fake_dir) if os.path.isdir(os.path.join(fake_dir, d)))
        parts = [("wiki", "real")]
    else:
        n_folders = int(sys.argv[1]) if len(sys.argv) > 1 else 8
        target_folders = None
        parts = [("insight", "fake"), ("wiki", "real")]

    for part, label in parts:
        f = RemoteFile(BASE.format(part), block=4 << 20, max_cache_blocks=8)
        z = zipfile.ZipFile(f)
        infos = [i for i in z.infolist() if not i.is_dir()]
        if target_folders is None:
            # 按 zip 偏移顺序取前 n_folders 个桶（连续存储，减少跳转）
            seen = []
            for i in sorted(infos, key=lambda x: x.header_offset):
                fld = i.filename.split("/")[1]
                if fld not in seen:
                    seen.append(fld)
                if len(seen) >= n_folders:
                    break
            target_folders = seen
        sel = sorted([i for i in infos if i.filename.split("/")[1] in target_folders],
                     key=lambda i: i.header_offset)
        print(part, "folders", target_folders, "files", len(sel), flush=True)
        for k, info in enumerate(sel):
            _, folder, name = info.filename.split("/")
            # 若只补齐已有 fake 对应的 real
            if label == "real" and os.path.isdir(fake_dir):
                if not os.path.exists(os.path.join(fake_dir, folder, name)):
                    continue
            dst = os.path.join(OUT, label, folder, name)
            if os.path.exists(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            data = z.read(info)
            with open(dst, "wb") as fo:
                fo.write(data)
            if k % 300 == 0:
                print(f"  {part} {k}/{len(sel)} fetched {f.bytes_fetched/1e6:.1f}MB", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
