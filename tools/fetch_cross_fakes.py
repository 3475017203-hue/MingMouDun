"""按需抽取未见伪造类型（inpainting 扩散修复 / text2img 文生图）构建零样本跨方法泛化测试集。

只抽 2 个子桶（与 test 集相同的身份桶 10, 11，或任意 2 个连续桶约 600 张），
独立使用 YuNet 检测对齐裁剪为 224x224 JPEG Q=95，与 test/real 构成严格零样本跨伪造评测。
"""
import os
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmd.face import FaceDetector, crop_face
from remote_io import RemoteFile

BASE = "https://huggingface.co/datasets/OpenRL/DeepFakeFace/resolve/main/{}.zip"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "cross_eval")


def fetch_and_crop(part, max_images=400):
    dst_dir = os.path.join(OUT, part)
    if os.path.isdir(dst_dir) and len(os.listdir(dst_dir)) >= max_images * 0.8:
        print(f"[{part}] already exists ({len(os.listdir(dst_dir))}), skip", flush=True)
        return
    os.makedirs(dst_dir, exist_ok=True)
    det = FaceDetector(0.6)
    f = RemoteFile(BASE.format(part), block=4 << 20, max_cache_blocks=8)
    z = zipfile.ZipFile(f)
    infos = sorted([i for i in z.infolist() if not i.is_dir()], key=lambda x: x.header_offset)
    saved = 0
    for info in infos:
        if saved >= max_images:
            break
        raw = z.read(info)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        faces = det.detect(img)
        if not faces:
            continue
        crop, _ = crop_face(img, faces[0], 1.3, 224)
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if ok:
            buf.tofile(os.path.join(dst_dir, f"{part}_{saved:04d}.jpg"))
            saved += 1
        if saved % 100 == 0 and saved > 0:
            print(f"  [{part}] saved {saved}/{max_images} (fetched {f.bytes_fetched/1e6:.1f}MB)", flush=True)
    print(f"[{part}] done: {saved} aligned faces", flush=True)


if __name__ == "__main__":
    for p in ("inpainting", "text2img"):
        fetch_and_crop(p, max_images=400)
