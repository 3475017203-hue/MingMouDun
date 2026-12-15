"""DeepFakeFace 子集 → 224x224 人脸裁剪，按身份桶划分 train/val/test。

真假图成对（insight 换脸以 wiki 原图为目标），因此用真实图检测到的人脸框
同时裁剪真/假两张图，保证几何一致，模型只能依靠面部内容差异判别。
两类统一以 JPEG q=95 保存，避免编码差异成为“捷径特征”。
"""
import glob
import os
import sys

import cv2
import numpy as np
from tqdm import tqdm


def imread_u(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(path, img, q=95):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        buf.tofile(path)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmd.face import FaceDetector, crop_face

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "dff")
DST = os.path.join(ROOT, "data", "faces")


def main():
    det = FaceDetector(0.6)
    folders = sorted(os.listdir(os.path.join(SRC, "real")))
    n = len(folders)
    n_tr, n_va = int(n * 0.7), int(n * 0.15)
    split_of = {f: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test") for i, f in enumerate(folders)}
    stats = {}
    for folder in folders:
        sp = split_of[folder]
        for rp in tqdm(sorted(glob.glob(os.path.join(SRC, "real", folder, "*.jpg"))), desc=folder):
            name = os.path.basename(rp)
            fp = os.path.join(SRC, "fake", folder, name)
            if not os.path.exists(fp):
                continue
            real, fake = imread_u(rp), imread_u(fp)
            if real is None or fake is None:
                continue
            r_faces = det.detect(real)
            f_faces = det.detect(fake)
            if not r_faces or not f_faces:
                stats["noface"] = stats.get("noface", 0) + 1
                continue
            for lab, img, box in (("real", real, r_faces[0]), ("fake", fake, f_faces[0])):
                crop, _ = crop_face(img, box, 1.3, 224)
                out = os.path.join(DST, sp, lab, f"{folder}_{name}")
                os.makedirs(os.path.dirname(out), exist_ok=True)
                imwrite_u(out, crop, 95)
            stats[sp] = stats.get(sp, 0) + 1
    print("pairs per split:", stats)


if __name__ == "__main__":
    main()
