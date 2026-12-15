"""人脸检测与对齐裁剪（OpenCV YuNet，端侧轻量，~230KB 模型）。"""
import os
import urllib.request

import cv2
import numpy as np

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YUNET_PATH = os.path.join(ROOT, "weights", "face_detection_yunet_2023mar.onnx")


def ensure_yunet():
    if not os.path.exists(YUNET_PATH):
        os.makedirs(os.path.dirname(YUNET_PATH), exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
    return YUNET_PATH


class FaceDetector:
    def __init__(self, score_thr=0.7):
        p = ensure_yunet()
        try:
            with open(p, "rb") as f:
                buf = f.read()
            self.det = cv2.FaceDetectorYN.create("onnx", buf, b"", (320, 320), score_thr, 0.3, 50)
        except Exception:
            self.det = cv2.FaceDetectorYN.create(os.path.relpath(p), "", (320, 320), score_thr, 0.3, 50)

    def detect(self, img):
        """返回按面积降序的 [(x,y,w,h,score,landmarks(5x2))]"""
        h, w = img.shape[:2]
        scale = 1.0
        if max(h, w) > 640:
            scale = 640 / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
        self.det.setInputSize((img.shape[1], img.shape[0]))
        _, faces = self.det.detect(img)
        out = []
        if faces is not None:
            for f in faces:
                f = f / scale
                f[14] *= scale  # score 不缩放
                out.append((f[0], f[1], f[2], f[3], float(f[14]), f[4:14].reshape(5, 2)))
        out.sort(key=lambda t: -t[2] * t[3])
        return out


def crop_face(img, box, margin=1.3, size=224):
    """以人脸框中心做正方形扩边裁剪；越界部分用边缘像素填充。"""
    x, y, w, h = box[:4]
    cx, cy = x + w / 2, y + h / 2
    s = max(w, h) * margin
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    x1, y1 = int(round(cx + s / 2)), int(round(cy + s / 2))
    H, W = img.shape[:2]
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad > 0:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    crop = img[y0:y1, x0:x1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA), (x0 - pad, y0 - pad, x1 - pad, y1 - pad)


def mouth_roi(img, landmarks, size=48):
    """基于 YuNet 5 点（右眼,左眼,鼻尖,右嘴角,左嘴角）提取唇部 ROI 灰度图。"""
    rm, lm = landmarks[3], landmarks[4]
    eye_c = (landmarks[0] + landmarks[1]) / 2
    mc = (rm + lm) / 2
    width = np.linalg.norm(lm - rm) * 1.8
    height = max(width * 0.8, np.linalg.norm(mc - eye_c) * 0.9)
    x0, y0 = int(mc[0] - width / 2), int(mc[1] - height * 0.45)
    x1, y1 = int(mc[0] + width / 2), int(mc[1] + height * 0.55)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (size, size))
