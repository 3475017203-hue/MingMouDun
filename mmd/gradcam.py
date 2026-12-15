"""SF-LiteNet 的 Grad-CAM 可解释性热力图生成。

在空域流（MobileNetV3-Small 最后一个卷积特征层）计算伪造类别 logit 的梯度，
生成 7x7 空间显著图并上采样叠加到 224x224 人脸裁剪图上，高亮换脸边缘/眼唇异常。
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class SFLiteGradCAM:
    def __init__(self, model):
        self.model = model
        self.acts = None
        self.grads = None
        target = model.spatial.features[-1] if hasattr(model, "spatial") else model.freq.body[-1]
        self._h1 = target.register_forward_hook(self._save_act)
        self._h2 = target.register_full_backward_hook(self._save_grad)

    def _save_act(self, _m, _inp, out):
        self.acts = out.detach()

    def _save_grad(self, _m, _gin, gout):
        self.grads = gout[0].detach()

    def remove(self):
        self._h1.remove()
        self._h2.remove()

    def __call__(self, x_tensor):
        """x_tensor: [1,3,224,224]，返回 (prob_fake, cam_uint8[224,224])。"""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x_tensor)
        prob = float(torch.sigmoid(logit).item())
        logit.backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return prob, (cam * 255).astype(np.uint8)


def overlay_cam(face_bgr, cam_u8, alpha=0.45):
    heat = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    return cv2.addWeighted(face_bgr, 1.0 - alpha, heat, alpha, 0)
