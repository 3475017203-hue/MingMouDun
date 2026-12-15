"""SF-LiteNet：空域-频域双流轻量化换脸鉴伪网络。

空域流：MobileNetV3-Small（ImageNet 预训练）提取融合边界/皮肤纹理异常；
频域流：8x8 分块 DCT（等价 JPEG 变换域）→ 64 通道频谱系数图 → 轻量卷积，
        对高频系数做可学习加权，捕获上采样/融合留下的频谱伪影；
融合  ：跨流通道注意力（SE 门控）后拼接分类。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def dct_matrix(n=8):
    m = torch.zeros(n, n)
    for k in range(n):
        for i in range(n):
            a = math.sqrt(1 / n) if k == 0 else math.sqrt(2 / n)
            m[k, i] = a * math.cos(math.pi * (2 * i + 1) * k / (2 * n))
    return m


class BlockDCT(nn.Module):
    """把 [B,1,H,W] 灰度图变成 [B,64,H/8,W/8] 的 DCT 系数图（用卷积实现，可导出 ONNX）。"""

    def __init__(self, n=8):
        super().__init__()
        d = dct_matrix(n)
        basis = torch.einsum("ki,lj->klij", d, d).reshape(n * n, 1, n, n)
        self.register_buffer("weight", basis)
        self.n = n

    def forward(self, x):
        return F.conv2d(x, self.weight, stride=self.n)


class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1, groups=1):
        super().__init__(
            nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.Hardswish(inplace=True),
        )


class DWBlock(nn.Module):
    def __init__(self, cin, cout, s):
        super().__init__()
        self.dw = ConvBNAct(cin, cin, 3, s, groups=cin)
        self.pw = ConvBNAct(cin, cout, 1)

    def forward(self, x):
        return self.pw(self.dw(x))


class FreqStream(nn.Module):
    def __init__(self, out_ch=128):
        super().__init__()
        self.dct = BlockDCT(8)
        # 可学习的频带权重，初始化为偏重高频（低频 DC 分量权重小）
        u = torch.arange(8).view(8, 1) + torch.arange(8).view(1, 8)
        init = (u.float() / 14.0).reshape(1, 64, 1, 1) * 0.9 + 0.1
        self.band_w = nn.Parameter(init)
        self.body = nn.Sequential(
            nn.BatchNorm2d(64),
            ConvBNAct(64, 64, 3),
            DWBlock(64, 96, 2),     # 28 -> 14
            DWBlock(96, out_ch, 2),  # 14 -> 7
            DWBlock(out_ch, out_ch, 1),
        )
        self.out_ch = out_ch

    def forward(self, rgb_norm):
        # 输入是 ImageNet 归一化后的 RGB，这里还原到 [0,1] 再转灰度
        mean = rgb_norm.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = rgb_norm.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x = rgb_norm * std + mean
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]) * 255.0 - 128.0
        c = self.dct(gray)
        c = torch.sign(c) * torch.log1p(c.abs())  # 压缩动态范围
        return self.body(c * self.band_w)


class SpatialStream(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        w = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.mobilenet_v3_small(weights=w)
        self.features = m.features  # [B,576,7,7]
        self.out_ch = 576

    def forward(self, x):
        return self.features(x)


class CrossStreamSE(nn.Module):
    """用两流的全局统计共同生成各自的通道门控（跨流通道注意力）。"""

    def __init__(self, cs, cf, r=8):
        super().__init__()
        c = cs + cf
        self.fc = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(inplace=True), nn.Linear(c // r, c), nn.Sigmoid())
        self.cs = cs

    def forward(self, fs, ff):
        g = torch.cat([fs.mean((2, 3)), ff.mean((2, 3))], 1)
        w = self.fc(g)
        ws, wf = w[:, : self.cs, None, None], w[:, self.cs:, None, None]
        return fs * ws, ff * wf


class SFLiteNet(nn.Module):
    """mode: 'dual' | 'spatial' | 'freq'（后两者用于消融实验）"""

    def __init__(self, mode="dual", pretrained=True):
        super().__init__()
        self.mode = mode
        cs = cf = 0
        if mode in ("dual", "spatial"):
            self.spatial = SpatialStream(pretrained)
            cs = self.spatial.out_ch
        if mode in ("dual", "freq"):
            self.freq = FreqStream()
            cf = self.freq.out_ch
        if mode == "dual":
            self.fuse = CrossStreamSE(cs, cf)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(cs + cf, 1))

    def forward_features(self, x):
        feats = []
        if self.mode == "dual":
            fs, ff = self.fuse(self.spatial(x), self.freq(x))
            feats = [fs, ff]
        elif self.mode == "spatial":
            feats = [self.spatial(x)]
        else:
            feats = [self.freq(x)]
        return feats

    def forward(self, x):
        feats = self.forward_features(x)
        z = torch.cat([f.mean((2, 3)) for f in feats], 1)
        return self.head(z).squeeze(1)  # logit，>0 表示伪造


if __name__ == "__main__":
    for mode in ["dual", "spatial", "freq"]:
        m = SFLiteNet(mode, pretrained=False)
        n = sum(p.numel() for p in m.parameters())
        y = m(torch.randn(2, 3, 224, 224))
        print(mode, y.shape, f"{n/1e6:.2f}M params")
