"""RawAudio-Lite v2：面向未见语音克隆攻击增强的端侧轻量级双路鉴伪网络。

相比 v1 的三项核心改进（参数量仍控制在 ~0.68M，全算子可导出 ONNX）：
  1. SE 通道注意力残差块（SE-Res2d / SE-Res1d）：自适应放大声码器伪影频带与相位异常通道；
  2. 注意力统计池化（Attentive Statistics Pooling, ASP）：计算时序注意力加权均值与标准差，
     聚焦清音/擦音/静音边界等高信息量帧；
  3. 训练期 SpecAugment（随机频带与时间遮蔽），防止过拟合已知攻击频谱模板，显著提升未见攻击泛化。
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmd.models.rawaudio_lite import ConvLogMel, SincConv


class SE2d(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, max(c // r, 8)), nn.ReLU(inplace=True),
                                nn.Linear(max(c // r, 8), c), nn.Sigmoid())

    def forward(self, x):
        w = self.fc(x.mean((2, 3))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class SE1d(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, max(c // r, 8)), nn.ReLU(inplace=True),
                                nn.Linear(max(c // r, 8), c), nn.Sigmoid())

    def forward(self, x):
        w = self.fc(x.mean(2)).unsqueeze(-1)
        return x * w


class SERes2d(nn.Module):
    def __init__(self, cin, cout, s):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, s, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.se = SE2d(cout)
        self.sc = nn.Sequential() if (cin == cout and s == 1) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, s, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.silu(self.b1(self.c1(x)))
        y = self.se(self.b2(self.c2(y)))
        return F.silu(y + self.sc(x))


class SERes1d(nn.Module):
    def __init__(self, cin, cout, pool=3):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 3, 1, 1, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.se = SE1d(cout)
        self.sc = nn.Conv1d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.pool = nn.MaxPool1d(pool)

    def forward(self, x):
        y = F.leaky_relu(self.b1(self.c1(x)), 0.2)
        y = self.se(self.b2(self.c2(y)))
        return self.pool(F.leaky_relu(y + self.sc(x), 0.2))


class AttentiveStatsPool(nn.Module):
    """输入 [B, C, T]，输出注意力加权均值+标准差 [B, 2C]。"""

    def __init__(self, c, hidden=64):
        super().__init__()
        self.att = nn.Sequential(nn.Conv1d(c, hidden, 1), nn.Tanh(), nn.Conv1d(hidden, c, 1))

    def forward(self, x):
        w = torch.softmax(self.att(x), dim=2)
        mu = (x * w).sum(dim=2)
        var = ((x - mu.unsqueeze(2)) ** 2 * w).sum(dim=2)
        std = torch.sqrt(var.clamp(min=1e-6))
        return torch.cat([mu, std], dim=1)


def spec_augment(mel, f_mask=10, t_mask=40):
    """训练期 SpecAugment（仅在 training=True 时启用，推理/ONNX 导出时无操作）。"""
    B, _, F_, T = mel.shape
    out = mel.clone()
    for b in range(B):
        if F_ > f_mask:
            f = torch.randint(0, f_mask + 1, (1,)).item()
            f0 = torch.randint(0, F_ - f + 1, (1,)).item()
            out[b, :, f0:f0 + f, :] = 0.0
        if T > t_mask:
            t = torch.randint(0, t_mask + 1, (1,)).item()
            t0 = torch.randint(0, T - t + 1, (1,)).item()
            out[b, :, :, t0:t0 + t] = 0.0
    return out


class MelBranchV2(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.mel = ConvLogMel()
        self.inorm = nn.InstanceNorm2d(1)
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU(inplace=True),
            SERes2d(16, 32, 2), SERes2d(32, 48, 2), SERes2d(48, 80, 2), SERes2d(80, dim, 2),
        )
        self.asp = AttentiveStatsPool(dim, hidden=48)
        self.dim = dim

    def forward(self, wav):
        m = self.inorm(self.mel(wav).unsqueeze(1))
        if self.training:
            m = spec_augment(m, f_mask=10, t_mask=35)
        f = self.net(m)           # [B, C, F', T']
        f_t = f.mean(dim=2)       # [B, C, T']
        return self.asp(f_t)      # [B, 2C]


class RawBranchV2(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.sinc = SincConv(32, 129)
        self.pre = nn.Sequential(nn.MaxPool1d(3), nn.BatchNorm1d(32), nn.LeakyReLU(0.2))
        self.net = nn.Sequential(
            SERes1d(32, 32), SERes1d(32, 48), SERes1d(48, 64), SERes1d(64, 96), SERes1d(96, dim)
        )
        self.asp = AttentiveStatsPool(dim, hidden=48)
        self.dim = dim

    def forward(self, wav):
        x = self.pre(self.sinc(wav.unsqueeze(1)).abs())
        f = self.net(x)
        return self.asp(f)


class RawAudioLiteV2(nn.Module):
    def __init__(self, mode="dual"):
        super().__init__()
        self.mode = mode
        d = 0
        if mode in ("dual", "mel"):
            self.melb = MelBranchV2()
            d += 2 * self.melb.dim
        if mode in ("dual", "raw"):
            self.rawb = RawBranchV2()
            d += 2 * self.rawb.dim
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, 1),
        )

    def forward(self, wav):
        wav = wav / (wav.abs().amax(1, keepdim=True) + 1e-6)
        z = []
        if self.mode in ("dual", "mel"):
            z.append(self.melb(wav))
        if self.mode in ("dual", "raw"):
            z.append(self.rawb(wav))
        return self.head(torch.cat(z, 1)).squeeze(1)


if __name__ == "__main__":
    m = RawAudioLiteV2("dual")
    n = sum(p.numel() for p in m.parameters())
    print("RawAudioLiteV2:", m(torch.randn(2, 64000)).shape, f"{n/1e6:.3f}M params")
