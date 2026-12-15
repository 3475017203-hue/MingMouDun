"""RawAudio-Lite：轻量级伪造语音（TTS / 语音克隆 / 声码器）检测网络。

双路编码：
  * 频谱路：卷积实现的 STFT → log-Mel(80) → 轻量 2D 残差 CNN，刻画声码器周期性伪影；
  * 波形路：可学习 Sinc 带通滤波器组直接作用于原始波形 → 1D 残差 CNN，保留相位/细粒度时域信息；
两路嵌入拼接后输出伪造概率。全部算子可导出 ONNX。
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000


def mel_filterbank(n_fft=512, n_mels=80, sr=SR, fmin=20, fmax=7600):
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(1, n_mels + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        for k in range(l, c):
            fb[i - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[i - 1, k] = (r - k) / max(r - c, 1)
    return torch.from_numpy(fb)


class ConvLogMel(nn.Module):
    def __init__(self, n_fft=512, hop=160, n_mels=80):
        super().__init__()
        win = torch.hann_window(n_fft, periodic=True)
        n = torch.arange(n_fft).float()
        k = torch.arange(n_fft // 2 + 1).float().unsqueeze(1)
        ang = 2 * math.pi * k * n / n_fft
        self.register_buffer("wr", (torch.cos(ang) * win).unsqueeze(1))
        self.register_buffer("wi", (-torch.sin(ang) * win).unsqueeze(1))
        self.register_buffer("fb", mel_filterbank(n_fft, n_mels))
        self.hop, self.n_fft = hop, n_fft

    def forward(self, wav):  # [B,T]
        x = wav.unsqueeze(1)
        x = F.pad(x, (self.n_fft // 2, self.n_fft // 2), mode="reflect")
        re = F.conv1d(x, self.wr, stride=self.hop)
        im = F.conv1d(x, self.wi, stride=self.hop)
        p = re * re + im * im  # [B,F,frames]
        mel = torch.matmul(self.fb, p)
        return torch.log(mel + 1e-6)  # [B,80,frames]


class SincConv(nn.Module):
    """SincNet 风格可学习带通滤波器组（只学习上下截止频率）。"""

    def __init__(self, out_ch=32, k=129, sr=SR):
        super().__init__()
        self.k, self.sr = k, sr
        low_hz, high_hz = 30, sr / 2 - 100
        mel = np.linspace(2595 * np.log10(1 + low_hz / 700), 2595 * np.log10(1 + high_hz / 700), out_ch + 1)
        hz = 700 * (10 ** (mel / 2595) - 1)
        self.low = nn.Parameter(torch.tensor(hz[:-1], dtype=torch.float32).view(-1, 1))
        self.band = nn.Parameter(torch.tensor(np.diff(hz), dtype=torch.float32).view(-1, 1))
        n = torch.arange(-(k // 2), k // 2 + 1).float()
        self.register_buffer("n", n.view(1, -1) / sr)
        self.register_buffer("win", torch.hamming_window(k, periodic=False).view(1, -1))

    def filters(self):
        low = 30 + self.low.abs()
        high = torch.clamp(low + 50 + self.band.abs(), 30, self.sr / 2)
        t = self.n * 2 * math.pi
        t = torch.where(t == 0, torch.full_like(t, 1e-9), t)

        def lp(f):
            return torch.sin(f * t) / (t / 2)

        bp = (lp(high) - lp(low)) * self.win
        bp = bp / (bp.abs().amax(1, keepdim=True) + 1e-8)
        return bp.unsqueeze(1)

    def forward(self, x):
        return F.conv1d(x, self.filters(), padding=self.k // 2)


class Res2d(nn.Module):
    def __init__(self, cin, cout, s):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, s, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = nn.Sequential() if (cin == cout and s == 1) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, s, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + self.sc(x))


class Res1d(nn.Module):
    def __init__(self, cin, cout, pool=3):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 3, 1, 1, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = nn.Conv1d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.pool = nn.MaxPool1d(pool)

    def forward(self, x):
        y = F.leaky_relu(self.b1(self.c1(x)), 0.3)
        y = self.b2(self.c2(y))
        return self.pool(F.leaky_relu(y + self.sc(x), 0.3))


class MelBranch(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.mel = ConvLogMel()
        self.inorm = nn.InstanceNorm2d(1)
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            Res2d(16, 24, 2), Res2d(24, 32, 2), Res2d(32, 64, 2), Res2d(64, dim, 2),
        )
        self.dim = dim

    def forward(self, wav):
        m = self.inorm(self.mel(wav).unsqueeze(1))
        f = self.net(m)
        return torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)


class RawBranch(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.sinc = SincConv(32, 129)
        self.pre = nn.Sequential(nn.MaxPool1d(3), nn.BatchNorm1d(32), nn.LeakyReLU(0.3))
        self.net = nn.Sequential(Res1d(32, 32), Res1d(32, 48), Res1d(48, 64), Res1d(64, 96), Res1d(96, dim))
        self.dim = dim

    def forward(self, wav):
        x = self.pre(self.sinc(wav.unsqueeze(1)).abs())
        f = self.net(x)
        return torch.cat([f.mean(2), f.amax(2)], 1)


class RawAudioLite(nn.Module):
    """mode: 'dual' | 'mel' | 'raw'"""

    def __init__(self, mode="dual"):
        super().__init__()
        self.mode = mode
        d = 0
        if mode in ("dual", "mel"):
            self.melb = MelBranch()
            d += 2 * self.melb.dim
        if mode in ("dual", "raw"):
            self.rawb = RawBranch()
            d += 2 * self.rawb.dim
        self.head = nn.Sequential(nn.Linear(d, 128), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, wav):
        wav = wav / (wav.abs().amax(1, keepdim=True) + 1e-6)  # 幅度归一化
        z = []
        if self.mode in ("dual", "mel"):
            z.append(self.melb(wav))
        if self.mode in ("dual", "raw"):
            z.append(self.rawb(wav))
        return self.head(torch.cat(z, 1)).squeeze(1)


if __name__ == "__main__":
    for mode in ["dual", "mel", "raw"]:
        m = RawAudioLite(mode)
        n = sum(p.numel() for p in m.parameters())
        print(mode, m(torch.randn(2, 64000)).shape, f"{n/1e6:.3f}M")
