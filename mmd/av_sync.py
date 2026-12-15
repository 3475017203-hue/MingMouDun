"""分支三：跨模态唇音时序一致性校验（免训练基线版本）。

原理：真人说话时，唇部运动能量 m(t) 与语音包络 e(t) 高度相关且几乎零时延；
"AI 换脸 + 实时变声 / TTS 配音" 的组合伪造中，口型由换脸模型逐帧生成、
语音由另一条链路合成，两者在相关性与时延上出现失配。

对滑动窗口内两条序列做标准化互相关，在 ±max_lag 帧内搜索峰值：
  rho*  = 峰值相关系数     （越低越可疑）
  tau*  = 峰值对应时延(帧) （|tau| 越大越可疑）
"""
import numpy as np


def frame_rms(audio, sr, fps, n_frames):
    """把音频切成与视频帧对齐的片段，返回每帧 log-RMS 包络。"""
    hop = sr / fps
    env = np.zeros(n_frames, np.float32)
    for i in range(n_frames):
        s, e = int(i * hop), int((i + 1) * hop)
        seg = audio[s:e]
        env[i] = np.sqrt(np.mean(seg ** 2) + 1e-10) if len(seg) else 0.0
    return np.log(env + 1e-4)


def mouth_motion(rois):
    """唇部 ROI 序列 → 帧间运动能量（首帧补 0）。rois: [T,H,W] uint8/float"""
    r = np.asarray(rois, np.float32)
    r = (r - r.mean(axis=(1, 2), keepdims=True)) / (r.std(axis=(1, 2), keepdims=True) + 1e-6)
    d = np.abs(np.diff(r, axis=0)).mean(axis=(1, 2))
    return np.concatenate([[d[0] if len(d) else 0.0], d]).astype(np.float32)


def _z(x):
    x = np.asarray(x, np.float64)
    return (x - x.mean()) / (x.std() + 1e-8)


def sync_score(motion, env, max_lag=10, smooth=2):
    """返回 (rho*, tau*, 全部 lag 的相关曲线)。正 tau 表示音频滞后于口型。"""
    if smooth > 1:
        k = np.ones(smooth) / smooth
        motion = np.convolve(motion, k, mode="same")
        env = np.convolve(env, k, mode="same")
    # 用包络的一阶差分（发声起止）与运动能量对齐，比原始包络更鲁棒
    de = np.abs(np.diff(env, prepend=env[0]))
    a, b = _z(motion), _z(0.5 * _z(env) + 0.5 * _z(de))
    T = len(a)
    lags = np.arange(-max_lag, max_lag + 1)
    cc = np.zeros(len(lags))
    for i, l in enumerate(lags):
        if l >= 0:
            x, y = a[: T - l], b[l:]
        else:
            x, y = a[-l:], b[: T + l]
        if len(x) > 5:
            cc[i] = np.mean(_z(x) * _z(y))
    j = int(np.argmax(cc))
    return float(cc[j]), int(lags[j]), cc


def sync_prob(rho, tau, rho0=0.25, k=10.0, tau_tol=3, tau_k=0.35):
    """把 (rho*, tau*) 映射为“唇音不同步”伪造概率 P_sync。"""
    p_corr = 1 / (1 + np.exp(-k * (rho0 - rho)))
    p_lag = 1 - np.exp(-tau_k * max(0, abs(tau) - tau_tol))
    return float(1 - (1 - p_corr) * (1 - p_lag))


def speech_ratio(env, thr_db=12.0):
    """简易能量 VAD：高于噪声底 thr_db 的帧占比。"""
    floor = np.percentile(env, 10)
    return float(np.mean(env > floor + thr_db / 20 * np.log(10)))
