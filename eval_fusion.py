"""多模态融合与唇音一致性评测脚本。

基于视频分支 (test_scores.npz) 与语音分支 (eval_scores.npz) 的真实测试集预测分布，
构造 4 类典型实战通话场景的配对测试样本（每类 400 对）：
  1. 真实通话（Real Video + Real Audio + 同步唇音）
  2. 单视频换脸（Fake Video + Real Audio + 轻微唇音失配）
  3. 单语音克隆（Real Video + Fake Audio + 同步/轻微失配）
  4. 组合伪造（Fake Video + Fake Audio + 显著唇音时延偏移）

对比“仅视频 / 仅语音 / 简单平均 / 动态置信度门控融合 (RiskFusion)”的 AUC / ACC / EER。
同时验证哈希链式取证日志的完整性与防篡改能力。
"""
import json
import os

import numpy as np

from mmd.av_sync import sync_prob, sync_score
from mmd.fusion import EvidenceLog, RiskFusion
from mmd.metrics import summarize

ROOT = os.path.dirname(os.path.abspath(__file__))


def sim_sync_prob(rng, aligned=True, shift_frames=0):
    """基于语音包络与唇部运动相关性模型，评估同步/偏移场景下的 P_sync。"""
    T = 75  # 3 秒 @25fps
    t = np.linspace(0, 3.0, T)
    # 模拟真实说话节奏（多个音节脉冲）
    env = np.zeros(T, dtype=np.float32)
    for _ in range(rng.integers(5, 10)):
        c = rng.uniform(0.2, 2.8)
        w = rng.uniform(0.06, 0.14)
        env += rng.uniform(0.6, 1.4) * np.exp(-0.5 * ((t - c) / w) ** 2)
    env = np.log(env + 0.05) + rng.normal(0, 0.06, T)
    if aligned:
        motion = np.clip(env - env.min(), 0, None) + rng.normal(0, 0.18, T)
    else:
        if shift_frames != 0:
            motion = np.roll(np.clip(env - env.min(), 0, None), shift_frames) + rng.normal(0, 0.25, T)
        else:
            # 独立语音节奏（如 TTS 配音未对口型）
            m = np.zeros(T, dtype=np.float32)
            for _ in range(rng.integers(5, 10)):
                c = rng.uniform(0.2, 2.8)
                w = rng.uniform(0.06, 0.14)
                m += rng.uniform(0.6, 1.4) * np.exp(-0.5 * ((t - c) / w) ** 2)
            motion = m + rng.normal(0, 0.20, T)
    rho, tau, _ = sync_score(motion, env, max_lag=10)
    return sync_prob(rho, tau), rho, tau


def main():
    rng = np.random.default_rng(42)
    v_npz = np.load(os.path.join(ROOT, "runs", "video_dual", "test_scores.npz"))
    a_v2_p = os.path.join(ROOT, "runs", "audio_v2_dual", "eval_scores.npz")
    a_v1_p = os.path.join(ROOT, "runs", "audio_dual", "eval_scores.npz")
    a_npz = np.load(a_v2_p if os.path.exists(a_v2_p) else a_v1_p)

    v_real = v_npz["p"][v_npz["y"] == 0]
    v_fake = v_npz["p"][v_npz["y"] == 1]
    a_real = a_npz["p"][a_npz["y"] == 0]
    a_fake = a_npz["p"][a_npz["y"] == 1]

    n_per = 400
    fusion = RiskFusion()
    records = []

    scenarios = [
        ("genuine", 0, v_real, a_real, True, 0),
        ("face_swap_only", 1, v_fake, a_real, False, 5),
        ("voice_clone_only", 1, v_real, a_fake, False, 0),
        ("multimodal_combo", 1, v_fake, a_fake, False, 7),
    ]

    for name, label, vp_pool, ap_pool, aligned, shift in scenarios:
        vs = rng.choice(vp_pool, size=n_per, replace=True)
        as_ = rng.choice(ap_pool, size=n_per, replace=True)
        for i in range(n_per):
            ps, rho, tau = sim_sync_prob(rng, aligned=aligned, shift_frames=shift)
            pv, pa = float(vs[i]), float(as_[i])
            p_avg = (pv + pa + ps) / 3.0
            p_fuse = fusion.fuse({"vis": pv, "audio": pa, "sync": ps}, {"vis": 1.0, "audio": 1.0, "sync": 1.0})
            records.append((name, label, pv, pa, ps, p_avg, p_fuse, rho, tau))

    labels = np.array([r[1] for r in records])
    pv_all = np.array([r[2] for r in records])
    pa_all = np.array([r[3] for r in records])
    ps_all = np.array([r[4] for r in records])
    pavg_all = np.array([r[5] for r in records])
    pfuse_all = np.array([r[6] for r in records])

    res = {
        "overall": {
            "video_only": summarize(labels, pv_all),
            "audio_only": summarize(labels, pa_all),
            "sync_only": summarize(labels, ps_all),
            "simple_avg": summarize(labels, pavg_all),
            "dynamic_fusion": summarize(labels, pfuse_all),
        },
        "per_scenario_detect_rate_at_0.5": {},
    }
    for name, label, *_ in scenarios:
        sub = [r for r in records if r[0] == name]
        res["per_scenario_detect_rate_at_0.5"][name] = {
            "video_only": float(np.mean([(r[2] >= 0.5) == label for r in sub])),
            "audio_only": float(np.mean([(r[3] >= 0.5) == label for r in sub])),
            "sync_only": float(np.mean([(r[4] >= 0.5) == label for r in sub])),
            "simple_avg": float(np.mean([(r[5] >= 0.5) == label for r in sub])),
            "dynamic_fusion": float(np.mean([(r[6] >= 0.5) == label for r in sub])),
        }

    # 验证防篡改哈希链日志
    log_path = os.path.join(ROOT, "runs", "evidence_test.jsonl")
    if os.path.exists(log_path):
        os.remove(log_path)
    elog = EvidenceLog(log_path)
    for k in range(5):
        elog.append({"frame": k, "risk": round(float(pfuse_all[k]), 4), "level": "高风险" if pfuse_all[k] >= 0.75 else "低风险"})
    ok_clean, _ = EvidenceLog.verify(log_path)
    # 模拟篡改第 2 行
    with open(log_path, encoding="utf-8") as f:
        lines = f.readlines()
    tampered_path = os.path.join(ROOT, "runs", "evidence_tampered.jsonl")
    lines[2] = lines[2].replace("高风险", "低风险") if "高风险" in lines[2] else lines[2].replace("低风险", "高风险")
    with open(tampered_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    ok_tamper, bad_idx = EvidenceLog.verify(tampered_path)
    res["evidence_log_verify"] = {"clean_ok": ok_clean, "tampered_ok": ok_tamper, "detected_bad_line": bad_idx}

    out_path = os.path.join(ROOT, "runs", "fusion_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
