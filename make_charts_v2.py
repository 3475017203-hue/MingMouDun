"""生成 v2 升级版全部高清实验图表（均基于 MingMouDun_v2/runs/ 下的真实实验数据）。"""
import glob
import json
import os

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "runs")
FIGDIR = os.path.join(os.path.dirname(ROOT), "申报材料_v2", "figures")
os.makedirs(FIGDIR, exist_ok=True)


def load_json(name):
    p = os.path.join(RUNS, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def plot_video_ablation():
    variants = [
        ("video_dual", "SF-LiteNet 双流+抗压缩（完整）", "#2563eb", "-o"),
        ("video_spatial", "仅空域流 (MobileNetV3)", "#10b981", "--s"),
        ("video_freq", "仅频域流 (2D-DCT)", "#f59e0b", "-.^"),
        ("video_dual_noaug", "双流无抗压缩增强", "#ef4444", ":d"),
    ]
    data = [(tag, lbl, c, mk, load_json(os.path.join(tag, "results.json"))) for tag, lbl, c, mk in variants]
    data = [d for d in data if d[4] is not None]
    if not data:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    for tag, lbl, c, _mk, r in data:
        npz = os.path.join(RUNS, tag, "test_scores.npz")
        if os.path.exists(npz):
            arr = np.load(npz)
            fpr, tpr, _ = roc_curve(arr["y"], arr["p"])
            ax1.plot(fpr, tpr, color=c, lw=2.0, label=f"{lbl} (AUC={r['test']['clean']['AUC']:.4f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.4)
    ax1.set_xlabel("假阳性率 (FPR)")
    ax1.set_ylabel("真阳性率 (TPR)")
    ax1.set_title("(a) 视频鉴伪消融实验 ROC 曲线（身份隔离测试集）")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(alpha=0.25)

    conds = ["clean", "jpeg90", "jpeg70", "jpeg50", "jpeg30", "down0.5", "down0.35", "blur1.0"]
    xlabels = ["原始", "Q90", "Q70", "Q50", "Q30", "0.5x降采", "0.35x降采", "高斯模糊"]
    x = np.arange(len(conds))
    for _tag, lbl, c, mk, r in data:
        aucs = [r["test"][k]["AUC"] * 100 for k in conds if k in r["test"]]
        ax2.plot(x[: len(aucs)], aucs, mk, color=c, lw=2.0, ms=5.5, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, rotation=20, fontsize=8.5)
    ax2.set_ylabel("AUC (%)")
    ax2.set_title("(b) 抗有损压缩与画质退化鲁棒性对比")
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    out = os.path.join(FIGDIR, "fig3_video_ablation_robustness.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def plot_baseline_pareto():
    b = load_json("baseline_comparison.json")
    if not b:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)

    # 左图：精度-时延-参数量帕累托对比
    order = [
        ("sf_litenet", "SF-LiteNet (本文)\n1.13M / 4.34MB", "#2563eb", (12, -26)),
        ("efficientnet_b0", "EfficientNet-B0\n4.01M / 15.29MB", "#10b981", (10, -10)),
        ("resnet50", "ResNet-50\n23.51M / 89.61MB", "#ef4444", (-95, -22)),
    ]
    for key, lbl, col, offset in order:
        if key not in b:
            continue
        r = b[key]
        lat = r["onnx_cpu"]["mean_ms"]
        auc = r["in_domain"]["clean"]["AUC"] * 100
        sz = max(r["params_M"] * 45, 110)
        ax1.scatter(lat, auc, s=sz, color=col, alpha=0.85, edgecolors="#0f172a", lw=1.2, zorder=4)
        ax1.annotate(f"{lbl}\n({lat:.2f}ms, {auc:.2f}%)", (lat, auc),
                     xytext=offset, textcoords="offset points", fontsize=8.5,
                     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.9))
    ax1.set_xlabel("ONNX CPU 单帧平均推理时延 (ms) — 越左越快")
    ax1.set_ylabel("Clean 测试集 AUC (%) — 越高越准")
    ax1.set_xlim(0, 14)
    ax1.set_ylim(97.0, 99.3)
    ax1.set_title("(a) 精度-时延-参数量帕累托前沿对比（气泡面积∝参数量）")
    ax1.grid(alpha=0.25)

    # 右图：多工况 + 零样本跨伪造 (inpainting) AUC 对比
    metrics = [
        ("Clean\n(同分布)", lambda r: r["in_domain"]["clean"]["AUC"] * 100),
        ("JPEG Q30\n(强压缩)", lambda r: r["in_domain"]["jpeg30"]["AUC"] * 100),
        ("0.5×降采样\n(低清通话)", lambda r: r["in_domain"]["down0.5"]["AUC"] * 100),
        ("未见扩散修复\n(零样本跨方法)", lambda r: r["cross_manipulation"]["inpainting"]["AUC"] * 100),
    ]
    x = np.arange(len(metrics))
    w = 0.25
    for i, (key, lbl, col) in enumerate([("sf_litenet", "SF-LiteNet (1.13M)", "#2563eb"),
                                         ("efficientnet_b0", "EfficientNet-B0 (4.01M)", "#10b981"),
                                         ("resnet50", "ResNet-50 (23.51M)", "#ef4444")]):
        if key not in b:
            continue
        vals = [fn(b[key]) for _, fn in metrics]
        bars = ax2.bar(x + (i - 1) * w, vals, w, label=lbl, color=col)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
    ax2.set_ylabel("AUC (%)")
    ax2.set_ylim(70, 104)
    ax2.set_title("(b) 与重型基线的多工况及零样本跨伪造泛化对比")
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = os.path.join(FIGDIR, "fig4_baseline_pareto_cross.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def plot_audio_v2():
    variants = [
        ("audio_v2_dual", "RawAudio-Lite v2 (SE+ASP)", "#1d4ed8"),
        ("audio_dual", "RawAudio-Lite v1 (双路)", "#38bdf8"),
        ("audio_mel", "仅 Log-Mel 频谱路", "#10b981"),
        ("audio_raw", "仅 Sinc 原始波形路", "#f59e0b"),
    ]
    data = [(tag, lbl, c, load_json(os.path.join(tag, "results.json"))) for tag, lbl, c in variants]
    data = [d for d in data if d[3] is not None]
    if not data:
        return
    cn = load_json("cn_antifraud_results.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    names = [d[1] for d in data]
    dev_eer = [d[3]["dev"]["EER"] * 100 for d in data]
    ev_eer = [d[3]["eval"]["EER"] * 100 for d in data]
    x = np.arange(len(names))
    w = 0.34
    b1 = ax1.bar(x - w / 2, dev_eer, w, label="开发集 Dev EER (%)", color="#60a5fa")
    b2 = ax1.bar(x + w / 2, ev_eer, w, label="未见攻击 Eval EER (%)", color="#1d4ed8")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=12, fontsize=8)
    ax1.set_ylabel("等错误率 EER (%) — 越低越好")
    ax1.set_title("(a) 语音鉴伪架构演进与双路消融对比 (ASVspoof2019 LA)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.25)

    for tag, lbl, c, r in data:
        npz = os.path.join(RUNS, tag, "eval_scores.npz")
        if os.path.exists(npz):
            arr = np.load(npz)
            fpr, tpr, _ = roc_curve(arr["y"], arr["p"])
            ax2.plot(fpr, tpr, color=c, lw=2.0, label=f"{lbl} (AUC={r['eval']['AUC']:.4f})")
    if cn and "zero_shot" in cn:
        zs, ad = cn["zero_shot"], cn["bilingual_adapted"]
        ax2.text(0.36, 0.36,
                 f"中文 CFAD 跨语种域自适应实测\n零样本(仅英文): AUC={zs['AUC']*100:.1f}%\n双语微调(100条中文): AUC={ad['AUC']*100:.2f}%\n中文 EER={ad['EER']*100:.2f}% | 拦截率={ad['fake_recall']*100:.1f}%",
                 fontsize=8.2, bbox=dict(boxstyle="round,pad=0.4", fc="#eff6ff", ec="#2563eb"))
    ax2.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.4)
    ax2.set_xlabel("假阳性率 (FPR)")
    ax2.set_ylabel("真阳性率 (TPR)")
    ax2.set_title("(b) 未见攻击评测集 (Eval) ROC 曲线与中文反诈专项")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    out = os.path.join(FIGDIR, "fig5_audio_v1_v2_cn.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def plot_fusion_and_latency():
    fus = load_json("fusion_results.json")
    ben = load_json("benchmark_onnx.json")
    if not fus or not ben:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    scens = ["genuine", "face_swap_only", "voice_clone_only", "multimodal_combo"]
    s_lbl = ["真实通话", "单视频换脸", "单语音克隆", "换脸+变声组合"]
    methods = [
        ("video_only", "仅视觉分支", "#94a3b8"),
        ("audio_only", "仅语音分支", "#cbd5e1"),
        ("simple_avg", "简单平均融合", "#f59e0b"),
        ("dynamic_fusion", "动态置信度门控融合", "#2563eb"),
    ]
    x = np.arange(len(scens))
    w = 0.2
    for i, (mkey, mlbl, col) in enumerate(methods):
        vals = [fus["per_scenario_detect_rate_at_0.5"][s][mkey] * 100 for s in scens]
        ax1.bar(x + (i - 1.5) * w, vals, w, label=mlbl, color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels(s_lbl, fontsize=9)
    ax1.set_ylabel("正确研判率 (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) 多模态实战场景研判率对比")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    labels, means, cols = [], [], []
    if "sf_litenet" in ben["models"]:
        v = ben["models"]["sf_litenet"]
        for k, name, c in [("fp32_cpu", "视觉 FP32\n(ONNX CPU)", "#38bdf8"),
                           ("int8_cpu", "视觉 INT8\n(ONNX CPU)", "#0284c7"),
                           ("fp16_gpu", "视觉 FP16\n(RTX5060)", "#10b981")]:
            if k in v:
                labels.append(name)
                means.append(v[k]["mean_ms"])
                cols.append(c)
    if "rawaudio_lite" in ben["models"]:
        a = ben["models"]["rawaudio_lite"]
        for k, name, c in [("fp32_cpu", "语音 FP32\n(ONNX CPU)", "#fbbf24"),
                           ("int8_cpu", "语音 INT8\n(ONNX CPU)", "#d97706"),
                           ("fp16_gpu", "语音 FP16\n(RTX5060)", "#059669")]:
            if k in a:
                labels.append(name)
                means.append(a[k]["mean_ms"])
                cols.append(c)
    bars = ax2.bar(np.arange(len(labels)), means, color=cols, width=0.55)
    for bar, m in zip(bars, means):
        ax2.text(bar.get_x() + bar.get_width() / 2, m + 0.5, f"{m:.2f} ms", ha="center", va="bottom", fontsize=8.5)
    ax2.axhline(30.0, color="#ef4444", ls="--", lw=1.4, label="实时目标阈值 (30 ms)")
    ax2.set_xticks(np.arange(len(labels)))
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("单次推理平均时延 (ms)")
    ax2.set_title("(b) ONNX Runtime 端侧推理时延实测")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = os.path.join(FIGDIR, "fig6_fusion_and_latency.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def plot_gradcam():
    ckpt = os.path.join(RUNS, "video_dual", "best.pt")
    if not os.path.exists(ckpt):
        return
    from mmd.gradcam import SFLiteGradCAM, overlay_cam
    from mmd.models.sf_litenet import SFLiteNet
    from train_video import to_tensor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = SFLiteNet("dual", pretrained=False).to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev))
    cam = SFLiteGradCAM(m)

    reals = sorted(glob.glob(os.path.join(ROOT, "data", "faces", "test", "real", "*.jpg")))[:4]
    fakes = [p.replace(os.sep + "real" + os.sep, os.sep + "fake" + os.sep) for p in reals]
    pairs = [(r, f) for r, f in zip(reals, fakes) if os.path.exists(f)]
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 4, figsize=(10.5, 2.7 * len(pairs)), dpi=180)
    if len(pairs) == 1:
        axes = [axes]
    cols_title = ["真实人脸原图", "真实人脸 Grad-CAM", "换脸伪造图", "换脸伪造 Grad-CAM"]
    for row_i, (rp, fp) in enumerate(pairs):
        r_img = cv2.imdecode(np.fromfile(rp, dtype=np.uint8), cv2.IMREAD_COLOR)
        f_img = cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_COLOR)
        pr, cr = cam(to_tensor(r_img).unsqueeze(0).to(dev))
        pf, cf = cam(to_tensor(f_img).unsqueeze(0).to(dev))
        imgs = [
            (r_img, f"Real (P_fake={pr*100:.1f}%)"),
            (overlay_cam(r_img, cr), "Grad-CAM 显著图"),
            (f_img, f"Fake (P_fake={pf*100:.1f}%)"),
            (overlay_cam(f_img, cf), "Grad-CAM 伪造热区"),
        ]
        for col_i, (im, sub) in enumerate(imgs):
            ax = axes[row_i][col_i]
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_xticks([])
            ax.set_yticks([])
            if row_i == 0:
                ax.set_title(cols_title[col_i], fontsize=10, fontweight="bold")
            ax.set_xlabel(sub, fontsize=8.5)
    plt.tight_layout()
    out = os.path.join(FIGDIR, "fig7_gradcam_showcase.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


if __name__ == "__main__":
    plot_video_ablation()
    plot_baseline_pareto()
    plot_audio_v2()
    plot_fusion_and_latency()
    plot_gradcam()
