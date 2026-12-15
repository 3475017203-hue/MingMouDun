# 🛡 明眸盾（MingMouDun）

**面向实时音视频交互的端侧轻量级多模态 AI 换脸与语音克隆反诈鉴伪系统**  
*第二十届“挑战杯”全国大学生课外学术科技作品竞赛（科技发明制作 A 类 · 信息技术）*

---

## 一、项目简介

针对生成式 AI（Deepfake 实时换脸、零样本神经语音克隆）被滥用于微信视频通话、在线会议电信网络诈骗的现实威胁，本项目设计并实现了一套**全链路本地离线运行（隐私零上云）**的端侧多模态反诈鉴伪系统。

核心特点：
- **极轻量化端侧部署**：视觉模型 `SF-LiteNet`（**1.13M 参数 / 4.34 MB**）+ 语音模型 `RawAudio-Lite v2`（**0.72M 参数 / 3.85 MB**），双模型合计不足 2M 参数；普通笔记本 CPU 单帧视觉推理仅 **1.70–1.81 ms（>550 FPS）**，4 秒语音推理仅 **5.71 ms**，GPU 峰值显存 **< 50 MB**。
- **空域-频域双流抗压缩视觉鉴伪**：MobileNetV3 空域纹理流 + 8×8 分块 2D-DCT 频域伪影流 + 跨流通道注意力（CrossStreamSE）+ 抗压缩退化训练，显著抵御实时视频通话低码率、降采样与模糊退化。
- **频谱-波形双路语音反欺骗 + 中英双语域自适应**：纯卷积可导 STFT/Log-Mel 频谱路 + 可学习 Sinc 原始波形路 + SE 通道注意力 + 注意力统计池化（ASP）+ SpecAugment/RawBoost 增强，覆盖英文 ASVspoof 2019 LA 未见攻击与中科院自动化所 CFAD 中文伪造语音基准。
- **跨模态唇音同步 + 动态置信度融合 + 防篡改存证**：结合唇部运动与语音包络互相关校验、带强证据保底的动态置信度融合、Grad-CAM 伪造区域热力图可视化，以及 SHA-256 哈希链式本地取证日志。
- **开箱即用的桌面悬浮盾原型**：支持**框选屏幕画中画实时捕获（`mss`）+ Windows WASAPI 系统声音环回（`pyaudiowpatch`）**，无需外放即可直接监测 B 站 / 微信视频 / 腾讯会议画面与播放声音。

---

## 二、系统架构与网络原理

### 1. 系统总体架构
![系统总体架构](docs/figures/fig1_architecture.png)

### 2. 核心网络与跨模态唇音对齐原理
![核心网络原理](docs/figures/fig2_network.png)

---

## 三、核心实测指标（全部本地真实跑出）

### 1. 视频鉴伪分支消融与抗压缩鲁棒性（DeepFakeFace 身份隔离测试集，N=1,212）

| 模型变体 | 参数量 | Clean AUC / ACC / EER | JPEG Q30 AUC / ACC | 0.5×降采样 ACC | 高斯模糊 ACC |
| --- | --- | --- | --- | --- | --- |
| **SF-LiteNet 双流+抗压缩（完整）** | **1.13M** | **98.01% / 94.06% / 6.35%** | **96.52% / 92.14%** | **91.97%** | **91.47%** |
| 仅空域流（MobileNetV3） | 0.93M | 97.89% / 93.81% / 6.61% | 96.67% / 92.06% | 92.14% | 92.81% |
| 仅频域流（2D-DCT） | 0.08M | 81.13% / 69.82% / 27.34% | 78.52% / 71.91% | 63.55% | 62.96% |
| 双流无抗压缩增强 | 1.13M | 97.64% / 92.31% / 7.94% | 93.49% / 81.77% | 59.87% | 59.70% |

![视频消融与抗压缩](docs/figures/fig3_video_ablation_robustness.png)

### 2. 主流重型基线横向帕累托对比与零样本跨伪造泛化

| 模型 | 参数量 | ONNX 体积 | CPU 单帧延迟 | Clean AUC | JPEG Q30 AUC | 零样本扩散修复 (`inpainting`) AUC |
| --- | --- | --- | --- | --- | --- | --- |
| **SF-LiteNet（本文）** | **1.13M (1×)** | **4.34 MB** | **1.81 ms (552 FPS)** | **98.01%** | **96.52%** | **81.11%** |
| EfficientNet-B0 | 4.01M (3.6×) | 15.29 MB | 3.71 ms (270 FPS) | 98.55% | 97.63% | 84.14% |
| ResNet-50 | 23.51M (20.8×) | 89.61 MB | 11.23 ms (89 FPS) | 98.31% | 97.25% | 82.60% |

![重型基线帕累托对比](docs/figures/fig4_baseline_pareto_cross.png)

### 3. 语音鉴伪架构演进（ASVspoof 2019 LA）与中文 CFAD 双语域自适应

| 模型变体 | 参数量 | Dev AUC / EER (A01–A06) | Eval AUC / EER (13 类未见攻击 A07–A19) | 中文 CFAD 留出测试集 |
| --- | --- | --- | --- | --- |
| **RawAudio-Lite v2（双语域自适应）** | **0.72M** | **99.35% / 3.94%** | **94.87% / 9.83%** | **AUC 99.96% / EER 2.00%（拦截率 98.0%）** |
| RawAudio-Lite v2（仅英文训练） | 0.72M | 99.35% / 3.94% | 94.07% / 10.79% | 零样本 AUC 34.40%（暴露跨信道域偏移） |
| RawAudio-Lite v1（双路） | 0.58M | 98.17% / 4.37% | 93.80% / 12.92% | — |
| 仅 Log-Mel 频谱路 | 0.35M | 98.20% / 6.62% | 88.88% / 17.67% | — |
| 仅 Sinc 原始波形路 | 0.23M | 97.31% / 6.06% | 84.51% / 24.42% | — |

![语音消融与中文实测](docs/figures/fig5_audio_v1_v2_cn.png)

### 4. 多模态融合、端侧时延与 Grad-CAM 可解释性展示

![多模态融合与时延](docs/figures/fig6_fusion_and_latency.png)
![Grad-CAM 热力图](docs/figures/fig7_gradcam_showcase.png)

---

## 四、目录结构

```text
MingMouDun/
├── demo.py                      # 桌面反诈悬浮盾客户端（框选屏幕捕获 + WASAPI 系统声音环回 + 实时风险曲线 + Grad-CAM + 取证日志）
├── 启动明眸盾v2悬浮盾.bat        # Windows 一键启动脚本
├── mmd/
│   ├── models/
│   │   ├── sf_litenet.py        # 分支一：空域-频域双流轻量化视频鉴伪网络 (1.13M)
│   │   ├── rawaudio_lite.py     # 分支二 v1：Log-Mel + Sinc 原始波形双路语音鉴伪网络 (0.58M)
│   │   └── rawaudio_lite_v2.py  # 分支二 v2：SE 通道注意力 + 注意力统计池化 (ASP) + SpecAugment (0.72M)
│   ├── face.py                  # YuNet 轻量级人脸检测、对齐裁剪与唇部 ROI 提取
│   ├── av_sync.py               # 分支三：跨模态唇音时序一致性校验
│   ├── fusion.py                # 动态置信度门控融合 (RiskFusion) + SHA-256 哈希链取证日志 (EvidenceLog)
│   ├── gradcam.py               # SF-LiteNet Grad-CAM 可解释性伪造热力图生成
│   └── metrics.py               # AUC / ACC / EER 评测指标
├── tools/
│   ├── remote_io.py             # HTTP Range 长连接按需流式读取工具
│   ├── fetch_faces.py           # DeepFakeFace 子集按需抽取
│   ├── prepare_faces.py         # 独立人脸检测对齐裁剪与身份桶划分
│   ├── fetch_cross_fakes.py     # 未见跨伪造类型 (inpainting / text2img) 抽取
│   ├── fetch_audio.py           # ASVspoof 2019 LA 多攻击均衡抽取
│   └── eval_cn_antifraud.py     # 中科院 CFAD 中文伪造语音评测
├── train_video.py               # 视频分支训练、消融与抗压缩退化测试
├── train_baselines.py           # EfficientNet-B0 / ResNet-50 横向基线训练与 ONNX 测速
├── train_audio.py               # 语音分支 v1 训练与消融
├── train_audio_v2.py            # 语音分支 v2 训练与 ONNX 导出
├── adapt_cn_cfad.py             # 中英双语轻量级域自适应
├── eval_fusion.py               # 多模态四类实战场景融合与防篡改日志校验
├── export_onnx.py               # ONNX FP32 / INT8 导出与端侧 CPU/GPU 时延实测
├── make_charts_v2.py            # 实验图表一键生成
├── build_docx_v2.py             # 挑战杯正式 Word 版研究报告一键生成
├── weights/                     # 预训练端侧轻量化 ONNX 权重（开箱即用）
├── runs/                        # 全部实验实测指标 JSON 记录
└── docs/figures/                # 系统架构图与实验高清配图
```

---

## 五、快速上手

### 1. 安装依赖
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 直接运行桌面反诈悬浮盾（仓库已内置轻量化 ONNX 权重，无需重新训练）
```bash
python demo.py
```
- 点击 **「🎯 框选屏幕+声音守护」**，拖动鼠标框住 B 站 / 微信视频 / 腾讯会议播放窗口，即可开启端侧实时反诈监测与 WASAPI 系统声音环回预警；
- 也支持 **「📷 摄像头+麦克风」**、**「🎬 视频文件」**、**「🖼 图片」**、**「🎙 音频」** 离线检测，以及 **SHA-256 哈希链取证日志导出与防篡改校验**。

### 3. 复现训练与评测流程（可选，需 CUDA GPU）
```bash
# 1. 拉取并预处理人脸与语音子集
python tools/fetch_faces.py 8
python tools/prepare_faces.py
python tools/fetch_audio.py train validation

# 2. 训练视频/语音主模型与消融实验
python train_video.py --mode dual --epochs 12
python train_audio_v2.py --epochs 28
python adapt_cn_cfad.py

# 3. 导出 ONNX、跑多模态融合评测并生成图表与 Word 报告
python export_onnx.py
python eval_fusion.py
python make_charts_v2.py
python build_docx_v2.py
```
