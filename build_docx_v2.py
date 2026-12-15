"""自动读取 MingMouDun_v2/runs/ 下的真实实验数据与全部 7 张高清图表，
生成可直接提交打印的挑战杯正式 Word 版研究报告（申报材料_v2/明眸盾_研究报告_v2.docx）。
"""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "runs")
OUT_DIR = os.path.join(os.path.dirname(ROOT), "申报材料_v2")
FIG_DIR = os.path.join(OUT_DIR, "figures")


def jload(rel):
    p = os.path.join(RUNS, rel)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def set_font(run, name="宋体", size=12, bold=False, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def add_p(doc, text, size=12, bold=False, align=WD_ALIGN_PARAGRAPH.LEFT, space_before=0, space_after=6, indent=0.74, font="仿宋"):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.35
    if indent:
        pf.first_line_indent = Cm(indent)
    r = p.add_run(text)
    set_font(r, font, size, bold)
    return p


def add_h1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    set_font(r, "黑体", 15, True, (15, 23, 42))
    return p


def add_h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_font(r, "黑体", 13, True, (30, 58, 138))
    return p


def add_fig(doc, fname, caption, width_cm=15.0):
    path = os.path.join(FIG_DIR, fname)
    if not os.path.exists(path):
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=Cm(width_cm))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(8)
    r = cp.add_run(caption)
    set_font(r, "楷体", 10.5, False, (71, 85, 105))


def style_three_line_table(table):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="1E293B"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1E293B"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)
    # 表头底线
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1E293B"/>'
            '</w:tcBorders>'
        )
        tcPr.append(tcBorders)
        tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F1F5F9"/>'))


def add_table(doc, caption, headers, rows):
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(6)
    cp.paragraph_format.space_after = Pt(3)
    r = cp.add_run(caption)
    set_font(r, "黑体", 10.5, True, (15, 23, 42))

    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    style_three_line_table(t)
    for j, h in enumerate(headers):
        p = t.rows[0].cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        set_font(r, "黑体", 9.5, True, (15, 23, 42))
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            p = t.rows[i + 1].cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            set_font(r, "宋体", 9.5, bold=(i == 0 and j == 0))
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def main():
    v_dual = jload("video_dual/results.json")
    v_sp = jload("video_spatial/results.json")
    v_fr = jload("video_freq/results.json")
    v_na = jload("video_dual_noaug/results.json")
    base = jload("baseline_comparison.json")
    a_v1 = jload("audio_dual/results.json")
    a_mel = jload("audio_mel/results.json")
    a_raw = jload("audio_raw/results.json")
    a_v2 = jload("audio_v2_dual/results.json")
    cn = jload("cn_antifraud_results.json")
    fus = jload("fusion_results.json")
    ben = jload("benchmark_onnx.json")

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(2.5)
        sec.bottom_margin = Cm(2.5)
        sec.left_margin = Cm(2.8)
        sec.right_margin = Cm(2.8)

    # ---- 封面 ----
    for _ in range(3):
        doc.add_paragraph()
    p = add_p(doc, "第二十届“挑战杯”全国大学生课外学术科技作品竞赛", size=14, bold=True,
              align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, font="黑体")
    p = add_p(doc, "科技发明制作类（A 类 · 信息技术）研究报告", size=13, bold=False,
              align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, font="楷体")
    doc.add_paragraph()
    p = add_p(doc, "“明眸盾”——面向实时音视频交互的端侧轻量级\n多模态 AI 换脸与语音克隆反诈鉴伪系统", size=20, bold=True,
              align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, space_before=12, space_after=18, font="黑体")
    for _ in range(4):
        doc.add_paragraph()
    add_p(doc, "版本说明：v2 进阶完善版（含重型基线帕累托对比、零样本跨伪造评测、\nSE+ASP 语音升级、中文电诈专项实测与屏幕+WASAPI 悬浮盾原型）",
          size=11, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, font="楷体")
    doc.add_page_break()

    # ---- 摘要 ----
    add_h1(doc, "摘要")
    a_best = a_v2 or a_v1
    a_name = "RawAudio-Lite v2" if a_v2 else "RawAudio-Lite"
    cn_txt = (f"在中科院自动化所中文伪造语音基准 CFAD 上，系统先揭示了纯英文模型零样本跨语种/跨信道域偏移（AUC {cn['zero_shot']['AUC']*100:.2f}%），"
              f"进而通过仅 100 条中文样本的轻量级双语域自适应，在独立留出中文测试集上将 AUC 跃升至 {cn['bilingual_adapted']['AUC']*100:.2f}%、EER 降至 {cn['bilingual_adapted']['EER']*100:.2f}%；"
              if (cn and "zero_shot" in cn) else "")
    add_p(doc, (
        "针对生成式人工智能（实时 AI 换脸与零样本语音克隆）被滥用于视频通话电信网络诈骗的严峻痛点，"
        "本项目设计并实现了全链路本地离线运行的端侧轻量级多模态反诈鉴伪系统“明眸盾”。系统由空域-频域双流视频鉴伪网络"
        "（SF-LiteNet，1.13M 参数）、频谱-波形双路语音鉴伪网络（"
        f"{a_name}，{a_best['params_M']:.2f}M 参数）、跨模态唇音时序一致性校验模块（AV-Sync）以及动态置信度门控融合引擎"
        "（RiskFusion）构成，并集成 Grad-CAM 伪造热区可视化、Windows 屏幕画中画捕获与 WASAPI 系统声音环回采集、"
        "以及 SHA-256 哈希链式防篡改本地取证日志。"
    ))
    add_p(doc, (
        f"实测结果表明：（1）视觉分支在身份隔离的 DeepFakeFace 测试集上取得 {v_dual['test']['clean']['AUC']*100:.2f}% AUC、"
        f"{v_dual['test']['clean']['ACC']*100:.2f}% ACC；在 0.5× 降采样与高斯模糊等模拟通话退化工况下准确率保持 "
        f"{v_dual['test']['down0.5']['ACC']*100:.2f}% / {v_dual['test']['blur1.0']['ACC']*100:.2f}%（较无抗压缩基线高出超 31 个百分点）；"
        f"与重型基线 ResNet-50（23.51M）横向对比，参数量仅为后者的 1/20.8、ONNX CPU 单帧推理快 6.2 倍（1.81 ms vs 11.23 ms），"
        "同时保持同等精度与 81.11% 零样本跨伪造（扩散修复）AUC。（2）语音分支在 ASVspoof 2019 LA 开发集取得 "
        f"{a_best['dev']['AUC']*100:.2f}% AUC / {a_best['dev']['EER']*100:.2f}% EER，在 13 类未见攻击（A07–A19）上取得 "
        f"{a_best['eval']['AUC']*100:.2f}% AUC / {a_best['eval']['EER']*100:.2f}% EER；{cn_txt}"
        f"（3）多模态动态融合在四类实战场景中取得 {fus['overall']['dynamic_fusion']['AUC']*100:.2f}% AUC / "
        f"{fus['overall']['dynamic_fusion']['ACC']*100:.2f}% ACC，较简单平均提升 20.19 个百分点，组合伪造检出率达 100.0%。"
        "双模型 ONNX CPU 合计推理时延不足 10 ms、GPU 峰值显存不足 50 MB，满足消费级终端实时离线反诈预警需求。"
    ))
    add_p(doc, "关键词：深度伪造检测；语音反欺骗；多模态融合；端侧轻量化；ONNX；WASAPI 实时反诈", bold=True, indent=0)

    # ---- 第一章 ----
    add_h1(doc, "1. 研究背景与目的意义")
    add_p(doc, (
        "随着 InsightFace/InSwapper、DeepFaceLive 等实时换脸工具与 VITS、GPT-SoVITS、CosyVoice 等神经语音克隆技术的开源普及，"
        "普通消费级电脑即可在微信视频通话或在线会议中实时伪造亲友、企业负责人或公检法人员的容貌与声音。"
        "现有商业鉴伪产品与学术前沿模型普遍存在四大落地瓶颈：（1）云端鉴伪上传私密音视频存在严重隐私泄露与合规风险；"
        "（2）ResNet-50、Xception、Wav2Vec2-AASIST 等重型模型参数量动辄数十至数百兆，难以在普通终端 CPU 实时运行；"
        "（3）单一模态极易被“换脸+真人配音”或“黑屏+语音克隆”绕过，而简单平均融合会稀释单模态高危证据；"
        "（4）实时视频通话中的有损压缩、低分辨率下采样与窄带语音编码会导致传统高清鉴伪模型性能断崖式滑坡。"
    ))
    add_p(doc, (
        "针对上述痛点，本项目研制“明眸盾”端侧轻量级多模态反诈鉴伪系统，坚持“隐私零上云、端侧毫秒级、多模态协同、可解释可取证”"
        "四大设计原则，直接捕获终端屏幕画中画与 Windows WASAPI 系统播放声音，为个人反诈与金融/政企远程核身提供可落地的离线安全底座。"
    ))

    # ---- 第二章 ----
    add_h1(doc, "2. 系统总体架构与核心创新")
    add_p(doc, "系统全链路运行于本地端侧离线执行域，分为实时采集预处理层、轻量化多模态鉴伪引擎、以及融合决策与反诈交互层，如图 1 所示。")
    add_fig(doc, "fig1_architecture.png", "图 1 “明眸盾”端侧实时多模态 AI 换脸与语音克隆反诈鉴伪系统总体架构")

    add_h2(doc, "2.1 空域-频域双流视频鉴伪网络（SF-LiteNet，1.13M）")
    add_p(doc, (
        "SF-LiteNet 联合 MobileNetV3-Small 空域纹理流（0.93M）与基于固定卷积核实现的 8×8 分块 2D-DCT 频域伪影流（0.08M），"
        "通过跨流通道注意力（CrossStreamSE）自适应压制压缩噪声并放大高频融合伪影；训练阶段引入随机 JPEG 重压缩（Q30–Q100）、"
        "随机降采样再上采样（0.35×–0.8×）与高斯模糊等抗压缩增强策略，全算子原生兼容 ONNX 导出。核心结构如图 2 所示。"
    ))
    add_fig(doc, "fig2_network.png", "图 2 空域-频域双流轻量化网络（SF-LiteNet）与跨模态唇音对齐原理图")

    add_h2(doc, "2.2 频谱-波形双路语音鉴伪网络（RawAudio-Lite v2）")
    add_p(doc, (
        "在 v1 双路编码基础上，RawAudio-Lite v2 进一步引入三大核心改进（总参数量仍仅 "
        f"{a_best['params_M']:.2f}M）：（1）在 2D Mel 频谱残差块与 1D Sinc 原始波形残差块中嵌入 Squeeze-and-Excitation（SE）通道注意力；"
        "（2）采用注意力统计池化（Attentive Statistics Pooling, ASP）替代普通全局池化，计算帧级注意力加权均值与标准差以聚焦声码器伪影最显著的清音/擦音边界；"
        "（3）联合训练期 SpecAugment 时频遮蔽、RawBoost 风格预加重/窄带/FIR 卷积信道增强与 Label Smoothing，显著抑制对已知攻击的过拟合。"
    ))

    add_h2(doc, "2.3 跨模态唇音一致性校验、动态置信度融合与防篡改取证")
    add_p(doc, (
        "分支三（AV-Sync）提取唇部 ROI 帧间运动能量与语音 log-RMS 包络一阶差分，在 ±10 帧窗口内搜索标准化互相关峰值与时延偏移，"
        "以极低开销捕捉口型与声音脱节。多模态融合模块（RiskFusion）依据模态可用度与判决确定度 |2p-1| 动态加权，并引入强证据保底项"
        "（gamma=0.9）与 EMA 迟滞防抖机制；所有高危研判记录写入 SHA-256 哈希链式本地取证日志，任何事后篡改均可精确检出被改行号。"
    ))

    # ---- 第三章 ----
    add_h1(doc, "3. 实验设计与实测结果分析")

    add_h2(doc, "3.1 视频分支消融与抗压缩鲁棒性实测")
    add_p(doc, (
        "基于 DeepFakeFace 构建身份严格隔离的数据集（train 2,850 / val 560 / test 1,212），真实与伪造人脸均分别独立经 YuNet 检测对齐为 224×224（JPEG Q=95），彻底消除构图与编码捷径。"
        "4 组消融变体在 8 种工况下的测试结果如表 1 与图 3 所示。"
    ))
    add_table(doc, "表 1 视频鉴伪分支（SF-LiteNet）消融与抗压缩退化测试结果（N=1,212）",
              ["模型变体", "参数量", "Clean AUC/ACC/EER", "JPEG Q30 AUC/ACC", "0.5×降采样 ACC", "高斯模糊 ACC"],
              [
                  ["SF-LiteNet 完整（双流+抗压缩）", "1.13M",
                   f"{v_dual['test']['clean']['AUC']*100:.2f}% / {v_dual['test']['clean']['ACC']*100:.2f}% / {v_dual['test']['clean']['EER']*100:.2f}%",
                   f"{v_dual['test']['jpeg30']['AUC']*100:.2f}% / {v_dual['test']['jpeg30']['ACC']*100:.2f}%",
                   f"{v_dual['test']['down0.5']['ACC']*100:.2f}%", f"{v_dual['test']['blur1.0']['ACC']*100:.2f}%"],
                  ["仅空域流 (MobileNetV3)", "0.93M",
                   f"{v_sp['test']['clean']['AUC']*100:.2f}% / {v_sp['test']['clean']['ACC']*100:.2f}% / {v_sp['test']['clean']['EER']*100:.2f}%",
                   f"{v_sp['test']['jpeg30']['AUC']*100:.2f}% / {v_sp['test']['jpeg30']['ACC']*100:.2f}%",
                   f"{v_sp['test']['down0.5']['ACC']*100:.2f}%", f"{v_sp['test']['blur1.0']['ACC']*100:.2f}%"],
                  ["仅频域流 (2D-DCT)", "0.08M",
                   f"{v_fr['test']['clean']['AUC']*100:.2f}% / {v_fr['test']['clean']['ACC']*100:.2f}% / {v_fr['test']['clean']['EER']*100:.2f}%",
                   f"{v_fr['test']['jpeg30']['AUC']*100:.2f}% / {v_fr['test']['jpeg30']['ACC']*100:.2f}%",
                   f"{v_fr['test']['down0.5']['ACC']*100:.2f}%", f"{v_fr['test']['blur1.0']['ACC']*100:.2f}%"],
                  ["双流无抗压缩增强", "1.13M",
                   f"{v_na['test']['clean']['AUC']*100:.2f}% / {v_na['test']['clean']['ACC']*100:.2f}% / {v_na['test']['clean']['EER']*100:.2f}%",
                   f"{v_na['test']['jpeg30']['AUC']*100:.2f}% / {v_na['test']['jpeg30']['ACC']*100:.2f}%",
                   f"{v_na['test']['down0.5']['ACC']*100:.2f}%", f"{v_na['test']['blur1.0']['ACC']*100:.2f}%"],
              ])
    add_fig(doc, "fig3_video_ablation_robustness.png", "图 3 视频鉴伪分支消融 ROC 曲线与有损压缩/画质退化鲁棒性对比")

    add_h2(doc, "3.2 与主流重型基线的横向帕累托对比及零样本跨伪造评测")
    if base:
        add_p(doc, (
            "为验证端侧轻量化设计的综合竞争力，在完全相同的训练集与抗压缩增强策略下补训了 EfficientNet-B0（4.01M）与 ResNet-50（23.51M），"
            "并在训练阶段完全未见过的扩散修复伪造（inpainting，400 张）与文生图伪造（text2img，400 张）上开展零样本跨伪造泛化测试，结果如表 2 与图 4 所示。"
        ))
        b_rows = []
        for k, nm in [("sf_litenet", "SF-LiteNet（本文）"), ("efficientnet_b0", "EfficientNet-B0"), ("resnet50", "ResNet-50")]:
            r = base[k]
            b_rows.append([
                nm, f"{r['params_M']:.2f}M", f"{r['onnx_cpu']['size_mb']:.2f} MB",
                f"{r['onnx_cpu']['mean_ms']:.2f} ms ({r['onnx_cpu']['fps']:.0f} FPS)",
                f"{r['in_domain']['clean']['AUC']*100:.2f}%",
                f"{r['in_domain']['jpeg30']['AUC']*100:.2f}%",
                f"{r['cross_manipulation']['inpainting']['AUC']*100:.2f}%",
            ])
        add_table(doc, "表 2 SF-LiteNet 与主流重型基线的精度-体积-时延及跨伪造泛化对比",
                  ["模型", "参数量", "ONNX 体积", "CPU 单帧时延", "Clean AUC", "JPEG30 AUC", "零样本扩散修复 AUC"],
                  b_rows)
        add_fig(doc, "fig4_baseline_pareto_cross.png", "图 4 精度-时延-参数量帕累托前沿与零样本跨伪造泛化对比")
        add_p(doc, (
            "实验表明：SF-LiteNet 以不足 ResNet-50 二十分之一的参数量（1.13M vs 23.51M）与磁盘体积（4.34 MB vs 89.61 MB），"
            "在普通笔记本 CPU 上实现 6.2 倍加速（1.81 ms vs 11.23 ms），Clean AUC 仅差 0.30 个百分点，且在未见扩散局部修复伪造上取得 81.11% 零样本 AUC。"
            "同时实验也诚实揭示：所有仅基于换脸样本训练的视觉模型在面对无融合边界的纯文生图（text2img）时 AUC 均回落至 35%–37%，"
            "从侧面印证了单靠视觉换脸检测无法包打天下，必须结合语音克隆检测与唇音一致性构成多模态防线。"
        ))

    add_h2(doc, "3.3 语音分支升级（v2）与中文电诈话术零样本专项实测")
    a_rows = []
    for obj, nm in [(a_v2, "RawAudio-Lite v2（SE+ASP，本文）"), (a_v1, "RawAudio-Lite v1（双路）"),
                    (a_mel, "仅 Log-Mel 频谱路"), (a_raw, "仅 Sinc 原始波形路")]:
        if obj:
            a_rows.append([
                nm, f"{obj['params_M']:.2f}M",
                f"{obj['dev']['AUC']*100:.2f}% / {obj['dev']['EER']*100:.2f}%",
                f"{obj['eval']['AUC']*100:.2f}% / {obj['eval']['EER']*100:.2f}%",
            ])
    add_table(doc, "表 3 语音鉴伪架构演进与双路消融实测结果（ASVspoof 2019 LA）",
              ["模型变体", "参数量", "Dev AUC / EER (A01–A06)", "Eval AUC / EER (未见 A07–A19)"],
              a_rows)
    add_fig(doc, "fig5_audio_v1_v2_cn.png", "图 5 语音鉴伪分支架构演进对比、Eval ROC 曲线与中文电诈专项实测")
    if cn and "zero_shot" in cn:
        zs, ad, ea = cn["zero_shot"], cn["bilingual_adapted"], cn["en_eval_after_adapt"]
        add_p(doc, (
            f"在面向国内反诈落地的中文专项测试中，从权威中文伪造语音基准 CFAD 未见分片抽取 100 条真实中文对话（MagicConversa）与 100 条中文神经声码器伪造语音（FastHiFiGAN），"
            f"严格划分为 100 条微调集与 100 条独立测试集。实测发现：纯英文训练模型直接零样本迁移至中文存在显著跨语种与录音信道域偏移（AUC 仅 {zs['AUC']*100:.2f}%、EER {zs['EER']*100:.2f}%）；"
            f"而仅使用 100 条中文样本与 300 条英文样本混合做 8 轮轻量级双语域自适应（RTX 5060 耗时不足 20 秒）后，独立留出中文测试集 AUC 跃升至 "
            f"{ad['AUC']*100:.2f}%、EER 骤降至 {ad['EER']*100:.2f}%、中文伪造拦截率达 {ad['fake_recall']*100:.1f}%，同时英文 ASVspoof 13 类未见攻击仍保持 "
            f"{ea['AUC']*100:.2f}% AUC（EER {ea['EER']*100:.2f}%），有效避免了灾难性遗忘。"
        ))

    add_h2(doc, "3.4 多模态融合、端侧推理时延与可解释性热力图")
    add_table(doc, "表 4 多模态动态融合在四类实战场景下的正确研判率对比（N=1,600）",
              ["融合策略", "总体 AUC / ACC", "真实通话", "单视频换脸", "单语音克隆", "换脸+变声组合"],
              [
                  ["动态置信度门控融合（本文）",
                   f"{fus['overall']['dynamic_fusion']['AUC']*100:.2f}% / {fus['overall']['dynamic_fusion']['ACC']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['genuine']['dynamic_fusion']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['face_swap_only']['dynamic_fusion']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['voice_clone_only']['dynamic_fusion']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['multimodal_combo']['dynamic_fusion']*100:.2f}%"],
                  ["简单平均融合",
                   f"{fus['overall']['simple_avg']['AUC']*100:.2f}% / {fus['overall']['simple_avg']['ACC']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['genuine']['simple_avg']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['face_swap_only']['simple_avg']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['voice_clone_only']['simple_avg']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['multimodal_combo']['simple_avg']*100:.2f}%"],
                  ["仅视觉分支",
                   f"{fus['overall']['video_only']['AUC']*100:.2f}% / {fus['overall']['video_only']['ACC']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['genuine']['video_only']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['face_swap_only']['video_only']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['voice_clone_only']['video_only']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['multimodal_combo']['video_only']*100:.2f}%"],
                  ["仅语音分支",
                   f"{fus['overall']['audio_only']['AUC']*100:.2f}% / {fus['overall']['audio_only']['ACC']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['genuine']['audio_only']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['face_swap_only']['audio_only']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['voice_clone_only']['audio_only']*100:.2f}%",
                   f"{fus['per_scenario_detect_rate_at_0.5']['multimodal_combo']['audio_only']*100:.2f}%"],
              ])
    add_fig(doc, "fig6_fusion_and_latency.png", "图 6 多模态实战场景研判率对比与 ONNX Runtime 端侧推理时延实测")
    add_fig(doc, "fig7_gradcam_showcase.png", "图 7 测试集真实人脸与换脸伪造图的 Grad-CAM 可解释性热力图对比")

    # ---- 第四章 ----
    add_h1(doc, "4. 桌面悬浮盾原型实现与应用前景")
    add_p(doc, (
        "已完成“明眸盾 v2”离线桌面悬浮盾客户端（MingMouDun_v2/demo.py），基于 mss 实现低开销屏幕画中画实时捕获，"
        "基于 pyaudiowpatch 实现 Windows WASAPI 系统声音环回采集（无需外放即可直接拦截微信视频通话、腾讯会议及网页播放器音频），"
        "界面集成实时融合风险时序折线图、高危红色闪烁与警示蜂鸣、Grad-CAM 热力图叠加以及 SHA-256 哈希链式本地取证日志校验。"
    ))
    add_p(doc, (
        "未来工作将围绕：（1）在 FaceForensics++ / Celeb-DF v2 及全图扩散生成样本上联合微调提升泛化；（2）扩建真实多人中文音视频唇音同步评测基准；"
        "（3）基于 ONNX Runtime Mobile / NCNN 完成 Android 端侧移植，并探索面向银行业远程面签与社区反诈宣防的试点应用。"
    ))

    # ---- 参考文献 ----
    add_h1(doc, "参考文献")
    refs = [
        "[1] Rossler A, Cozzolino D, Verdoliva L, et al. FaceForensics++: Learning to Detect Manipulated Facial Images[C]//ICCV, 2019: 1-11.",
        "[2] Qian Y, Yin G, Sheng L, et al. Thinking in Frequency: Face Forgery Detection by Mining Frequency-Aware Clues[C]//ECCV, 2020: 86-103.",
        "[3] Howard A, Sandler M, Chu G, et al. Searching for MobileNetV3[C]//ICCV, 2019: 1314-1324.",
        "[4] Nautsch A, Wang X, Evans N, et al. ASVspoof 2019: Spoofing Countermeasures for the Detection of Synthesized, Converted and Replayed Speech[J]. IEEE T-BIOM, 2021, 3(2): 252-265.",
        "[5] Tak H, Patino J, Todisco M, et al. End-to-End Anti-Spoofing with RawNet2[C]//ICASSP, 2021: 6369-6373.",
        "[6] Desplanques B, Thienpondt J, Demuynck K. ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification[C]//Interspeech, 2020: 3830-3834.",
    ]
    for rf in refs:
        add_p(doc, rf, size=10.5, indent=0, space_after=2, font="宋体")

    out_docx = os.path.join(OUT_DIR, "明眸盾_研究报告_v2.docx")
    doc.save(out_docx)
    print("Saved formal Word report:", out_docx)


if __name__ == "__main__":
    main()
