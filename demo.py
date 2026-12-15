"""“明眸盾 v2”端侧实时多模态 AI 换脸与语音克隆反诈悬浮盾 — 桌面原型演示程序。

v2 核心升级：
  1. 📺 屏幕画中画实时捕获 (mss) + Windows WASAPI 系统声音环回采集 (pyaudiowpatch)：
     无需麦克风外放，可直接对微信视频通话 / 腾讯会议 / 网页播放的 AI 换脸变声视频无感实时拦截；
  2. 📈 实时风险时序折线图：动态绘制综合风险分与低/中/高预警阈值线；
  3. 🔔 高危声光告警：连续越过 0.75 高危阈值时触发红色闪烁横幅与本地警示蜂鸣；
  4. 🛡 自动加载 RawAudio-Lite v2（SE+ASP）与 SF-LiteNet ONNX 端侧引擎 + Grad-CAM 热力图 + SHA-256 哈希链取证。
"""
import os
import threading
import time
import tkinter as tk
from collections import deque
from tkinter import filedialog, messagebox

import cv2
import mss
import numpy as np
import onnxruntime as ort
import soundfile as sf
from PIL import Image, ImageTk

from mmd.av_sync import frame_rms, mouth_motion, sync_prob, sync_score
from mmd.face import FaceDetector, crop_face, mouth_roi
from mmd.fusion import LEVELS, EvidenceLog, RiskFusion

ROOT = os.path.dirname(os.path.abspath(__file__))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

BG = "#0b1120"
CARD = "#162033"
FG = "#f8fafc"
MUTED = "#94a3b8"
COLORS = ("#10b981", "#f59e0b", "#ef4444")


def sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30, 30))))


def preprocess_face(bgr):
    x = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None, ...].astype(np.float32)


class WasapiLoopbackRecorder:
    """Windows WASAPI 系统声音环回采集器（直接捕获扬声器/通话播放音频，重采样至 16kHz）。"""

    def __init__(self, buf: deque):
        self.buf = buf
        self.pa = None
        self.stream = None
        self.src_sr = 48000
        self.channels = 2
        self.active = False

    def start(self):
        try:
            import pyaudiowpatch as pyaudio

            self.pa = pyaudio.PyAudio()
            wasapi = self.pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            spk = self.pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
            if not spk.get("isLoopbackDevice", False):
                for lb in self.pa.get_loopback_device_info_generator():
                    if spk["name"] in lb["name"]:
                        spk = lb
                        break
            self.src_sr = int(spk["defaultSampleRate"])
            self.channels = max(1, int(spk["maxInputChannels"]))

            def cb(in_data, frame_count, time_info, status):
                arr = np.frombuffer(in_data, dtype=np.float32)
                if self.channels > 1:
                    arr = arr.reshape(-1, self.channels).mean(axis=1)
                if self.src_sr != 16000 and len(arr) > 0:
                    n_out = max(1, int(round(len(arr) * 16000 / self.src_sr)))
                    arr = np.interp(np.linspace(0, len(arr) - 1, n_out), np.arange(len(arr)), arr).astype(np.float32)
                self.buf.extend(arr)
                return (None, pyaudio.paContinue)

            self.stream = self.pa.open(
                format=pyaudio.paFloat32,
                channels=self.channels,
                rate=self.src_sr,
                input=True,
                input_device_index=spk["index"],
                frames_per_buffer=2048,
                stream_callback=cb,
            )
            self.stream.start_stream()
            self.active = True
            return True, spk["name"]
        except Exception as e:
            self.stop()
            return False, str(e)

    def stop(self):
        self.active = False
        if self.stream is not None:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        if self.pa is not None:
            try:
                self.pa.terminate()
            except Exception:
                pass
            self.pa = None


class EdgeEngine:
    def __init__(self):
        self.det = FaceDetector(0.6)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]

        v_onnx = os.path.join(ROOT, "weights", "sf_litenet_fp32.onnx")
        a_v2 = os.path.join(ROOT, "weights", "rawaudio_lite_v2_fp32.onnx")
        a_v1 = os.path.join(ROOT, "weights", "rawaudio_lite_fp32.onnx")
        a_onnx = a_v2 if os.path.exists(a_v2) else a_v1

        self.v_sess = ort.InferenceSession(v_onnx, sess_options=so, providers=providers) if os.path.exists(v_onnx) else None
        self.a_sess = ort.InferenceSession(a_onnx, sess_options=so, providers=providers) if os.path.exists(a_onnx) else None
        self.audio_tag = "RawAudio-Lite v2" if a_onnx == a_v2 else "RawAudio-Lite v1"
        self._cam = None
        self._torch_dev = "cpu"

    def _init_cam(self):
        if self._cam is not None:
            return True
        deploy_ckpt = os.path.join(ROOT, "runs", "video_dual_deploy", "best.pt")
        ckpt = deploy_ckpt if os.path.exists(deploy_ckpt) else os.path.join(ROOT, "runs", "video_dual", "best.pt")
        if not os.path.exists(ckpt):
            return False
        import torch
        from mmd.gradcam import SFLiteGradCAM
        from mmd.models.sf_litenet import SFLiteNet

        self._torch_dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = SFLiteNet("dual", pretrained=False)
        m.load_state_dict(torch.load(ckpt, map_location=self._torch_dev))
        m.to(self._torch_dev).eval()
        self._cam = SFLiteGradCAM(m)
        return True

    def infer_face(self, face_bgr, want_cam=False):
        t0 = time.perf_counter()
        inp = preprocess_face(face_bgr)
        cam_img = None
        if want_cam and self._init_cam():
            import torch
            from mmd.gradcam import overlay_cam

            xt = torch.from_numpy(inp).to(self._torch_dev)
            prob, cam_u8 = self._cam(xt)
            cam_img = overlay_cam(face_bgr, cam_u8, alpha=0.45)
        elif self.v_sess is not None:
            logit = float(self.v_sess.run(None, {"image": inp})[0][0])
            prob = sigmoid(logit)
        else:
            prob = 0.0
        return prob, (time.perf_counter() - t0) * 1000.0, cam_img

    def infer_audio(self, wav_16k):
        t0 = time.perf_counter()
        seg = 64000
        w = np.asarray(wav_16k, dtype=np.float32)
        if len(w) >= seg:
            w = w[-seg:]
        else:
            w = np.tile(w, int(np.ceil(seg / max(len(w), 1))))[:seg]
        if self.a_sess is not None:
            logit = float(self.a_sess.run(None, {"audio": w[None, :]})[0][0])
            prob = sigmoid(logit)
        else:
            prob = 0.0
        return prob, (time.perf_counter() - t0) * 1000.0


class MingMouDunV2App:
    def __init__(self, root):
        self.root = root
        self.root.title("明眸盾 v2 — 端侧实时多模态 AI 换脸与语音克隆反诈悬浮盾")
        self.root.geometry("1180x720")
        self.root.configure(bg=BG)

        self.engine = EdgeEngine()
        self.fusion = RiskFusion()
        self.log_path = os.path.join(ROOT, "runs", "demo_v2_evidence.jsonl")
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        self.elog = EvidenceLog(self.log_path)

        self.mode = None  # 'screen' | 'camera' | 'video' | None
        self.cap = None
        self.sct = None
        self.wasapi = None
        self.mic_stream = None
        self.audio_buf = deque(maxlen=64000)
        self.mouth_buf = deque(maxlen=40)
        self.risk_trace = deque(maxlen=90)
        self.last_beep = 0.0
        self.screen_region = None  # 用户框选的物理像素区域 dict(left,top,width,height)
        self.frame_idx = 0
        self.last_cam_img = None

        self.cam_var = tk.BooleanVar(value=True)
        self.top_var = tk.BooleanVar(value=False)
        self.beep_var = tk.BooleanVar(value=True)
        self.last_probs = (None, None, None)

        self._build_ui()

    def _build_ui(self):
        top = tk.Frame(self.root, bg=CARD, pady=8, padx=12)
        top.pack(fill=tk.X)
        tk.Label(top, text="🛡 明眸盾 v2 · 端侧实时反诈悬浮盾", bg=CARD, fg=FG,
                 font=("Microsoft YaHei UI", 13, "bold")).pack(side=tk.LEFT)

        btn_main = dict(bg="#0284c7", fg="white", relief=tk.FLAT, padx=10, pady=4,
                        font=("Microsoft YaHei UI", 9, "bold"), cursor="hand2")
        btn_sub = dict(bg="#2563eb", fg="white", relief=tk.FLAT, padx=9, pady=4,
                       font=("Microsoft YaHei UI", 9), cursor="hand2")

        tk.Button(top, text="🎯 框选屏幕+声音守护", command=self.select_and_guard, **btn_main).pack(side=tk.LEFT, padx=(14, 4))
        tk.Button(top, text="📷 摄像头+麦克风", command=self.start_camera, **btn_sub).pack(side=tk.LEFT, padx=3)
        tk.Button(top, text="🎬 视频文件", command=self.open_video, **btn_sub).pack(side=tk.LEFT, padx=3)
        tk.Button(top, text="🖼 图片", command=self.open_image, **btn_sub).pack(side=tk.LEFT, padx=3)
        tk.Button(top, text="🎙 音频", command=self.open_audio, **btn_sub).pack(side=tk.LEFT, padx=3)
        tk.Button(top, text="⏹ 停止", command=self.stop_all, bg="#475569", fg="white",
                  relief=tk.FLAT, padx=9, pady=4, font=("Microsoft YaHei UI", 9)).pack(side=tk.LEFT, padx=4)

        for text, var, cmd in [
            ("高危提示音", self.beep_var, None),
            ("Grad-CAM", self.cam_var, None),
            ("悬浮置顶", self.top_var, self.toggle_topmost),
        ]:
            tk.Checkbutton(top, text=text, variable=var, command=cmd, bg=CARD, fg=FG,
                           selectcolor=BG, activebackground=CARD, font=("Microsoft YaHei UI", 9)).pack(side=tk.RIGHT, padx=4)

        body = tk.Frame(self.root, bg=BG, padx=12, pady=10)
        body.pack(fill=tk.BOTH, expand=True)

        # 左：主画面 + 底部实时风险折线图
        left_col = tk.Frame(body, bg=BG)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        view_card = tk.Frame(left_col, bg=CARD, padx=6, pady=6)
        view_card.pack(fill=tk.BOTH, expand=True)
        self.video_lbl = tk.Label(
            view_card, bg="#020617", fg=MUTED, font=("Microsoft YaHei UI", 11),
            text="点击「📺 屏幕+系统声音环回守护」即可实时监测微信/会议/视频播放窗口\n全链路本地端侧离线执行 · 隐私零上云",
        )
        self.video_lbl.pack(fill=tk.BOTH, expand=True)

        curve_card = tk.Frame(left_col, bg=CARD, padx=10, pady=6)
        curve_card.pack(fill=tk.X, pady=(8, 0))
        tk.Label(curve_card, text="实时融合伪造风险时序曲线（黄线=中危 45% · 红线=高危 75%）",
                 bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(anchor="w")
        self.curve_cv = tk.Canvas(curve_card, height=96, bg="#020617", highlightthickness=0)
        self.curve_cv.pack(fill=tk.X, pady=(4, 0))

        # 右：仪表盘
        right = tk.Frame(body, bg=BG, width=350)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(12, 0))
        right.pack_propagate(False)

        self.alert_card = tk.Frame(right, bg=CARD, padx=14, pady=10)
        self.alert_card.pack(fill=tk.X, pady=(0, 8))
        self.status_lbl = tk.Label(self.alert_card, text="状态：待机（全链路本地离线）",
                                   bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9))
        self.status_lbl.pack(anchor="w")
        self.level_lbl = tk.Label(self.alert_card, text="待检测", bg=CARD, fg=COLORS[0],
                                  font=("Microsoft YaHei UI", 22, "bold"))
        self.level_lbl.pack(anchor="w", pady=(2, 2))
        self.score_lbl = tk.Label(self.alert_card, text=f"语音引擎: {self.engine.audio_tag} | ONNX CPU",
                                  bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9))
        self.score_lbl.pack(anchor="w")

        branch_card = tk.Frame(right, bg=CARD, padx=14, pady=10)
        branch_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(branch_card, text="多模态三分支实时置信度", bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(0, 4))
        self.bars = {}
        for key, title in [("vis", "分支一 · 视觉换脸 (SF-LiteNet)"),
                           ("audio", f"分支二 · 语音克隆 ({self.engine.audio_tag})"),
                           ("sync", "分支三 · 唇音一致性 (AV-Sync)")]:
            row = tk.Frame(branch_card, bg=CARD)
            row.pack(fill=tk.X, pady=3)
            lbl = tk.Label(row, text=f"{title}: --", bg=CARD, fg=FG, font=("Microsoft YaHei UI", 9))
            lbl.pack(anchor="w")
            cv = tk.Canvas(row, height=10, bg="#020617", highlightthickness=0)
            cv.pack(fill=tk.X, pady=(2, 0))
            bar = cv.create_rectangle(0, 0, 0, 10, fill="#38bdf8", width=0)
            self.bars[key] = (lbl, title, cv, bar)

        cam_card = tk.Frame(right, bg=CARD, padx=14, pady=8)
        cam_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(cam_card, text="可解释性伪造热力图 (Grad-CAM)", bg=CARD, fg=MUTED,
                 font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(0, 4))
        self.cam_lbl = tk.Label(cam_card, bg="#020617", width=180, height=145, text="等待人脸输入", fg=MUTED)
        self.cam_lbl.pack()

        foot = tk.Frame(right, bg=CARD, padx=14, pady=8)
        foot.pack(fill=tk.BOTH, expand=True)
        self.vu_lbl = tk.Label(foot, text="系统声音电平 (WASAPI): 待机", bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9))
        self.vu_lbl.pack(anchor="w")
        self.vu_cv = tk.Canvas(foot, height=8, bg="#020617", highlightthickness=0)
        self.vu_cv.pack(fill=tk.X, pady=(2, 6))
        self.vu_bar = self.vu_cv.create_rectangle(0, 0, 0, 8, fill="#38bdf8", width=0)
        self.perf_lbl = tk.Label(foot, text="视觉耗时: -- ms  |  语音耗时: -- ms", bg=CARD, fg=MUTED,
                                 font=("Microsoft YaHei UI", 9))
        self.perf_lbl.pack(anchor="w", pady=(0, 6))
        tk.Button(foot, text="🔒 记录并导出防篡改取证日志", command=self.record_evidence,
                  bg="#059669", fg="white", relief=tk.FLAT, pady=5, font=("Microsoft YaHei UI", 9, "bold")).pack(fill=tk.X, pady=3)
        tk.Button(foot, text="✅ 校验取证日志 SHA-256 哈希链", command=self.verify_evidence,
                  bg="#334155", fg="white", relief=tk.FLAT, pady=5, font=("Microsoft YaHei UI", 9)).pack(fill=tk.X, pady=3)

    def toggle_topmost(self):
        self.root.attributes("-topmost", self.top_var.get())

    def _draw_curve(self):
        cv = self.curve_cv
        cv.delete("all")
        w = max(cv.winfo_width(), 600)
        h = max(cv.winfo_height(), 90)
        y45 = int(h * (1 - 0.45))
        y75 = int(h * (1 - 0.75))
        cv.create_line(0, y45, w, y45, fill="#f59e0b", dash=(4, 4))
        cv.create_line(0, y75, w, y75, fill="#ef4444", dash=(4, 4))
        if len(self.risk_trace) < 2:
            return
        pts = []
        n = len(self.risk_trace)
        for i, val in enumerate(self.risk_trace):
            x = int(i / max(n - 1, 1) * (w - 8)) + 4
            y = int((1.0 - min(max(val, 0.0), 1.0)) * (h - 8)) + 4
            pts.extend([x, y])
        last = self.risk_trace[-1]
        col = COLORS[2] if last >= 0.75 else COLORS[1] if last >= 0.45 else COLORS[0]
        cv.create_line(*pts, fill=col, width=2.2, smooth=True)

    def _update_bar(self, key, val):
        lbl, title, cv, bar = self.bars[key]
        if val is None:
            lbl.config(text=f"{title}: --")
            cv.coords(bar, 0, 0, 0, 10)
            return
        w = max(cv.winfo_width(), 290)
        color = COLORS[2] if val >= 0.75 else COLORS[1] if val >= 0.45 else COLORS[0]
        lbl.config(text=f"{title}: {val*100:.1f}%")
        cv.coords(bar, 0, 0, int(w * min(max(val, 0.0), 1.0)), 10)
        cv.itemconfig(bar, fill=color)

    def _update_dashboard(self, p_vis=None, p_audio=None, p_sync=None, v_ms=None, a_ms=None):
        self.last_probs = (p_vis, p_audio, p_sync)
        self._update_bar("vis", p_vis)
        self._update_bar("audio", p_audio)
        self._update_bar("sync", p_sync)
        probs = {"vis": p_vis, "audio": p_audio, "sync": p_sync}
        avail = {k: (1.0 if v is not None else 0.0) for k, v in probs.items()}
        ema, lvl = self.fusion.update(probs, avail)
        if ema is not None:
            self.risk_trace.append(ema)
            self._draw_curve()
            self.level_lbl.config(text=f"{LEVELS[lvl]} ({ema*100:.1f}%)", fg=COLORS[lvl])
            self.alert_card.config(bg="#450a0a" if lvl == 2 else CARD)
            self.level_lbl.config(bg="#450a0a" if lvl == 2 else CARD)
            self.status_lbl.config(bg="#450a0a" if lvl == 2 else CARD)
            self.score_lbl.config(bg="#450a0a" if lvl == 2 else CARD)
            if lvl == 2 and self.beep_var.get() and (time.time() - self.last_beep > 2.5):
                self.last_beep = time.time()
                try:
                    import winsound
                    threading.Thread(target=lambda: winsound.Beep(1200, 180), daemon=True).start()
                except Exception:
                    pass
        vt = f"{v_ms:.1f}" if v_ms is not None else "--"
        at = f"{a_ms:.1f}" if a_ms is not None else "--"
        self.perf_lbl.config(text=f"视觉耗时: {vt} ms  |  语音耗时: {at} ms")

    def _show_frame(self, bgr, cam_bgr=None):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(760 / max(w, 1), 460 / max(h, 1))
        rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))))
        tk_img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_lbl.config(image=tk_img, text="")
        self.video_lbl.image = tk_img
        if cam_bgr is not None:
            cr = cv2.cvtColor(cv2.resize(cam_bgr, (150, 150)), cv2.COLOR_BGR2RGB)
            c_img = ImageTk.PhotoImage(Image.fromarray(cr))
            self.cam_lbl.config(image=c_img, text="", width=150, height=150)
            self.cam_lbl.image = c_img

    def select_and_guard(self):
        """弹出半透明全屏框选层，拖动鼠标精准框选 B 站 / 微信视频播放器区域，再启动守护。"""
        self.stop_all()
        self.root.withdraw()
        self.root.update()

        # 获取屏幕物理像素与逻辑像素比例（适配 Windows 125%/150% DPI 缩放）
        with mss.MSS() as sct:
            mon = sct.monitors[1]
            phys_w, phys_h = mon["width"], mon["height"]

        ov = tk.Toplevel(self.root)
        ov.attributes("-fullscreen", True)
        ov.attributes("-alpha", 0.28)
        ov.attributes("-topmost", True)
        ov.configure(bg="black", cursor="cross")
        cv = tk.Canvas(ov, bg="black", highlightthickness=0)
        cv.pack(fill=tk.BOTH, expand=True)
        log_w, log_h = ov.winfo_screenwidth(), ov.winfo_screenheight()
        sx, sy = phys_w / max(log_w, 1), phys_h / max(log_h, 1)

        cv.create_text(log_w // 2, 60, text="按住鼠标左键框选视频播放区域（如 B站播放器 / 微信视频窗），松手即开始实时反诈守护 · 按 ESC 取消",
                       fill="#38bdf8", font=("Microsoft YaHei UI", 16, "bold"))
        state = {"x0": 0, "y0": 0, "rect": None}

        def on_down(e):
            state["x0"], state["y0"] = e.x, e.y
            if state["rect"]:
                cv.delete(state["rect"])
            state["rect"] = cv.create_rectangle(e.x, e.y, e.x, e.y, outline="#38bdf8", width=3)

        def on_move(e):
            if state["rect"]:
                cv.coords(state["rect"], state["x0"], state["y0"], e.x, e.y)

        def on_up(e):
            x0, y0 = min(state["x0"], e.x), min(state["y0"], e.y)
            x1, y1 = max(state["x0"], e.x), max(state["y0"], e.y)
            ov.destroy()
            self.root.deiconify()
            if (x1 - x0) >= 80 and (y1 - y0) >= 80:
                self.screen_region = {
                    "left": int(x0 * sx),
                    "top": int(y0 * sy),
                    "width": int((x1 - x0) * sx),
                    "height": int((y1 - y0) * sy),
                }
                self.start_screen_guard()
            else:
                messagebox.showinfo("提示", "框选区域太小，请重新拖动框选视频窗口。")

        def on_esc(_e):
            ov.destroy()
            self.root.deiconify()

        cv.bind("<ButtonPress-1>", on_down)
        cv.bind("<B1-Motion>", on_move)
        cv.bind("<ButtonRelease-1>", on_up)
        ov.bind("<Escape>", on_esc)

    def start_screen_guard(self):
        """屏幕画中画实时捕获 + Windows WASAPI 系统播放声音环回。"""
        self.stop_all()
        self.fusion = RiskFusion()
        self.risk_trace.clear()
        self.mouth_buf.clear()
        self.audio_buf.clear()
        self.frame_idx = 0
        self.last_cam_img = None
        self.sct = mss.MSS()
        self.wasapi = WasapiLoopbackRecorder(self.audio_buf)
        ok, info = self.wasapi.start()
        reg = self.screen_region
        r_txt = f"{reg['width']}x{reg['height']}" if reg else "默认左半屏"
        self.status_lbl.config(text=f"状态：屏幕({r_txt})+{'WASAPI已连' if ok else '仅画面'}")
        self.top_var.set(True)
        self.toggle_topmost()
        self.mode = "screen"
        self._tick()

    def start_camera(self):
        self.stop_all()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showwarning("提示", "未检测到可用摄像头，请改用「屏幕+系统声音环回」或本地文件")
            return
        self.fusion = RiskFusion()
        self.risk_trace.clear()
        self.mouth_buf.clear()
        self.audio_buf.clear()
        try:
            import sounddevice as sd

            def cb(indata, frames, tinfo, status):
                self.audio_buf.extend(indata[:, 0].astype(np.float32))

            self.mic_stream = sd.InputStream(samplerate=16000, channels=1, callback=cb)
            self.mic_stream.start()
        except Exception:
            self.mic_stream = None
        self.status_lbl.config(text="状态：实时摄像头 + 麦克风监测中")
        self.mode = "camera"
        self._tick()

    def open_video(self):
        self.stop_all()
        p = filedialog.askopenfilename(filetypes=[("Video", "*.mp4;*.avi;*.mkv;*.mov")])
        if not p:
            return
        self.cap = cv2.VideoCapture(p)
        if not self.cap.isOpened():
            messagebox.showerror("错误", "无法打开视频文件")
            return
        self.fusion = RiskFusion()
        self.risk_trace.clear()
        self.status_lbl.config(text=f"状态：视频文件监测 ({os.path.basename(p)})")
        self.mode = "video"
        self._tick()

    def _tick(self):
        if self.mode is None:
            return
        frame = None
        if self.mode == "screen" and self.sct is not None:
            if self.screen_region is not None:
                reg = self.screen_region
            else:
                mon = self.sct.monitors[1]
                reg = {"left": mon["left"], "top": mon["top"], "width": int(mon["width"] * 0.65), "height": mon["height"]}
            raw = np.asarray(self.sct.grab(reg))
            frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        elif self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                self.stop_all()
                return

        if frame is None:
            return

        self.frame_idx += 1
        faces = self.engine.det.detect(frame)
        p_vis = v_ms = None
        cam_img = self.last_cam_img
        if faces:
            crop, box = crop_face(frame, faces[0], 1.3, 224)
            # 每帧走 1.8ms ONNX 极速推理，每 10 帧刷新一次 Grad-CAM 热力图保持界面丝滑
            do_cam = self.cam_var.get() and (self.frame_idx % 10 == 1)
            p_vis, v_ms, new_cam = self.engine.infer_face(crop, want_cam=do_cam)
            if new_cam is not None:
                cam_img = self.last_cam_img = new_cam
            mroi = mouth_roi(frame, faces[0][5])
            if mroi is not None:
                self.mouth_buf.append(mroi)
            x0, y0, x1, y1 = box
            c = (0, 0, 255) if p_vis >= 0.75 else (0, 165, 255) if p_vis >= 0.45 else (0, 200, 100)
            cv2.rectangle(frame, (max(0, x0), max(0, y0)), (x1, y1), c, 3)
            cv2.putText(frame, f"Fake: {p_vis*100:.1f}%", (max(0, x0), max(26, y0 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, c, 2)

        p_audio = a_ms = p_sync = None
        if self.mode in ("screen", "camera") and len(self.audio_buf) >= 16000:
            wav = np.array(self.audio_buf, dtype=np.float32)
            rms = float(np.sqrt(np.mean(wav[-4000:] ** 2)))
            vu_w = max(self.vu_cv.winfo_width(), 290)
            lvl_ratio = min(rms * 12.0, 1.0)
            self.vu_cv.coords(self.vu_bar, 0, 0, int(vu_w * lvl_ratio), 8)
            self.vu_lbl.config(text=f"系统声音电平 (WASAPI): {'有声活跃' if rms > 0.004 else '静音'} (RMS={rms:.3f})")
            if rms > 0.004:
                p_audio, a_ms = self.engine.infer_audio(wav)
                if len(self.mouth_buf) >= 20:
                    mot = mouth_motion(list(self.mouth_buf))
                    env = frame_rms(wav[-int(len(mot) / 15 * 16000):], 16000, 15.0, len(mot))
                    rho, tau, _ = sync_score(mot, env, max_lag=6)
                    p_sync = sync_prob(rho, tau)

        self._show_frame(frame, cam_img)
        self._update_dashboard(p_vis=p_vis, p_audio=p_audio, p_sync=p_sync, v_ms=v_ms, a_ms=a_ms)
        self.root.after(50 if self.mode == "screen" else 35, self._tick)

    def open_image(self):
        self.stop_all()
        p = filedialog.askopenfilename(filetypes=[("Images", "*.jpg;*.jpeg;*.png;*.bmp")])
        if not p:
            return
        img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        self.fusion = RiskFusion(k_up=1)
        self.risk_trace.clear()
        faces = self.engine.det.detect(img)
        crop, box = (crop_face(img, faces[0], 1.3, 224) if faces else (cv2.resize(img, (224, 224)), None))
        prob, ms, cam_img = self.engine.infer_face(crop, want_cam=self.cam_var.get())
        vis = img.copy()
        if box is not None:
            x0, y0, x1, y1 = box
            c = (0, 0, 255) if prob >= 0.75 else (0, 165, 255) if prob >= 0.45 else (0, 200, 100)
            cv2.rectangle(vis, (max(0, x0), max(0, y0)), (x1, y1), c, 3)
            cv2.putText(vis, f"Fake: {prob*100:.1f}%", (max(0, x0), max(25, y0 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
        self.status_lbl.config(text=f"状态：图片鉴伪 ({os.path.basename(p)})")
        self._show_frame(vis, cam_img)
        self._update_dashboard(p_vis=prob, v_ms=ms)

    def open_audio(self):
        self.stop_all()
        p = filedialog.askopenfilename(filetypes=[("Audio", "*.wav;*.flac;*.ogg")])
        if not p:
            return
        wav, sr = sf.read(p, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            n = int(round(len(wav) * 16000 / sr))
            wav = np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype(np.float32)
        self.fusion = RiskFusion(k_up=1)
        self.risk_trace.clear()
        prob, ms = self.engine.infer_audio(wav)
        canvas = np.full((360, 680, 3), 12, dtype=np.uint8)
        ds = wav[::max(1, len(wav) // 680)][:680]
        for i in range(1, len(ds)):
            cv2.line(canvas, (i - 1, int(180 - ds[i - 1] * 140)), (i, int(180 - ds[i] * 140)), (56, 189, 248), 1)
        cv2.putText(canvas, f"{os.path.basename(p)} | Spoof: {prob*100:.1f}%",
                    (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (248, 250, 252), 2)
        self.status_lbl.config(text=f"状态：音频鉴伪 ({os.path.basename(p)})")
        self._show_frame(canvas)
        self._update_dashboard(p_audio=prob, a_ms=ms)

    def stop_all(self):
        self.mode = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.sct is not None:
            try:
                self.sct.close()
            except Exception:
                pass
            self.sct = None
        if self.wasapi is not None:
            self.wasapi.stop()
            self.wasapi = None
        if self.mic_stream is not None:
            try:
                self.mic_stream.stop()
                self.mic_stream.close()
            except Exception:
                pass
            self.mic_stream = None

    def record_evidence(self):
        pv, pa, ps = self.last_probs
        rec = {
            "p_vis": None if pv is None else round(pv, 4),
            "p_audio": None if pa is None else round(pa, 4),
            "p_sync": None if ps is None else round(ps, 4),
            "fused": None if self.fusion.ema is None else round(self.fusion.ema, 4),
            "level": LEVELS[self.fusion.level],
        }
        h = self.elog.append(rec)
        messagebox.showinfo("取证成功", f"已写入本地哈希链取证日志：\n{self.log_path}\nSHA-256: {h[:24]}...")

    def verify_evidence(self):
        if not os.path.exists(self.log_path):
            messagebox.showinfo("提示", "尚无取证日志，请先记录一条。")
            return
        ok, idx = EvidenceLog.verify(self.log_path)
        if ok:
            messagebox.showinfo("校验通过", "取证日志 SHA-256 哈希链完整，未被篡改！")
        else:
            messagebox.showerror("告警", f"检测到日志在第 {idx + 1} 行被篡改！")


if __name__ == "__main__":
    r = tk.Tk()
    app = MingMouDunV2App(r)
    r.protocol("WM_DELETE_WINDOW", lambda: (app.stop_all(), r.destroy()))
    r.mainloop()
