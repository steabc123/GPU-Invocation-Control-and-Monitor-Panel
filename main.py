"""
RTX 3050 × YOLO Training — GPU Invocation Control & Monitor Panel
=================================================================
功能：
  1. GPU 实时指标（利用率 / 显存 / 温度 / 功耗 / 频率）
  2. YOLO 训练进度（epoch / loss / mAP / lr）
  3. 多种 GPU 调用场景模拟与切换
  4. 实时曲线图（多子图）
  5. 控制面板（启停 / 场景切换 / 参数调节）
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
import random
import math
from collections import deque
from datetime import datetime

# ── GPU 监控（优先 pynvml，失败则模拟） ──────────────────────
try:
    import pynvml
    pynvml.nvmlInit()
    GPU_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
    REAL_GPU = True
except Exception:
    REAL_GPU = False

try:
    import psutil
except ImportError:
    psutil = None

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ═══════════════════════════════════════════════════════════
#  1. GPU 数据采集层
# ═══════════════════════════════════════════════════════════
class GPUMonitor:
    """读取真实 GPU 或生成模拟数据"""

    def __init__(self):
        self.history_len = 120          # 保留最近 120 个采样点
        self.util_hist   = deque(maxlen=self.history_len)
        self.mem_hist    = deque(maxlen=self.history_len)
        self.temp_hist   = deque(maxlen=self.history_len)
        self.power_hist  = deque(maxlen=self.history_len)
        self.clock_hist  = deque(maxlen=self.history_len)
        self._sim_t = 0

    # ---------- 真实读取 ----------
    def _read_real(self):
        util   = pynvml.nvmlDeviceGetUtilizationRates(GPU_HANDLE).gpu
        mem    = pynvml.nvmlDeviceGetMemoryInfo(GPU_HANDLE)
        temp   = pynvml.nvmlDeviceGetTemperature(GPU_HANDLE, pynvml.NVML_TEMPERATURE_GPU)
        try:
            power = pynvml.nvmlDeviceGetPowerUsage(GPU_HANDLE) / 1000.0
        except Exception:
            power = 0
        try:
            clock = pynvml.nvmlDeviceGetClockInfo(GPU_HANDLE, pynvml.NVML_CLOCK_SM)
        except Exception:
            clock = 0
        return {
            "util": util,
            "mem_used": mem.used / 1024**3,
            "mem_total": mem.total / 1024**3,
            "temp": temp,
            "power": power,
            "clock": clock,
        }

    # ---------- 模拟数据 ----------
    def _read_sim(self, scenario="training"):
        self._sim_t += 1
        t = self._sim_t
        base = {
            "idle":       dict(util=3,  mem=0.4, temp=35, power=15, clock=210),
            "training":   dict(util=92, mem=5.2, temp=68, power=110,clock=1750),
            "inference":  dict(util=55, mem=2.8, temp=52, power=65, clock=1500),
            "augment":    dict(util=40, mem=3.5, temp=48, power=50, clock=1200),
            "mixed":      dict(util=70, mem=4.0, temp=58, power=85, clock=1600),
            "stress":     dict(util=99, mem=6.5, temp=78, power=130,clock=1850),
        }.get(scenario, dict(util=50, mem=3, temp=50, power=70, clock=1400))

        noise = lambda amp: random.uniform(-amp, amp)
        wave  = lambda amp, period: amp * math.sin(2 * math.pi * t / period)

        return {
            "util":   max(0, min(100, base["util"]   + noise(5)  + wave(4, 20))),
            "mem_used":  max(0, base["mem_used"]  + noise(0.15)+ wave(0.1, 30)),
            "mem_total": 8.0,   # RTX 3050 = 8 GB
            "temp":   max(20, base["temp"]   + noise(1.5)+ wave(2, 40)),
            "power":  max(5,  base["power"]  + noise(3)  + wave(5, 25)),
            "clock":  max(100,base["clock"]  + noise(20) + wave(30,35)),
        }

    def sample(self, scenario="training"):
        if REAL_GPU:
            d = self._read_real()
        else:
            d = self._read_sim(scenario)
        self.util_hist.append(d["util"])
        self.mem_hist.append(d["mem_used"])
        self.temp_hist.append(d["temp"])
        self.power_hist.append(d["power"])
        self.clock_hist.append(d["clock"])
        return d


# ═══════════════════════════════════════════════════════════
#  2. YOLO 训练模拟器
# ═══════════════════════════════════════════════════════════
class YOLOSimulator:
    """模拟 YOLOv8 训练过程中的各项指标"""

    def __init__(self, total_epochs=100):
        self.total_epochs = total_epochs
        self.epoch = 0
        self.step = 0
        self.running = False
        self.loss_hist   = deque(maxlen=300)
        self.map_hist    = deque(maxlen=300)
        self.lr_hist     = deque(maxlen=300)
        self._reset_metrics()

    def _reset_metrics(self):
        self.box_loss  = 1.2
        self.cls_loss  = 2.0
        self.dfl_loss  = 1.5
        self.mAP50     = 0.0
        self.mAP50_95  = 0.0
        self.lr        = 0.01

    def tick(self):
        """每个 tick 代表一个 mini-batch"""
        if not self.running:
            return
        self.step += 1
        progress = self.step / (self.total_epochs * 50)   # 假设每 epoch 50 步

        # loss 指数衰减 + 噪声
        decay = math.exp(-3.0 * progress)
        self.box_loss = 0.15 + 1.05 * decay + random.uniform(-0.02, 0.02)
        self.cls_loss = 0.20 + 1.80 * decay + random.uniform(-0.03, 0.03)
        self.dfl_loss = 0.18 + 1.30 * decay + random.uniform(-0.02, 0.02)

        # mAP 上升
        self.mAP50    = min(0.95, 0.02 + 0.90 * (1 - decay) + random.uniform(-0.005, 0.005))
        self.mAP50_95 = min(0.75, 0.01 + 0.70 * (1 - decay) + random.uniform(-0.005, 0.005))

        # cosine lr schedule
        self.lr = 0.001 + 0.009 * 0.5 * (1 + math.cos(math.pi * progress))

        self.epoch = min(self.total_epochs, self.step // 50)

        self.loss_hist.append(self.box_loss + self.cls_loss + self.dfl_loss)
        self.map_hist.append(self.mAP50)
        self.lr_hist.append(self.lr)

    def stop(self):
        self.running = False

    def start(self):
        self.running = True

    def reset(self):
        self.step = 0
        self.epoch = 0
        self.loss_hist.clear()
        self.map_hist.clear()
        self.lr_hist.clear()
        self._reset_metrics()


# ═══════════════════════════════════════════════════════════
#  3. 主面板 GUI
# ═══════════════════════════════════════════════════════════
class DashboardApp:

    # ── 场景定义 ──
    SCENARIOS = {
        "idle":      {"label": "🟢 空闲待机",     "desc": "GPU 几乎无负载"},
        "training":  {"label": "🔴 YOLO 训练",    "desc": "全速训练，高显存占用"},
        "inference": {"label": "🔵 推理检测",     "desc": "批量推理 / 视频流检测"},
        "augment":   {"label": "🟡 数据增强",     "desc": "Mosaic / MixUp 等 CPU+GPU 混合"},
        "mixed":     {"label": "🟣 训练+推理混合", "desc": "边训练边验证"},
        "stress":    {"label": "🟠 满载压力测试",  "desc": "模拟极限负载"},
    }

    BG       = "#0e1117"
    CARD_BG  = "#161b22"
    ACCENT   = "#58a6ff"
    GREEN    = "#3fb950"
    RED      = "#f85149"
    YELLOW   = "#d29922"
    ORANGE   = "#f0883e"
    PURPLE   = "#bc8cff"
    FG       = "#c9d1d9"
    FG_DIM   = "#8b949e"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("⚡ RTX 3050 × YOLO — GPU 调用控制面板")
        self.root.geometry("1400x920")
        self.root.configure(bg=self.BG)
        self.root.minsize(1200, 800)

        self.gpu = GPUMonitor()
        self.yolo = YOLOSimulator(total_epochs=100)
        self.current_scenario = "training"
        self.running = True
        self.update_interval = 1000   # ms

        self._build_ui()
        self._tick()

    # ────────────────── UI 构建 ──────────────────
    def _build_ui(self):
        # 顶部标题栏
        header = tk.Frame(self.root, bg=self.BG)
        header.pack(fill="x", padx=16, pady=(12, 4))
        tk.Label(header, text="⚡ RTX 3050 × YOLO Training Control Panel",
                 font=("Segoe UI", 20, "bold"), bg=self.BG, fg=self.ACCENT
                 ).pack(side="left")
        self.clock_label = tk.Label(header, text="", font=("Consolas", 12),
                                    bg=self.BG, fg=self.FG_DIM)
        self.clock_label.pack(side="right")

        # GPU 型号标签
        gpu_name = "NVIDIA RTX 3050 (8 GB)" if not REAL_GPU else \
                   pynvml.nvmlDeviceGetName(GPU_HANDLE)
        tk.Label(header, text=f"GPU: {gpu_name}  |  "
                              f"模式: {'真实' if REAL_GPU else '模拟'}",
                 font=("Segoe UI", 10), bg=self.BG, fg=self.FG_DIM
                 ).pack(side="right", padx=12)

        # ── 主体：左右分栏 ──
        body = tk.Frame(self.root, bg=self.BG)
        body.pack(fill="both", expand=True, padx=12, pady=6)

        # 左侧：GPU 指标卡片 + 图表
        left = tk.Frame(body, bg=self.BG)
        left.pack(side="left", fill="both", expand=True)

        self._build_gpu_cards(left)
        self._build_gpu_charts(left)

        # 右侧：YOLO 训练 + 控制面板
        right = tk.Frame(body, bg=self.BG, width=420)
        right.pack(side="right", fill="y", padx=(8, 0))
        right.pack_propagate(False)

        self._build_yolo_panel(right)
        self._build_control_panel(right)

    # ── GPU 指标卡片 ──
    def _build_gpu_cards(self, parent):
        frame = tk.Frame(parent, bg=self.BG)
        frame.pack(fill="x", pady=(4, 8))

        self.cards = {}
        card_defs = [
            ("util",   "GPU 利用率",  "%",    self.GREEN),
            ("mem",    "显存占用",    "GB",   self.ACCENT),
            ("temp",   "温度",        "°C",   self.ORANGE),
            ("power",  "功耗",        "W",    self.YELLOW),
            ("clock",  "SM 频率",     "MHz",  self.PURPLE),
        ]
        for i, (key, title, unit, color) in enumerate(card_defs):
            card = tk.Frame(frame, bg=self.CARD_BG, relief="flat",
                            highlightbackground="#30363d", highlightthickness=1)
            card.pack(side="left", fill="both", expand=True, padx=4, pady=2)

            tk.Label(card, text=title, font=("Segoe UI", 9),
                     bg=self.CARD_BG, fg=self.FG_DIM).pack(pady=(8, 0))
            val_label = tk.Label(card, text="--", font=("Consolas", 22, "bold"),
                                 bg=self.CARD_BG, fg=color)
            val_label.pack()
            tk.Label(card, text=unit, font=("Segoe UI", 9),
                     bg=self.CARD_BG, fg=self.FG_DIM).pack(pady=(0, 8))
            self.cards[key] = val_label

    # ── GPU 实时曲线 ──
    def _build_gpu_charts(self, parent):
        self.gpu_fig = Figure(figsize=(7.2, 4.6), dpi=90, facecolor=self.BG)
        axes = self.gpu_fig.subplots(2, 2)
        self.gpu_axes = axes

        titles = ["GPU Utilization (%)", "Memory (GB)", "Temperature (°C)", "Power (W)"]
        colors = [self.GREEN, self.ACCENT, self.ORANGE, self.YELLOW]
        for ax, t, c in zip(axes.flat, titles, colors):
            ax.set_facecolor(self.CARD_BG)
            ax.set_title(t, fontsize=9, color=self.FG, pad=4)
            ax.tick_params(colors=self.FG_DIM, labelsize=7)
            for sp in ax.spines.values():
                sp.set_color("#30363d")
            ax.set_xlim(0, 120)
            ax.grid(True, alpha=0.15, color=self.FG_DIM)
            ax.plot([], [], color=c, linewidth=1.4)

        self.gpu_fig.tight_layout(pad=1.5)
        canvas_frame = tk.Frame(parent, bg=self.BG)
        canvas_frame.pack(fill="both", expand=True)
        self.gpu_canvas = FigureCanvasTkAgg(self.gpu_fig, master=canvas_frame)
        self.gpu_canvas.get_tk_widget().pack(fill="both", expand=True)

    # ── YOLO 训练面板 ──
    def _build_yolo_panel(self, parent):
        lf = tk.LabelFrame(parent, text=" 📊 YOLO 训练指标 ",
                           bg=self.CARD_BG, fg=self.ACCENT,
                           font=("Segoe UI", 11, "bold"),
                           relief="flat", highlightbackground="#30363d",
                           highlightthickness=1)
        lf.pack(fill="x", pady=(4, 6), padx=2)

        # 进度条
        prog_frame = tk.Frame(lf, bg=self.CARD_BG)
        prog_frame.pack(fill="x", padx=12, pady=(8, 2))
        tk.Label(prog_frame, text="Epoch 进度", font=("Segoe UI", 9),
                 bg=self.CARD_BG, fg=self.FG_DIM).pack(anchor="w")
        self.epoch_progress = ttk.Progressbar(prog_frame, length=340, mode="determinate")
        self.epoch_progress.pack(fill="x", pady=2)
        self.epoch_label = tk.Label(prog_frame, text="Epoch 0 / 100",
                                    font=("Consolas", 10), bg=self.CARD_BG, fg=self.FG)
        self.epoch_label.pack(anchor="e")

        # 指标网格
        grid = tk.Frame(lf, bg=self.CARD_BG)
        grid.pack(fill="x", padx=12, pady=6)

        self.yolo_labels = {}
        metrics = [
            ("box_loss",  "Box Loss",   self.RED),
            ("cls_loss",  "Cls Loss",   self.ORANGE),
            ("dfl_loss",  "DFL Loss",   self.YELLOW),
            ("mAP50",     "mAP@50",     self.GREEN),
            ("mAP50_95",  "mAP@50:95",  self.ACCENT),
            ("lr",        "Learning Rate", self.PURPLE),
        ]
        for r, (key, name, color) in enumerate(metrics):
            tk.Label(grid, text=name, font=("Segoe UI", 9),
                     bg=self.CARD_BG, fg=self.FG_DIM).grid(row=r, column=0,
                                                            sticky="w", pady=2)
            lbl = tk.Label(grid, text="--", font=("Consolas", 11, "bold"),
                           bg=self.CARD_BG, fg=color, width=12, anchor="e")
            lbl.grid(row=r, column=1, sticky="e", pady=2, padx=(16, 0))
            self.yolo_labels[key] = lbl
        grid.columnconfigure(1, weight=1)

        # YOLO loss 曲线
        self.yolo_fig = Figure(figsize=(4.4, 2.2), dpi=90, facecolor=self.BG)
        ax1 = self.yolo_fig.add_subplot(111)
        ax1.set_facecolor(self.CARD_BG)
        ax1.set_title("Total Loss / mAP@50", fontsize=9, color=self.FG, pad=4)
        ax1.tick_params(colors=self.FG_DIM, labelsize=7)
        for sp in ax1.spines.values():
            sp.set_color("#30363d")
        ax1.grid(True, alpha=0.15, color=self.FG_DIM)
        self.yolo_ax = ax1
        self.yolo_fig.tight_layout(pad=1.0)

        yolo_canvas_frame = tk.Frame(lf, bg=self.CARD_BG)
        yolo_canvas_frame.pack(fill="x", padx=8, pady=(0, 8))
        self.yolo_canvas = FigureCanvasTkAgg(self.yolo_fig, master=yolo_canvas_frame)
        self.yolo_canvas.get_tk_widget().pack(fill="x")

    # ── 控制面板 ──
    def _build_control_panel(self, parent):
        lf = tk.LabelFrame(parent, text=" 🎛️ GPU 调用场景控制 ",
                           bg=self.CARD_BG, fg=self.ACCENT,
                           font=("Segoe UI", 11, "bold"),
                           relief="flat", highlightbackground="#30363d",
                           highlightthickness=1)
        lf.pack(fill="both", expand=True, pady=(6, 4), padx=2)

        # 场景按钮
        btn_frame = tk.Frame(lf, bg=self.CARD_BG)
        btn_frame.pack(fill="x", padx=10, pady=6)

        self.scenario_btns = {}
        for i, (key, info) in enumerate(self.SCENARIOS.items()):
            r, c = divmod(i, 2)
            btn = tk.Button(btn_frame, text=info["label"],
                            font=("Segoe UI", 10, "bold"),
                            bg="#21262d", fg=self.FG,
                            activebackground="#30363d", activeforeground="#fff",
                            relief="flat", cursor="hand2",
                            command=lambda k=key: self._switch_scenario(k))
            btn.grid(row=r, column=c, sticky="ew", padx=3, pady=3)
            self.scenario_btns[key] = btn
        btn_frame.columnconfigure((0, 1), weight=1)

        # 场景描述
        self.scenario_desc = tk.Label(lf, text="", font=("Segoe UI", 9),
                                      bg=self.CARD_BG, fg=self.FG_DIM,
                                      wraplength=360, justify="left")
        self.scenario_desc.pack(padx=12, pady=2, anchor="w")

        # 训练控制按钮
        ctrl = tk.Frame(lf, bg=self.CARD_BG)
        ctrl.pack(fill="x", padx=10, pady=8)

        self.btn_start = tk.Button(ctrl, text="▶ 开始训练", font=("Segoe UI", 11, "bold"),
                                   bg="#238636", fg="#fff", relief="flat",
                                   cursor="hand2", command=self._start_training)
        self.btn_start.pack(side="left", fill="x", expand=True, padx=3)

        self.btn_stop = tk.Button(ctrl, text="⏸ 暂停", font=("Segoe UI", 11, "bold"),
                                  bg="#da3633", fg="#fff", relief="flat",
                                  cursor="hand2", command=self._stop_training)
        self.btn_stop.pack(side="left", fill="x", expand=True, padx=3)

        self.btn_reset = tk.Button(ctrl, text="🔄 重置", font=("Segoe UI", 11, "bold"),
                                   bg="#30363d", fg=self.FG, relief="flat",
                                   cursor="hand2", command=self._reset_training)
        self.btn_reset.pack(side="left", fill="x", expand=True, padx=3)

        # 刷新率调节
        rate_frame = tk.Frame(lf, bg=self.CARD_BG)
        rate_frame.pack(fill="x", padx=12, pady=(0, 4))
        tk.Label(rate_frame, text="刷新间隔(ms):", font=("Segoe UI", 9),
                 bg=self.CARD_BG, fg=self.FG_DIM).pack(side="left")
        self.rate_var = tk.IntVar(value=1000)
        rate_spin = ttk.Spinbox(rate_frame, from_=200, to=5000, increment=100,
                                textvariable=self.rate_var, width=6)
        rate_spin.pack(side="left", padx=6)
        ttk.Button(rate_frame, text="应用", command=self._apply_rate).pack(side="left")

        # 状态栏
        self.status_var = tk.StringVar(value="就绪")
        status = tk.Label(parent, textvariable=self.status_var,
                          font=("Consolas", 9), bg=self.BG, fg=self.FG_DIM,
                          anchor="w")
        status.pack(fill="x", padx=4, pady=(2, 6))

    # ────────────────── 逻辑 ──────────────────
    def _switch_scenario(self, key):
        self.current_scenario = key
        info = self.SCENARIOS[key]
        self.scenario_desc.config(text=f"{info['label']}：{info['desc']}")
        # 高亮当前按钮
        for k, btn in self.scenario_btns.items():
            if k == key:
                btn.config(bg="#1f6feb", fg="#fff")
            else:
                btn.config(bg="#21262d", fg=self.FG)
        self.status_var.set(f"场景已切换 → {info['label']}")

    def _start_training(self):
        self.yolo.start()
        self._switch_scenario("training")
        self.status_var.set("▶ YOLO 训练已启动")

    def _stop_training(self):
        self.yolo.stop()
        self.status_var.set("⏸ 训练已暂停")

    def _reset_training(self):
        self.yolo.stop()
        self.yolo.reset()
        self.status_var.set("🔄 训练已重置")

    def _apply_rate(self):
        self.update_interval = self.rate_var.get()
        self.status_var.set(f"刷新间隔已设为 {self.update_interval} ms")

    # ────────────────── 定时刷新 ──────────────────
    def _tick(self):
        if not self.running:
            return

        # 采样
        d = self.gpu.sample(self.current_scenario)
        self.yolo.tick()

        # 更新时钟
        self.clock_label.config(text=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        # 更新卡片
        self.cards["util"].config(text=f"{d['util']:.0f}")
        self.cards["mem"].config(text=f"{d['mem_used']:.1f}/{d['mem_total']:.0f}")
        self.cards["temp"].config(text=f"{d['temp']:.0f}")
        self.cards["power"].config(text=f"{d['power']:.0f}")
        self.cards["clock"].config(text=f"{d['clock']:.0f}")

        # 温度颜色
        t = d["temp"]
        tc = self.GREEN if t < 60 else (self.YELLOW if t < 75 else self.RED)
        self.cards["temp"].config(fg=tc)

        # 更新 GPU 曲线
        datasets = [self.gpu.util_hist, self.gpu.mem_hist,
                    self.gpu.temp_hist, self.gpu.power_hist]
        for ax, data in zip(self.gpu_axes.flat, datasets):
            ax.cla()
            ax.set_facecolor(self.CARD_BG)
            ax.plot(list(data), linewidth=1.3)
            ax.grid(True, alpha=0.15, color=self.FG_DIM)
            ax.tick_params(colors=self.FG_DIM, labelsize=7)
            for sp in ax.spines.values():
                sp.set_color("#30363d")
        titles = ["GPU Utilization (%)", "Memory (GB)", "Temperature (°C)", "Power (W)"]
        colors = [self.GREEN, self.ACCENT, self.ORANGE, self.YELLOW]
        for ax, t_, c_ in zip(self.gpu_axes.flat, titles, colors):
            ax.set_title(t_, fontsize=9, color=self.FG, pad=3)
            for line in ax.get_lines():
                line.set_color(c_)
        self.gpu_fig.tight_layout(pad=1.5)
        self.gpu_canvas.draw_idle()

        # 更新 YOLO 指标
        self.yolo_labels["box_loss"].config(text=f"{self.yolo.box_loss:.4f}")
        self.yolo_labels["cls_loss"].config(text=f"{self.yolo.cls_loss:.4f}")
        self.yolo_labels["dfl_loss"].config(text=f"{self.yolo.dfl_loss:.4f}")
        self.yolo_labels["mAP50"].config(text=f"{self.yolo.mAP50:.4f}")
        self.yolo_labels["mAP50_95"].config(text=f"{self.yolo.mAP50_95:.4f}")
        self.yolo_labels["lr"].config(text=f"{self.yolo.lr:.6f}")

        # 进度条
        pct = (self.yolo.epoch / self.yolo.total_epochs) * 100
        self.epoch_progress["value"] = pct
        self.epoch_label.config(
            text=f"Epoch {self.yolo.epoch} / {self.yolo.total_epochs}  "
                 f"Step {self.yolo.step}")

        # YOLO 曲线
        self.yolo_ax.cla()
        self.yolo_ax.set_facecolor(self.CARD_BG)
        if self.yolo.loss_hist:
            self.yolo_ax.plot(list(self.yolo.loss_hist), color=self.RED,
                              linewidth=1.2, label="Loss")
        if self.yolo.map_hist:
            self.yolo_ax.plot(list(self.yolo.map_hist), color=self.GREEN,
                              linewidth=1.2, label="mAP@50")
        self.yolo_ax.set_title("Total Loss / mAP@50", fontsize=9,
                               color=self.FG, pad=3)
        self.yolo_ax.legend(fontsize=7, loc="upper right",
                            facecolor=self.CARD_BG, edgecolor="#30363d",
                            labelcolor=self.FG)
        self.yolo_ax.tick_params(colors=self.FG_DIM, labelsize=7)
        self.yolo_ax.grid(True, alpha=0.15, color=self.FG_DIM)
        for sp in self.yolo_ax.spines.values():
            sp.set_color("#30363d")
        self.yolo_fig.tight_layout(pad=1.0)
        self.yolo_canvas.draw_idle()

        # 状态栏
        mode = "训练中" if self.yolo.running else "已暂停"
        self.status_var.set(
            f"场景: {self.SCENARIOS[self.current_scenario]['label']}  |  "
            f"YOLO: {mode}  |  GPU: {'真实' if REAL_GPU else '模拟'}")

        self.root.after(self.update_interval, self._tick)

    def on_close(self):
        self.running = False
        if REAL_GPU:
            pynvml.nvmlShutdown()
        self.root.destroy()


# ═══════════════════════════════════════════════════════════
#  4. 启动
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    root = tk.Tk()
    app = DashboardApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    # 默认选中 training 场景
    app._switch_scenario("training")
    root.mainloop()