"""Pi Studio — modern dark RTL dashboard for computing π with PySide6.

Entry point:  python pi_app.py   (or the packaged dist\\PiCalculator.exe)

The window is only a view/controller layer. Number parsing, ETA/state logic and
preflight checks live in app_controller.py (no Qt), the computation runs in
pi_engine.worker in a child process, and hardware detection / GPU polling happen
on a background thread so the UI never blocks.
"""
import ctypes
import html
import multiprocessing as mp
import os
import queue
import shutil
import sys
import time

import psutil
from PySide6.QtCore import QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QApplication, QButtonGroup, QComboBox, QFileDialog,
                               QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
                               QVBoxLayout, QWidget)

import app_controller as ac
import pi_checkpoint
import pi_engine
import pi_io
import ui_theme as T
import ui_widgets as W
from ui_services import (FROZEN_GPU_ERROR, GpuProbeService, HardwareService, empty_hw,
                         frozen_gpu_error, process_tree_rss)

APP_NAME = "Pi Studio"
APP_DIR = os.path.join(os.path.expanduser("~"), "PiDigits")
LEGACY_CKPT = os.path.join(APP_DIR, "progress.ckpt")   # old pickle format (read-only import)
PRESETS = [("۱ میلیون", 10**6), ("۱۰ میلیون", 10**7),
           ("۱۰۰ میلیون", 10**8), ("۱ میلیارد", 10**9)]
DEFAULT_TARGET = 100_000_000
SETTINGS_ORG, SETTINGS_APP = "PiStudio", "PiCalculator"

ACTIVE_STATES = ("running", "pausing", "paused", "finalizing", "stopping", "saving")
STAGE_LABELS = {
    "split": "محاسبه‌ی سری و جمع‌بندی درخت (GPU)",
    "fold": "جمع‌بندی نتایج میانی",
    "sqrt": "محاسبه‌ی جذر ۱۰۰۰۵",
    "div": "تقسیم و استخراج مقدار π",
    "decimal": "تبدیل به ارقام اعشار",
    "write": "نوشتن ایمن فایل خروجی",
}
STAGE_SHORT = {
    "split": "محاسبه‌ی سری", "fold": "جمع‌بندی", "sqrt": "محاسبه‌ی جذر",
    "div": "استخراج π", "decimal": "تبدیل به ارقام", "write": "ذخیره‌ی فایل",
}
FINAL_STAGE_TEXT = {
    "split": "محاسبه‌ی سری چودنوفسکی و جمع‌بندی درخت دودویی روی GPU…",
    "fold": "جمع‌بندی نتایج میانی (fold) در حال انجام است…",
    "sqrt": "محاسبه‌ی جذر دقیق ۱۰۰۰۵ با حساب ممیز ثابت…",
    "div": "تقسیم و استخراج مقدار ممیز ثابت π…",
    "decimal": "تبدیل مقدار تأییدشده به ارقام اعشاری…",
    "write": "نوشتن اتمی فایل خروجی و متادیتای SHA-256…",
}
LOG_COLORS = {
    "info": "#c7d4ee", "muted": "#7c8fb5", "accent": "#7dd3fc", "success": "#6ee7b7",
    "warn": "#fcd34d", "error": "#fda4af", "violet": "#c4b5fd",
}
LTR_EMBED = "\u202a{}\u202c"


def _ltr(text):
    """Embed a path / ASCII identifier as LTR inside the RTL log text."""
    return LTR_EMBED.format(str(text))


class PiStudioWindow(QMainWindow):
    def __init__(self, persist=True, auto_services=True, hardware_info=None,
                 controller=None, parent=None):
        super().__init__(parent)
        self._persist = bool(persist)
        self._auto_services = bool(auto_services)
        self._settings = QSettings(SETTINGS_ORG, SETTINGS_APP) if persist else None
        self.controller = controller or ac.AppController()

        self._hw = empty_hw()
        self._hw_detected = False
        self._gpu_live = None
        if hardware_info:
            self._apply_hardware(hardware_info, announce=False)

        self._proc = None
        self._cmd_q = None
        self._evt_q = None
        self._run_finished = True
        self._save_only_run = False
        self._workers_requested = 0
        self._backend_info = None
        self._gpu_probe = None
        self._active_backend = "cpu"
        self._last_output = None
        self._log_stage = None
        self._closing = False
        self._closing_t = 0.0
        self._closing_done = False
        self._allow_close = False

        self._loading = True
        self._out_auto = True
        self._suggested_out = ""
        self._planned_target = DEFAULT_TARGET
        self._planned_unlimited = False
        self._planned_ok = True
        self._planned_error = ""
        self._last_speed_active = -1.0
        self._inputs_locked = None
        self._snap = self.controller.snapshot()
        self._cpu = 0.0
        self._rss_bytes = 0
        self._tick_count = 0
        self._hw_service = None
        self._dark_title_done = False
        self._btn_keys = {}
        self._resume_visible = False
        self._active_out_path = None

        self.setWindowTitle("Pi Studio | استودیوی محاسبه‌ی π")
        self.resize(1280, 860)
        self.setMinimumSize(1120, 790)
        self.setWindowIcon(W.make_brand_icon())

        self._build_ui()
        if hardware_info:
            self._apply_hardware(hardware_info, announce=False)
        self._connect_signals()
        self._restore_settings()
        self._loading = False
        self._on_settings_changed(reset=True)
        self._refresh_view()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(80)
        self._poll_timer.timeout.connect(self._poll_events)
        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(200)
        self._ui_timer.timeout.connect(self._tick)
        if self._auto_services:
            self.start_services()

    # ------------------------------------------------------------------ services
    def start_services(self):
        """Start UI timers and asynchronous hardware/GPU detection."""
        psutil.cpu_percent(None)
        self._poll_timer.start()
        self._ui_timer.start()
        if not self._hw_detected:
            self._hw_service = HardwareService(refresh_seconds=2.5, parent=self)
            self._hw_service.detected.connect(self._on_hardware_detected)
            self._hw_service.gpu_updated.connect(self._on_gpu_updated)
            self._hw_service.start()
        if self._gpu_probe is None:
            self._gpu_probe = GpuProbeService(parent=self)
            self._gpu_probe.probed.connect(self._on_backend_probed)
            self._gpu_probe.start()

    def _stop_services(self):
        self._poll_timer.stop()
        self._ui_timer.stop()
        if self._hw_service is not None:
            self._hw_service.stop()
            self._hw_service = None
        if self._gpu_probe is not None:
            self._gpu_probe.stop()
            self._gpu_probe = None

    def _on_backend_probed(self, info):
        self._backend_info = info if isinstance(info, dict) else None
        self._refresh_backend_info()
        self._refresh_view()

    def _on_hardware_detected(self, info):
        self._apply_hardware(info, announce=True)

    def _on_gpu_updated(self, gpu):
        self._gpu_live = gpu
        if gpu:
            self._hw["gpu"] = gpu
        self._refresh_gpu_row()

    def _apply_hardware(self, info, announce=False):
        merged = empty_hw()
        if isinstance(info, dict):
            merged.update(info)
        self._hw = merged
        self._hw_detected = True
        self._gpu_live = self._hw.get("gpu")
        if not hasattr(self, "chip_hw"):
            return
        gpu = self._gpu_live
        phys = self._hw.get("cores_physical") or 0
        logical = self._hw.get("cores_logical") or 0
        if gpu:
            chip = f"{gpu.get('name', 'GPU')} • {ac.fa_num(phys)} هسته"
        else:
            chip = f"{ac.fa_num(phys)} هسته • بدون GPU NVIDIA"
        self.chip_hw.setText(chip)
        flags = " • ".join(self._hw.get("cpu_flags") or []) or "نامشخص"
        self.chip_hw.setToolTip(
            f"CPU: {self._hw.get('cpu') or '—'}\n"
            f"هسته‌ها: {ac.fa_num(phys)} فیزیکی / {ac.fa_num(logical)} منطقی\n"
            f"RAM کل: {ac.fa_decimal(self._hw.get('ram_total_gb') or 0, 1)} گیگابایت\n"
            f"دستورالعمل‌ها: {flags}")
        self.lbl_hw_cpu.setText(self._hw.get("cpu") or "پردازنده نامشخص")
        mhz = int(self._hw.get("mhz") or 0)
        freq = (f"{ac.fa_decimal(mhz / 1000, 2)} گیگاهرتز" if mhz >= 1000
                else f"{ac.fa_num(mhz)} مگاهرتز")
        self.lbl_hw_meta.setText(
            f"{ac.fa_num(phys)} هسته‌ی فیزیکی / {ac.fa_num(logical)} منطقی • {freq}")
        self.lbl_hw_os.setText(f"{self._hw.get('os') or '—'} • {self._hw.get('arch') or '—'}")
        self.lbl_hw_os.setToolTip(f"دستورالعمل‌ها: {flags}")
        self._refresh_gpu_row()
        if announce:
            self._log(f"سخت‌افزار شناسایی شد: {self._hw.get('cpu') or 'CPU'} • "
                      f"{ac.fa_num(phys)} هسته‌ی فیزیکی"
                      + (f" • {gpu.get('name')}" if gpu else " • GPU NVIDIA یافت نشد"),
                      "muted")

    def _refresh_gpu_row(self):
        if not hasattr(self, "lbl_gpu_value"):
            return
        g = self._gpu_live
        if g:
            util = max(0, min(100, int(g.get("util", 0) or 0)))
            total_gb = (g.get("vram_total_mb") or 0) / 1024.0
            used_gb = (g.get("vram_used_mb") or 0) / 1024.0
            self.lbl_gpu_value.setText(
                f"{ac.fa_num(util)}٪ • VRAM {ac.fa_decimal(used_gb, 1)}/{ac.fa_decimal(total_gb, 1)} گیگ")
            self.bar_gpu.set_value(util / 100.0)
            self.lbl_gpu_value.setToolTip(
                f"{g.get('name', 'GPU')} — در حالت CPU فقط پایش می‌شود؛ "
                "در حالت GPU محاسبه روی همین کارت انجام می‌شود.")
        else:
            self.lbl_gpu_value.setText("در دسترس نیست")
            self.bar_gpu.set_value(0.0)
            self.lbl_gpu_value.setToolTip(
                "GPU NVIDIA شناسایی نشد؛ حالت GPU به کارت NVIDIA با CUDA نیاز دارد.")
        self._refresh_backend_info()

    def _selected_backend(self):
        combo = getattr(self, "combo_backend", None)
        if combo is None:
            return "cpu"
        return "gpu" if str(combo.currentData() or "cpu") == "gpu" else "cpu"

    def _refresh_backend_info(self):
        lbl = getattr(self, "lbl_backend_info", None)
        if lbl is None:
            return
        info = self._backend_info
        frozen = bool(getattr(sys, "frozen", False))
        tip = "CPU: موتور gmpy2 با checkpoint، توقف موقت و ادامه‌ی محاسبه.\n" \
              "GPU: محاسبه‌ی ضرب‌های بزرگ با FFT روی CUDA/CuPy؛ بدون checkpoint، " \
              "توقف موقت و ذخیره‌ی خروجی میانی."
        if info is not None:
            if info.get("ok"):
                d = info.get("info") or {}
                txt = (f"GPU آماده: {d.get('name', 'CUDA')} • "
                       f"VRAM آزاد {ac.fa_decimal(d.get('free_gb', 0), 1)} از "
                       f"{ac.fa_decimal(d.get('total_gb', 0), 1)} گیگ • "
                       f"CuPy {d.get('cupy', '?')}")
            elif info.get("frozen"):
                txt = "GPU در نسخه‌ی exe موجود نیست؛ برای حالت GPU از سورس اجرا کنید."
            else:
                err = str(info.get("error") or "CUDA/CuPy یافت نشد")[:110]
                txt = f"GPU در دسترس نیست: {err}"
            tip = f"{tip}\n\n{info.get('error') or txt}"
        elif frozen:
            txt = "GPU در نسخه‌ی exe موجود نیست؛ برای حالت GPU از سورس اجرا کنید."
            tip = f"{tip}\n\n{FROZEN_GPU_ERROR}"
        elif self._auto_services:
            txt = "GPU: در حال بررسی پشتیبانی CUDA/CuPy…"
        else:
            txt = "GPU نیازمند بسته‌های requirements-gpu.txt (CuPy + CUDA 12) است."
        self._set_text(lbl, txt)
        if lbl.toolTip() != tip:
            lbl.setToolTip(tip)

    # ------------------------------------------------------------------ UI: shell
    def _build_ui(self):
        central = W.AuroraBackground()
        central.setObjectName("Root")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(26, 18, 26, 18)
        root.setSpacing(14)
        root.addLayout(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(14)
        body.addWidget(self._build_control_panel(), 0)
        main_col = QVBoxLayout()
        main_col.setSpacing(14)
        main_col.addWidget(self._build_hero_card())
        bottom = QHBoxLayout()
        bottom.setSpacing(14)
        bottom.addWidget(self._build_system_card(), 0)
        bottom.addWidget(self._build_log_card(), 1)
        main_col.addLayout(bottom, 1)
        body.addLayout(main_col, 1)
        root.addLayout(body, 1)
        self._log("داشبورد آماده است؛ هدف و تنظیمات را بررسی کنید و «شروع محاسبه» را بزنید.", "muted")

    def _build_header(self):
        h = QHBoxLayout()
        h.setSpacing(12)
        h.addWidget(W.BrandMark(size=50), 0, Qt.AlignmentFlag.AlignVCenter)
        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title = QLabel("استودیوی محاسبه‌ی π")
        title.setObjectName("BrandTitle")
        sub = QLabel("Chudnovsky  •  CPU (gmpy2) / GPU (CUDA)  •  دقت تأییدشده‌ی ریاضی")
        sub.setObjectName("BrandSub")
        title_col.addWidget(title)
        title_col.addWidget(sub)
        h.addLayout(title_col)
        h.addStretch(1)
        self.chip_hw = W.make_chip("سخت‌افزار: در حال شناسایی…")
        h.addWidget(self.chip_hw, 0, Qt.AlignmentFlag.AlignVCenter)
        self.pill_status = W.StatusPill()
        h.addWidget(self.pill_status, 0, Qt.AlignmentFlag.AlignVCenter)
        return h

    def _field_title(self, text, hint=""):
        row = QHBoxLayout()
        row.setSpacing(6)
        lbl = QLabel(text)
        lbl.setObjectName("FieldLabel")
        row.addWidget(lbl)
        row.addStretch(1)
        if hint:
            hint_lbl = QLabel(hint)
            hint_lbl.setObjectName("FieldHint")
            row.addWidget(hint_lbl)
        return row

    def _build_control_panel(self):
        card = W.GlassCard(radius=22, padding=14, spacing=5, accent=T.VIOLET)
        self.control_card = card
        card.setFixedWidth(372)
        card.setSizePolicy(card.sizePolicy().horizontalPolicy(),
                           card.sizePolicy().verticalPolicy())
        lay = card.layout()

        head = QHBoxLayout()
        t = QLabel("تنظیمات محاسبه")
        t.setObjectName("SectionTitle")
        hint = QLabel("هدف و منابع")
        hint.setObjectName("SectionHint")
        head.addWidget(t)
        head.addStretch(1)
        head.addWidget(hint)
        lay.addLayout(head)
        W.add_hline(lay, 26)

        # target
        lay.addLayout(self._field_title("تعداد ارقام π", "فارسی یا انگلیسی"))
        self.edit_target = QLineEdit(ac.fa_num(DEFAULT_TARGET))
        self.edit_target.setPlaceholderText("مثلاً ۱۰۰٬۰۰۰٬۰۰۰")
        self.edit_target.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.edit_target.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.edit_target.setFixedHeight(36)
        self.edit_target.setToolTip("ارقام فارسی، عربی یا انگلیسی و جداکننده‌هایی مثل ٬ یا , پذیرفته می‌شوند.")
        lay.addWidget(self.edit_target)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        self.preset_group = QButtonGroup(self)
        self.preset_group.setExclusive(True)
        self._preset_buttons = {}
        for label, value in PRESETS:
            btn = QPushButton(label)
            btn.setObjectName("PresetButton")
            btn.setCheckable(True)
            btn.setFixedHeight(26)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda checked=False, v=value: self._apply_preset(v))
            self.preset_group.addButton(btn)
            self._preset_buttons[value] = btn
            preset_row.addWidget(btn, 1)
        self._check_preset(DEFAULT_TARGET)
        lay.addLayout(preset_row)

        unlim_row = QHBoxLayout()
        unlim_row.setSpacing(8)
        lbl_unlim = QLabel("محاسبه‌ی نامحدود (تا STOP)")
        lbl_unlim.setObjectName("FieldLabel")
        tip_unlim = ("در حالت نامحدود محاسبه تا زدن دکمه‌ی توقف ادامه می‌یابد و هر ۶۰ ثانیه "
                     "checkpoint ذخیره می‌شود.")
        lbl_unlim.setToolTip(tip_unlim)
        self.sw_unlimited = W.ToggleSwitch(False)
        self.sw_unlimited.setToolTip(tip_unlim)
        unlim_row.addWidget(lbl_unlim)
        unlim_row.addStretch(1)
        unlim_row.addWidget(self.sw_unlimited)
        lay.addLayout(unlim_row)

        # compute backend (CPU gmpy2 with checkpoint vs GPU CUDA/CuPy)
        backend_row = QHBoxLayout()
        backend_row.setSpacing(8)
        lbl_backend = QLabel("موتور محاسبه")
        lbl_backend.setObjectName("FieldLabel")
        self.combo_backend = QComboBox()
        self.combo_backend.addItem("CPU — gmpy2 (checkpoint)", "cpu")
        self.combo_backend.addItem("GPU — CUDA/CuPy (بدون checkpoint)", "gpu")
        self.combo_backend.setFixedHeight(36)
        self.combo_backend.setToolTip(
            "CPU: موتور gmpy2 با checkpoint، توقف موقت و ادامه‌ی محاسبه.\n"
            "GPU: ضرب‌های بزرگ با FFT روی کارت گرافیک NVIDIA (CUDA/CuPy)؛ "
            "بدون checkpoint، توقف موقت و ذخیره‌ی خروجی میانی.")
        backend_row.addWidget(lbl_backend)
        backend_row.addWidget(self.combo_backend, 1)
        lay.addLayout(backend_row)
        self.lbl_backend_info = QLabel("")
        self.lbl_backend_info.setObjectName("FieldHint")
        self.lbl_backend_info.setWordWrap(True)
        self.lbl_backend_info.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_backend_info.setMinimumHeight(16)
        lay.addWidget(self.lbl_backend_info)

        # resources
        res_row = QHBoxLayout()
        res_row.setSpacing(10)
        w_col = QVBoxLayout()
        w_col.setSpacing(4)
        w_title = QHBoxLayout()
        wl = QLabel("تعداد worker")
        wl.setObjectName("FieldLabel")
        self.lbl_worker_auto = QLabel("خودکار")
        self.lbl_worker_auto.setObjectName("FieldHint")
        w_title.addWidget(wl)
        w_title.addStretch(1)
        w_title.addWidget(self.lbl_worker_auto)
        w_col.addLayout(w_title)
        self.combo_workers = QComboBox()
        self.combo_workers.addItem("خودکار (پیشنهادی)", 0)
        logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
        for i in range(1, logical + 1):
            self.combo_workers.addItem(f"{ac.fa_num(i)} فرایند", i)
        self.combo_workers.setFixedHeight(36)
        self.combo_workers.setToolTip("تعداد worker خودکار بر اساس هدف و هسته‌های فیزیکی CPU انتخاب می‌شود.")
        w_col.addWidget(self.combo_workers)

        m_col = QVBoxLayout()
        m_col.setSpacing(4)
        m_title = QHBoxLayout()
        ml = QLabel("سقف RAM (GB)")
        ml.setObjectName("FieldLabel")
        mh = QLabel("۰ = آزاد")
        mh.setObjectName("FieldHint")
        m_title.addWidget(ml)
        m_title.addStretch(1)
        m_title.addWidget(mh)
        m_col.addLayout(m_title)
        self.edit_mem = QLineEdit("۰")
        self.edit_mem.setPlaceholderText("۰")
        self.edit_mem.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.edit_mem.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.edit_mem.setFixedHeight(36)
        self.edit_mem.setToolTip("سقف حافظه‌ی مصرفی برنامه بر حسب گیگابایت؛ صفر یعنی بدون سقف. اعشار با ٫ یا . مجاز است.")
        m_col.addWidget(self.edit_mem)
        res_row.addLayout(w_col, 3)
        res_row.addLayout(m_col, 2)
        lay.addLayout(res_row)

        self.lbl_estimate = QLabel("")
        self.lbl_estimate.setObjectName("EstimateBox")
        self.lbl_estimate.setWordWrap(True)
        self.lbl_estimate.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_estimate.setMinimumHeight(48)
        lay.addWidget(self.lbl_estimate)

        # output path
        lay.addLayout(self._field_title("مسیر ذخیره‌ی خروجی", "فایل متنی .txt"))
        out_row = QHBoxLayout()
        out_row.setSpacing(6)
        self.edit_out = QLineEdit("")
        self.edit_out.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.edit_out.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.edit_out.setFixedHeight(36)
        self.edit_out.setPlaceholderText("مسیر فایل خروجی…")
        self.btn_browse = QPushButton()
        self.btn_browse.setObjectName("IconButton")
        self.btn_browse.setIcon(W.make_icon("browse", T.CYAN_SOFT, 18))
        self.btn_browse.setFixedSize(36, 36)
        self.btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_browse.setToolTip("انتخاب مسیر ذخیره‌ی خروجی")
        out_row.addWidget(self.edit_out, 1)
        out_row.addWidget(self.btn_browse, 0)
        lay.addLayout(out_row)

        lay.addStretch(1)
        W.add_hline(lay, 22)

        self.btn_start = QPushButton("  شروع محاسبه")
        self.btn_start.setObjectName("PrimaryButton")
        self.btn_start.setIcon(W.make_icon("play", "#041323", 18))
        self.btn_start.setFixedHeight(42)
        self.btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        lay.addWidget(self.btn_start)

        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.btn_pause = QPushButton("توقف موقت")
        self.btn_pause.setFixedHeight(36)
        self.btn_pause.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pause.setIcon(W.make_icon("pause", T.CYAN_SOFT, 16))
        self.btn_stop = QPushButton("توقف و ذخیره")
        self.btn_stop.setObjectName("DangerButton")
        self.btn_stop.setFixedHeight(36)
        self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop.setIcon(W.make_icon("stop", "#fecdd6", 15))
        act_row.addWidget(self.btn_pause, 1)
        act_row.addWidget(self.btn_stop, 1)
        lay.addLayout(act_row)

        self.btn_save = QPushButton("  ذخیره‌ی خروجی میانی")
        self.btn_save.setFixedHeight(34)
        self.btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save.setIcon(W.make_icon("save", T.CYAN_SOFT, 16))
        self.btn_save.setToolTip("استخراج ارقام تأییدشده از checkpoint فعلی و ذخیره در فایل؛ حین محاسبه هم ممکن است.")
        lay.addWidget(self.btn_save)
        return card

    # ------------------------------------------------------------------ UI: hero
    def _build_hero_card(self):
        card = W.GlassCard(radius=24, padding=18, spacing=10, accent=T.CYAN)
        self.hero_card = card
        lay = card.layout()

        top = QHBoxLayout()
        title = QLabel("وضعیت محاسبه")
        title.setObjectName("SectionTitle")
        hint = QLabel("پیشرفت بر اساس ارقام تأییدشده")
        hint.setObjectName("SectionHint")
        self.lbl_resume_chip = W.make_chip("ادامه از checkpoint", "ResumeChip")
        self.lbl_resume_chip.setVisible(False)
        top.addWidget(title)
        top.addWidget(hint)
        top.addStretch(1)
        top.addWidget(self.lbl_resume_chip)
        lay.addLayout(top)

        content = QHBoxLayout()
        content.setSpacing(18)
        self.ring = W.ProgressRing(size=238)
        content.addWidget(self.ring, 0, Qt.AlignmentFlag.AlignVCenter)

        detail = QVBoxLayout()
        detail.setSpacing(7)
        self.lbl_headline = QLabel("آماده برای شروع")
        self.lbl_headline.setObjectName("HeroHeadline")
        self.lbl_headline.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        detail.addWidget(self.lbl_headline)
        self.lbl_subline = QLabel("هدف و تنظیمات را مشخص کنید و «شروع محاسبه» را بزنید.")
        self.lbl_subline.setObjectName("HeroSubline")
        self.lbl_subline.setWordWrap(True)
        self.lbl_subline.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.lbl_subline.setMinimumHeight(30)
        detail.addWidget(self.lbl_subline)

        self.timeline = W.StageTimeline()
        detail.addWidget(self.timeline)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.m_digits = W.MetricTile("ارقام تأییدشده", "۰", f"از {ac.fa_num(DEFAULT_TARGET)} رقم", T.CYAN)
        self.m_speed = W.MetricTile("سرعت", "۰", "رقم بر ثانیه", T.MINT)
        self.m_elapsed = W.MetricTile("زمان سپری‌شده", "۰۰:۰۰:۰۰", "زمان فعال بدون توقف", T.BLUE)
        self.m_eta = W.MetricTile("زمان باقی‌مانده", "—", "تخمین زنده", T.VIOLET)
        grid.addWidget(self.m_digits, 0, 0)
        grid.addWidget(self.m_speed, 0, 1)
        grid.addWidget(self.m_elapsed, 1, 0)
        grid.addWidget(self.m_eta, 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        detail.addLayout(grid)

        spark_row = QHBoxLayout()
        spark_row.setSpacing(8)
        spark_lbl = QLabel("روند سرعت")
        spark_lbl.setObjectName("FieldHint")
        spark_row.addWidget(spark_lbl)
        self.spark = W.Sparkline()
        spark_row.addWidget(self.spark, 1)
        detail.addLayout(spark_row)
        content.addLayout(detail, 1)
        lay.addLayout(content)
        return card

    # ------------------------------------------------------------------ UI: system
    def _meter_row(self, layout, name, color_from, color_to):
        row = QVBoxLayout()
        row.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(6)
        lbl_name = QLabel(name)
        lbl_name.setObjectName("SystemName")
        lbl_value = QLabel("—")
        lbl_value.setObjectName("SystemValue")
        lbl_value.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(lbl_name)
        top.addStretch(1)
        top.addWidget(lbl_value)
        row.addLayout(top)
        bar = W.ThinBar(color_from=color_from, color_to=color_to, height=8)
        row.addWidget(bar)
        layout.addLayout(row)
        return lbl_value, bar

    def _build_system_card(self):
        card = W.GlassCard(radius=22, padding=16, spacing=8, accent=T.BLUE)
        self.system_card = card
        card.setFixedWidth(292)
        lay = card.layout()

        head = QHBoxLayout()
        title = QLabel("منابع سیستم")
        title.setObjectName("SectionTitle")
        hint = QLabel("پایش زنده")
        hint.setObjectName("SectionHint")
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(hint)
        lay.addLayout(head)

        self.lbl_cpu_value, self.bar_cpu = self._meter_row(lay, "پردازنده (کل سیستم)", T.CYAN, T.BLUE)
        self.lbl_ram_value, self.bar_ram = self._meter_row(lay, "حافظه‌ی برنامه", T.VIOLET_SOFT, T.VIOLET)
        self.lbl_gpu_value, self.bar_gpu = self._meter_row(lay, "GPU (فقط پایش)", T.MINT, T.CYAN)
        W.add_hline(lay, 22)

        self.lbl_hw_cpu = QLabel("در حال شناسایی پردازنده…")
        self.lbl_hw_cpu.setObjectName("HwLine")
        self.lbl_hw_cpu.setWordWrap(True)
        self.lbl_hw_cpu.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.lbl_hw_meta = QLabel("هسته‌ها: —")
        self.lbl_hw_meta.setObjectName("HwLine")
        self.lbl_hw_meta.setWordWrap(True)
        self.lbl_hw_os = QLabel("سیستم‌عامل: —")
        self.lbl_hw_os.setObjectName("HwLine")
        self.lbl_hw_os.setWordWrap(True)
        lay.addWidget(self.lbl_hw_cpu)
        lay.addWidget(self.lbl_hw_meta)
        lay.addWidget(self.lbl_hw_os)
        lay.addStretch(1)
        return card

    # ------------------------------------------------------------------ UI: log
    def _build_log_card(self):
        card = W.GlassCard(radius=22, padding=16, spacing=8, accent=None)
        self.log_card = card
        lay = card.layout()
        head = QHBoxLayout()
        head.setSpacing(8)
        title = QLabel("گزارش رویدادها")
        title.setObjectName("SectionTitle")
        hint = QLabel("آخرین اتفاقات محاسبه")
        hint.setObjectName("SectionHint")
        self.btn_open_dir = QPushButton(" پوشه‌ی خروجی")
        self.btn_open_dir.setObjectName("SmallButton")
        self.btn_open_dir.setIcon(W.make_icon("folder", T.CYAN_SOFT, 14))
        self.btn_open_dir.setFixedHeight(28)
        self.btn_open_dir.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.setToolTip("نمایش پوشه‌ی فایل خروجی در پنجره‌ی ویندوز")
        head.addWidget(title)
        head.addWidget(hint)
        head.addStretch(1)
        head.addWidget(self.btn_open_dir)
        lay.addLayout(head)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(400)
        self.log_view.setFrameShape(QFrame.Shape.NoFrame)
        self.log_view.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.log_view.setSizePolicy(self.log_view.sizePolicy().horizontalPolicy(),
                                    self.log_view.sizePolicy().verticalPolicy())
        lay.addWidget(self.log_view, 1)
        return card

    # ------------------------------------------------------------------ signals / settings
    def _connect_signals(self):
        self.edit_target.textChanged.connect(self._on_target_text_changed)
        self.sw_unlimited.toggled.connect(self._on_unlimited_toggled)
        self.combo_backend.currentIndexChanged.connect(self._on_backend_changed)
        self.combo_workers.currentIndexChanged.connect(self._on_resources_changed)
        self.edit_mem.textChanged.connect(self._on_resources_changed)
        self.edit_out.textEdited.connect(self._on_out_edited)
        self.btn_browse.clicked.connect(self._browse_output)
        self.btn_start.clicked.connect(self._start)
        self.btn_pause.clicked.connect(self._pause_clicked)
        self.btn_stop.clicked.connect(self._stop_clicked)
        self.btn_save.clicked.connect(self._save_clicked)
        self.btn_open_dir.clicked.connect(self._open_output_folder)

    def _restore_settings(self):
        s = self._settings
        if s is None:
            return
        try:
            geom = s.value("geometry")
            if geom is not None:
                self.restoreGeometry(geom)
        except Exception:
            pass
        text = str(s.value("target_text", ac.fa_num(DEFAULT_TARGET)))
        if text.strip():
            self.edit_target.setText(text)
        raw_unl = s.value("unlimited", False)
        unl = raw_unl if isinstance(raw_unl, bool) else str(raw_unl).lower() in ("true", "1", "yes")
        self.sw_unlimited.setChecked(unl, animate=False)
        backend = str(s.value("backend", "cpu"))
        bidx = self.combo_backend.findData("gpu" if backend == "gpu" else "cpu")
        self.combo_backend.setCurrentIndex(bidx if bidx >= 0 else 0)
        if self._selected_backend() == "gpu" and self.sw_unlimited.isChecked():
            self.sw_unlimited.setChecked(False, animate=False)
        try:
            workers = int(s.value("workers", 0))
        except (TypeError, ValueError):
            workers = 0
        idx = self.combo_workers.findData(workers)
        self.combo_workers.setCurrentIndex(idx if idx >= 0 else 0)
        mem_text = str(s.value("mem_text", "۰"))
        if mem_text.strip():
            self.edit_mem.setText(mem_text)

    def _save_settings(self):
        s = self._settings
        if s is None:
            return
        try:
            s.setValue("geometry", self.saveGeometry())
            s.setValue("target_text", self.edit_target.text())
            s.setValue("unlimited", self.sw_unlimited.isChecked())
            s.setValue("workers", int(self.combo_workers.currentData() or 0))
            s.setValue("backend", self._selected_backend())
            s.setValue("mem_text", self.edit_mem.text())
            s.sync()
        except Exception:
            pass

    def _check_preset(self, value):
        self.preset_group.setExclusive(False)
        for v, btn in self._preset_buttons.items():
            btn.setChecked(v == value)
        self.preset_group.setExclusive(True)

    def _sync_preset_from_text(self):
        if self.sw_unlimited.isChecked():
            self._check_preset(None)
            return
        self._planned_ok = True
        try:
            v = ac.parse_digits(self.edit_target.text())
        except ValueError:
            v = None
        self._check_preset(v if v in self._preset_buttons else None)

    def _apply_preset(self, value):
        if self._loading or self._inputs_locked:
            return
        self._check_preset(value)
        self.edit_target.setText(ac.fa_num(value))

    def _on_target_text_changed(self, _text):
        if self._loading:
            return
        self._sync_preset_from_text()
        self._on_settings_changed(reset=True)

    def _on_unlimited_toggled(self, checked):
        if self._loading:
            return
        self._sync_preset_from_text()
        self._on_settings_changed(reset=True)

    def _on_backend_changed(self, *_):
        if self._loading:
            return
        if self._selected_backend() == "gpu" and self.sw_unlimited.isChecked():
            self.sw_unlimited.setChecked(False)      # triggers _on_settings_changed
        self._refresh_backend_info()
        self._on_settings_changed(reset=True)

    def _on_resources_changed(self, *_):
        if self._loading:
            return
        self._update_estimate_box()
        self._refresh_view()

    def _on_out_edited(self, text):
        if self._loading:
            return
        self._out_auto = False
        self.edit_out.setToolTip(os.path.expanduser(text.strip()))

    def _on_settings_changed(self, reset=False):
        unlimited = self.sw_unlimited.isChecked()
        self._planned_unlimited = unlimited
        target, ok, err = None, True, ""
        if not unlimited:
            try:
                target = ac.parse_digits(self.edit_target.text())
            except ValueError as e:
                ok, err = False, str(e)
        self._planned_ok, self._planned_error, self._planned_target = ok, err, target
        if reset and not self._inputs_locked:
            self.controller.reset_preview(target if ok else None)
            self.spark.clear()
            self._last_speed_active = -1.0
            self._last_output = None
            self._log_stage = None
            self._save_only_run = False
            self._run_finished = True
        if self._out_auto or not self.edit_out.text().strip():
            self._set_suggested_path()
        self._update_estimate_box()
        self._refresh_view()

    def _set_suggested_path(self):
        if self._planned_unlimited:
            fname = "pi_max.txt"
        elif self._planned_ok and self._planned_target:
            fname = f"pi_{self._planned_target}.txt"
        else:
            fname = "pi_output.txt"
        path = os.path.join(APP_DIR, fname)
        self._suggested_out = path
        self.edit_out.setText(path)
        self.edit_out.setCursorPosition(0)
        self.edit_out.setToolTip(path)
        self._out_auto = True

    def _update_estimate_box(self):
        backend = self._selected_backend()
        if self._planned_unlimited:
            if backend == "gpu":
                self.lbl_estimate.setText(
                    "حالت نامحدود در بک‌اند GPU پشتیبانی نمی‌شود؛ تعداد ارقام را مشخص کنید.")
            else:
                self.lbl_estimate.setText(
                    "حالت نامحدود: محاسبه تا STOP ادامه می‌یابد؛ checkpoint هر ۶۰ ثانیه و هنگام توقف ذخیره می‌شود.")
            return
        if not self._planned_ok:
            self.lbl_estimate.setText("ورودی هدف نامعتبر است: " + self._planned_error)
            return
        if backend == "gpu":
            try:
                import pi_gpu
                est = pi_gpu.estimate_resources(self._planned_target)
            except Exception:                   # frozen exe: pi_gpu is not bundled
                est = {"ram_gb": 0.5 + self._planned_target * 40.0 / 2**30,
                       "vram_gb": 0.5 + min(4.5, self._planned_target * 4.5e-8),
                       "disk_gb": self._planned_target * 1.2 / 2**30 + 2.0 / 2**10}
            self.lbl_worker_auto.setText("در حالت GPU: ۱ فرایند")
            lines = [
                "موتور GPU (CUDA/CuPy): بدون checkpoint و توقف موقت",
                f"برآورد RAM: {ac.fa_decimal(est['ram_gb'], 2)} گیگابایت • "
                f"VRAM: {ac.fa_decimal(est['vram_gb'], 2)} گیگابایت • "
                f"دیسک: {ac.fa_decimal(est['disk_gb'], 2)} گیگابایت",
            ]
            try:
                ac.parse_memory_gb(self.edit_mem.text())
            except ValueError:
                lines.insert(0, "سقف RAM نامعتبر است؛ مثل ۲ یا ۲٫۵ وارد کنید.")
            self.lbl_estimate.setText("\n".join(lines))
            return
        est = pi_engine.estimate_resources(self._planned_target)
        w_auto = pi_engine.auto_workers(self._planned_target)
        chosen = int(self.combo_workers.currentData() or 0)
        w_txt = f"خودکار ({ac.fa_num(w_auto)})" if chosen == 0 else ac.fa_num(chosen)
        self.lbl_worker_auto.setText(f"خودکار: {ac.fa_num(w_auto)}" if chosen == 0 else "انتخاب دستی")
        lines = [f"برآورد اوج RAM: {ac.fa_decimal(est['ram_gb'], 2)} گیگابایت • دیسک: {ac.fa_decimal(est['disk_gb'], 2)} گیگابایت",
                 f"checkpoint: {ac.fa_decimal(est['checkpoint_gb'], 2)} گیگابایت • worker: {w_txt}"]
        try:
            mem = ac.parse_memory_gb(self.edit_mem.text())
            if mem > 0:
                lines[1] += f" • سقف: {ac.fa_decimal(mem, 2)} گیگابایت"
        except ValueError:
            lines.insert(0, "سقف RAM نامعتبر است؛ مثل ۲ یا ۲٫۵ وارد کنید.")
        self.lbl_estimate.setText("\n".join(lines))

    def _browse_output(self):
        if self._inputs_locked:
            return
        current = os.path.expanduser(self.edit_out.text().strip() or self._suggested_out)
        start_dir = os.path.dirname(current)
        if not os.path.isdir(start_dir):
            start_dir = APP_DIR
        path, _ = QFileDialog.getSaveFileName(
            self, "انتخاب مسیر ذخیره‌ی خروجی", current or os.path.join(start_dir, "pi.txt"),
            "فایل متنی (*.txt);;همه‌ی فایل‌ها (*)",
            options=QFileDialog.Option.DontUseNativeDialog)
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".txt"
        self._out_auto = False
        self.edit_out.setText(path)
        self.edit_out.setCursorPosition(0)
        self.edit_out.setToolTip(path)

    # ------------------------------------------------------------------ log / misc
    def _log(self, text, level="info"):
        if not hasattr(self, "log_view"):
            return
        color = LOG_COLORS.get(level, LOG_COLORS["info"])
        ts = ac.to_fa_digits(time.strftime("%H:%M:%S"))
        body = html.escape(str(text)).replace("\n", "<br>")
        self.log_view.appendHtml(
            f'<span style="color:#56688f">[{ts}]</span> <span style="color:{color}">{body}</span>')
        sb = self.log_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _enable_dark_titlebar(self):
        if self._dark_title_done or sys.platform != "win32":
            return
        self._dark_title_done = True
        try:
            hwnd = int(self.winId())
            val = ctypes.c_int(1)
            for attr in (20, 19):           # DWMWA_USE_IMMERSIVE_DARK_MODE (Win11 / Win10 2004+)
                ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd, attr, ctypes.byref(val), ctypes.sizeof(val))
        except Exception:
            pass

    def showEvent(self, event):
        super().showEvent(event)
        self._enable_dark_titlebar()

    # ------------------------------------------------------------------ run control
    def _alive(self):
        return self._proc is not None and self._proc.is_alive()

    def _busy(self):
        return self.controller.state in ACTIVE_STATES or self._alive()

    def _send_cmd(self, cmd):
        if not self._alive() or self._cmd_q is None:
            return False
        try:
            self._cmd_q.put(cmd)
            return True
        except Exception as e:
            self._log(f"ارسال فرمان به موتور ناموفق بود: {e}", "error")
            return False

    def _close_queues(self):
        for q in (self._cmd_q, self._evt_q):
            if q is None:
                continue
            for name in ("cancel_join_thread", "close"):
                fn = getattr(q, name, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
        self._cmd_q = None
        self._evt_q = None

    def _spawn_worker(self, target, out_path, workers, save_only, mem_gb, backend="cpu"):
        os.makedirs(APP_DIR, exist_ok=True)
        cmd_q, evt_q = mp.Queue(), mp.Queue()
        proc = None
        try:
            if backend == "gpu":
                import pi_gpu
                info = (self._backend_info or {}).get("info") or {}
                gpu_name = (info.get("name") or (self._hw.get("gpu") or {}).get("name") or "")
                meta = {
                    "target_digits": target,
                    "algorithm": "Chudnovsky + GPU FFT bigints (CuPy/CUDA)",
                    "cpu": self._hw.get("cpu") or "",
                    "gpu": gpu_name,
                    "workers": 1,
                    "backend": "gpu",
                    "app": "PiStudio 3.0",
                }
                proc = mp.Process(
                    target=pi_gpu.worker,
                    args=(target, None, out_path, cmd_q, evt_q, 1,
                          bool(save_only), meta, None, 0, None),
                    name="pi-gpu-worker")
            else:
                meta = {
                    "target_digits": target,
                    "algorithm": "Chudnovsky + balanced binary splitting",
                    "cpu": self._hw.get("cpu") or "",
                    "workers": workers,
                    "backend": "cpu",
                    "app": "PiStudio 3.0",
                }
                mem = int(mem_gb * 2**30) if mem_gb and mem_gb > 0 else None
                ckpt = pi_checkpoint.path_for(APP_DIR, target)
                proc = mp.Process(
                    target=pi_engine.worker,
                    args=(target, ckpt, out_path, cmd_q, evt_q, workers,
                          bool(save_only), meta, mem, pi_engine.BLOCK_TERMS, LEGACY_CKPT),
                    name="pi-worker")
            proc.start()
        except BaseException:
            for q in (cmd_q, evt_q):
                for name in ("cancel_join_thread", "close"):
                    fn = getattr(q, name, None)
                    if callable(fn):
                        try:
                            fn()
                        except Exception:
                            pass
            self._proc = self._cmd_q = self._evt_q = None
            raise
        self._cmd_q, self._evt_q = cmd_q, evt_q
        self._proc = proc
        self._workers_requested = workers
        self._active_out_path = out_path
        self._active_backend = backend

    def _show_error(self, title, text):
        QMessageBox.critical(self, title, text)

    def _confirm_overwrite(self, path):
        if not os.path.exists(path):
            return True
        return QMessageBox.question(
            self, "بازنویسی فایل خروجی",
            f"فایل «{os.path.basename(path)}» از قبل وجود دارد. در صورت تکمیل موفق، "
            "محتوای قبلی به‌صورت اتمی جایگزین می‌شود. ادامه می‌دهید؟",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def _prepare_out_path(self, raw_path, title="مسیر خروجی"):
        """Expand, validate and create the parent directory. Returns path or None."""
        raw = (raw_path or "").strip() or self._suggested_out
        if not raw:
            self._show_error(title, "مسیر فایل خروجی مشخص نشده است.")
            return None
        path = os.path.abspath(os.path.expanduser(raw))
        if os.path.isdir(path):
            self._show_error(title, "مسیر انتخاب‌شده یک پوشه است؛ لطفاً نام یک فایل مانند pi.txt را وارد کنید.")
            return None
        if not os.path.splitext(path)[1]:
            path += ".txt"
        out_dir = os.path.dirname(path) or os.getcwd()
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as e:
            self._show_error(title, f"ساخت پوشه‌ی خروجی ممکن نیست:\n{e}")
            return None
        if os.path.isdir(path):
            self._show_error(title, "مسیر انتخاب‌شده یک پوشه است؛ لطفاً نام یک فایل انتخاب کنید.")
            return None
        return path

    def _start(self):
        if self._closing:
            return
        self._poll_events()
        if self._proc is not None:
            if self._proc.is_alive():
                return
            self._on_proc_exit()
        backend = self._selected_backend()
        unlimited = self.sw_unlimited.isChecked()
        if backend == "gpu" and unlimited:
            self._show_error("حالت نامحدود در GPU",
                             "حالت محاسبه‌ی نامحدود در بک‌اند GPU پشتیبانی نمی‌شود؛ "
                             "تعداد ارقام را مشخص کنید یا موتور CPU را انتخاب کنید.")
            return
        if backend == "gpu":
            info = self._backend_info
            if info is None and getattr(sys, "frozen", False):
                info = frozen_gpu_error()
            if info is not None and not info.get("ok"):
                self._show_error("GPU در دسترس نیست",
                                 str(info.get("error") or "CUDA/CuPy در دسترس نیست"))
                return
        target = None
        if not unlimited:
            try:
                target = ac.parse_digits(self.edit_target.text())
            except ValueError as e:
                self._show_error("ورودی نامعتبر", str(e))
                self.edit_target.setFocus()
                return
        try:
            mem_gb = ac.parse_memory_gb(self.edit_mem.text())
        except ValueError as e:
            self._show_error("ورودی نامعتبر", str(e))
            self.edit_mem.setFocus()
            return
        workers = 1 if backend == "gpu" else int(self.combo_workers.currentData() or 0)
        out_path = self._prepare_out_path(self.edit_out.text(), "مسیر خروجی نامعتبر")
        if not out_path:
            return
        out_dir = os.path.dirname(out_path)
        try:
            free_disk_gb = shutil.disk_usage(out_dir).free / 2**30
            existing_output_bytes = 0
            for p in (out_path, out_path + ".meta.json"):
                try:
                    if os.path.isfile(p):
                        existing_output_bytes += os.path.getsize(p)
                except OSError:
                    pass
        except OSError as e:
            self._show_error("خطای دیسک", f"خواندن فضای آزاد دیسک ممکن نیست:\n{e}")
            return
        vm = psutil.virtual_memory()
        vram_total_gb = None
        if backend == "gpu":
            g = self._hw.get("gpu") or {}
            if g.get("vram_total_mb"):
                vram_total_gb = float(g["vram_total_mb"]) / 1024.0
        issues = ac.preflight_run(
            target, mem_gb, available_ram_gb=vm.available / 2**30,
            total_ram_gb=vm.total / 2**30, free_disk_gb=free_disk_gb,
            backend=backend, vram_total_gb=vram_total_gb,
            existing_output_bytes=existing_output_bytes)
        errors = [m for lvl, m in issues if lvl == "error"]
        warns = [m for lvl, m in issues if lvl == "warn"]
        if errors:
            self._show_error("پیش‌نیازهای اجرا برقرار نیست", "\n\n".join(errors))
            return
        if warns:
            ans = QMessageBox.question(
                self, "تأیید اجرا", "\n\n".join(warns) + "\n\nآیا می‌خواهید ادامه دهید؟",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if ans != QMessageBox.StandardButton.Yes:
                return
        if not self._confirm_overwrite(out_path):
            return
        self.edit_out.setText(out_path)
        self.edit_out.setCursorPosition(0)
        self.edit_out.setToolTip(out_path)
        self._out_auto = (os.path.basename(out_path) == os.path.basename(self._suggested_out)
                          and os.path.dirname(out_path) == APP_DIR)
        self._save_settings()

        self.controller.begin(target, backend=backend)
        self._run_finished = False
        self._save_only_run = False
        self._last_output = None
        self._log_stage = None
        self._active_backend = backend
        self.spark.clear()
        self._last_speed_active = -1.0
        self._active_out_path = out_path
        try:
            self._spawn_worker(target, out_path, workers, False, mem_gb, backend=backend)
        except Exception as e:
            self._run_finished = True
            self.controller.on_error(str(e))
            self._log(f"راه‌اندازی موتور محاسبه ناموفق بود: {e}", "error")
            self._refresh_view()
            return
        size_txt = "نامحدود" if target is None else f"{ac.fa_num(target)} رقم"
        if backend == "gpu":
            info = (self._backend_info or {}).get("info") or {}
            dev = info.get("name") or (self._hw.get("gpu") or {}).get("name") or "CUDA"
            self._log(f"شروع محاسبه روی GPU: {size_txt} • دستگاه: {dev} • "
                      "بدون checkpoint (فقط توقف کامل)", "accent")
        else:
            w_txt = "خودکار" if workers == 0 else f"{ac.fa_num(workers)} فرایند"
            self._log(f"شروع محاسبه: {size_txt} • worker: {w_txt} • سقف RAM: "
                      + ("بدون سقف" if mem_gb <= 0 else f"{ac.fa_decimal(mem_gb, 2)} گیگابایت"), "accent")
        self._log(f"خروجی: {_ltr(out_path)}", "muted")
        self._refresh_view()

    def _pause_clicked(self):
        state = self.controller.state
        if self.controller.backend == "gpu":
            self._log("توقف موقت در حالت GPU پشتیبانی نمی‌شود؛ حالت GPU checkpoint ندارد. "
                      "برای پایان از «توقف» استفاده کنید.", "warn")
            return
        if state == "running":
            if self._send_cmd(("pause",)):
                self.controller.mark_pause_requested()
                self._log("توقف موقت درخواست شد؛ پس از پایان بلوک جاری checkpoint ذخیره می‌شود.", "warn")
                self._refresh_view()
        elif state == "paused":
            if self._send_cmd(("resume",)):
                self.controller.mark_resume_requested()
                self._log("ادامه‌ی محاسبه از همان نقطه.", "accent")
                self._refresh_view()

    def _stop_clicked(self):
        state = self.controller.state
        if state not in ("running", "pausing", "paused", "finalizing"):
            return
        if not self._alive():
            return
        if self._send_cmd(("stop",)):
            is_gpu = self.controller.backend == "gpu"
            was_final = state == "finalizing" or self.controller.phase == "final"
            self.controller.mark_stop_requested()
            if is_gpu:
                self._log("درخواست توقف محاسبه‌ی GPU ثبت شد؛ حالت GPU checkpoint ندارد و "
                          "پیشرفت ذخیره نمی‌شود.", "warn")
            elif was_final:
                self._log("توقف مرحله‌ی نهایی درخواست شد؛ checkpoint اصلی حفظ می‌شود.", "warn")
            else:
                self._log("درخواست توقف ثبت شد؛ پیشرفت در checkpoint ذخیره می‌شود.", "warn")
            self._refresh_view()

    def _ask_save_path(self, default_name):
        current = os.path.expanduser(self.edit_out.text().strip() or self._suggested_out)
        start_dir = os.path.dirname(current) or APP_DIR
        if not os.path.isdir(start_dir):
            start_dir = APP_DIR
        path, _ = QFileDialog.getSaveFileName(
            self, "ذخیره‌ی خروجی", os.path.join(start_dir, default_name),
            "فایل متنی (*.txt);;همه‌ی فایل‌ها (*)",
            options=QFileDialog.Option.DontUseNativeDialog)
        if not path:
            return None
        if not os.path.splitext(path)[1]:
            path += ".txt"
        return os.path.abspath(os.path.expanduser(path))

    def _save_clicked(self):
        if self._closing:
            return
        self._poll_events()
        state = self.controller.state
        if self._selected_backend() == "gpu" and not self._alive():
            self._log("ذخیره‌ی خروجی میانی فقط در حالت CPU (checkpoint) ممکن است؛ "
                      "حالت GPU هیچ checkpoint ذخیره نمی‌کند.", "warn")
            return
        if self._alive():
            if self.controller.backend == "gpu":
                self._log("ذخیره‌ی خروجی میانی در حالت GPU پشتیبانی نمی‌شود؛ "
                          "نتیجه در پایان محاسبه ذخیره می‌شود.", "warn")
                return
            if state not in ("running", "paused"):
                self._log("در این مرحله ذخیره‌ی خروجی میانی ممکن نیست؛ کمی بعد دوباره تلاش کنید.", "warn")
                return
            path = self._ask_save_path("pi_partial.txt")
            if not path:
                return
            prepared = self._prepare_out_path(path, "مسیر ذخیره نامعتبر")
            if not prepared:
                return
            if not self._confirm_overwrite(prepared):
                return
            if self._send_cmd(("save", prepared)):
                self._log(f"درخواست ذخیره‌ی خروجی میانی ({_ltr(prepared)}) ارسال شد.", "accent")
            return
        if self._proc is not None:
            self._on_proc_exit()
        unlimited = self.sw_unlimited.isChecked()
        target = None
        if not unlimited:
            try:
                target = ac.parse_digits(self.edit_target.text())
            except ValueError as e:
                self._show_error("ورودی نامعتبر", str(e))
                return
        base = pi_checkpoint.path_for(APP_DIR, target)
        candidates = (base, base + ".prev", base + ".tmp")
        if not any(os.path.exists(x) for x in candidates) and not os.path.exists(LEGACY_CKPT):
            QMessageBox.information(
                self, "اطلاع",
                "برای این هدف هنوز نتیجه‌ی ذخیره‌شده‌ای وجود ندارد. ابتدا محاسبه را شروع کنید "
                "یا هدف را روی همان محاسبه‌ی متوقف‌شده نگه دارید.")
            return
        default_name = f"pi_partial_{'max' if target is None else target}.txt"
        path = self._ask_save_path(default_name)
        if not path:
            return
        prepared = self._prepare_out_path(path, "مسیر ذخیره نامعتبر")
        if not prepared:
            return
        if not self._confirm_overwrite(prepared):
            return
        self.controller.begin_save_only(target)
        self._run_finished = False
        self._save_only_run = True
        self._last_output = None
        self._log_stage = None
        self._active_out_path = prepared
        try:
            self._spawn_worker(target, prepared, 1, True, 0.0)
        except Exception as e:
            self._run_finished = True
            self._save_only_run = False
            self.controller.on_error(str(e))
            self._log(f"راه‌اندازی استخراج خروجی ناموفق بود: {e}", "error")
        else:
            self._log("استخراج ارقام تأییدشده از checkpoint و ذخیره‌ی خروجی میانی آغاز شد…", "accent")
        self._refresh_view()

    def _open_output_folder(self):
        path = self._last_output
        if not path or not os.path.exists(path):
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(os.path.abspath(path))))

    # ------------------------------------------------------------------ engine events
    @staticmethod
    def _fmt_sec(value):
        try:
            return ac.to_fa_digits(f"{float(value):.1f}") + " ثانیه"
        except (TypeError, ValueError):
            return "—"

    def _handle_event(self, msg):
        if not isinstance(msg, (tuple, list)) or not msg:
            self._log("پیام نامعتبر از موتور دریافت شد و نادیده گرفته شد.", "warn")
            return
        kind = msg[0]
        if kind == "init":
            info = msg[1] if len(msg) > 1 and isinstance(msg[1], dict) else {}
            self.controller.on_init(info)
            if info.get("backend") == "gpu":
                self._active_backend = "gpu"
                dev = info.get("device") or (self._hw.get("gpu") or {}).get("name") or "CUDA"
                mf = info.get("max_fft_log2")
                extra = f" • حداکثر FFT: ۲^{ac.fa_num(mf)}" if mf else ""
                self._log(f"موتور GPU آماده شد • دستگاه: {dev} • بدون checkpoint{extra}", "info")
            else:
                w = info.get("workers")
                bs = info.get("block_size")
                pieces = []
                if w is not None:
                    pieces.append(f"{ac.fa_num(w)} worker")
                if bs is not None:
                    pieces.append(f"بلوک‌های {ac.fa_num(bs)} ترمی")
                text = "موتور محاسبه آماده شد" + (" • " + " • ".join(pieces) if pieces else "")
                if info.get("k"):
                    text += f" • ادامه از {ac.fa_num(info['k'])} ترم checkpoint"
                self._log(text, "info")
        elif kind == "progress":
            if len(msg) >= 3:
                self.controller.on_progress(
                    msg[1], msg[2], msg[3] if len(msg) > 3 else "running",
                    frac=msg[4] if len(msg) > 4 else None)
        elif kind == "eta":
            if len(msg) >= 3:
                self.controller.on_eta(msg[1], msg[2], msg[3] if len(msg) > 3 else "compute")
        elif kind == "phase":
            if len(msg) >= 2:
                self.controller.on_phase(msg[1], msg[2] if len(msg) > 2 else None)
                self._log_stage = None
                if msg[1] == "finalizing":
                    self._log("ارقام هدف تأیید شد؛ ورود به مرحله‌ی نهایی (جمع‌بندی، جذر، تقسیم، "
                              "تبدیل به ارقام و نوشتن فایل)…", "violet")
        elif kind == "stage":
            if len(msg) >= 2:
                stage = msg[1]
                self.controller.on_stage(stage, msg[2] if len(msg) > 2 else None)
                if stage != self._log_stage:
                    self._log_stage = stage
                    prefix = ("مرحله‌ی محاسبه" if self.controller.backend == "gpu"
                              else "مرحله‌ی نهایی")
                    self._log(f"{prefix} — {STAGE_LABELS.get(stage, stage)}", "violet")
        elif kind == "warning":
            text = msg[1] if len(msg) > 1 else ""
            self._log(f"هشدار: {text}", "warn")
        elif kind == "saved":
            if len(msg) >= 3:
                path, n = msg[1], msg[2]
                was_save_only = self._save_only_run or self.controller.save_only
                self.controller.on_saved(path, n)
                self._last_output = path
                self._log(f"خروجی میانی ذخیره شد: {ac.fa_num(n)} رقم تأییدشده → {_ltr(path)}", "success")
                if was_save_only:
                    self._save_only_run = False
                    self._run_finished = True
        elif kind == "stopped":
            n = msg[1] if len(msg) > 1 else 0
            was_gpu = self.controller.backend == "gpu"
            self.controller.on_stopped(n)
            self._run_finished = True
            if was_gpu:
                self._log("محاسبه‌ی GPU متوقف شد؛ حالت GPU checkpoint ندارد و پیشرفت ذخیره نشد. "
                          "برای اجرای دوباره، محاسبه از ابتدا آغاز می‌شود.", "warn")
            else:
                self._log(f"محاسبه متوقف شد؛ پیشرفت (تا {ac.fa_num(n)} رقم) در checkpoint ذخیره شد. "
                          "با شروع دوباره‌ی همین هدف، کار ادامه می‌یابد.", "warn")
                self._log("برای گرفتن خروجی میانی از «ذخیره‌ی خروجی میانی» استفاده کنید.", "muted")
        elif kind == "done":
            if len(msg) >= 4:
                path, n, active = msg[1], msg[2], msg[3]
                if n is None:                    # defensive: unlimited runs have no target count
                    n = self.controller.digits
                stats = msg[4] if len(msg) > 4 and isinstance(msg[4], dict) else {}
                self.controller.on_done(path, n, active, stats)
                self._run_finished = True
                self._last_output = path
                if stats.get("backend") == "gpu":
                    self._log(f"محاسبه‌ی GPU کامل شد: {ac.fa_num(n)} رقم در {ac.fmt_time(active)} "
                              f"(محاسبه و تبدیل {self._fmt_sec(stats.get('compute_s'))} • "
                              f"نوشتن {self._fmt_sec(stats.get('write_s'))} • "
                              f"دستگاه {stats.get('device') or 'GPU'})", "success")
                else:
                    self._log(f"محاسبه کامل شد: {ac.fa_num(n)} رقم در {ac.fmt_time(active)} "
                              f"(محاسبه {self._fmt_sec(stats.get('compute_s'))} • "
                              f"استخراج {self._fmt_sec(stats.get('extract_s'))} • "
                              f"نوشتن {self._fmt_sec(stats.get('write_s'))})", "success")
                self._log(f"فایل خروجی و متادیتای SHA-256 آماده است: {_ltr(path)}", "success")
        elif kind == "error":
            text = msg[1] if len(msg) > 1 else "خطای نامشخص"
            self.controller.on_error(text)
            self._run_finished = True
            self._save_only_run = False
            self._log(f"خطا: {text}", "error")
        else:
            self._log(f"پیام ناشناخته از موتور: {kind}", "warn")

    def _drain_events(self, wait=0.0):
        q = self._evt_q
        if q is None:
            return False
        got = False
        deadline = time.monotonic() + max(0.0, wait)
        while True:
            try:
                msg = q.get_nowait()
            except queue.Empty:
                if time.monotonic() < deadline:
                    try:
                        msg = q.get(timeout=max(0.01, deadline - time.monotonic()))
                    except (queue.Empty, EOFError, OSError):
                        break
                else:
                    break
            except (EOFError, OSError):
                break
            got = True
            self._handle_event(msg)
        return got

    def _poll_events(self):
        self._drain_events(0.0)
        if self._proc is not None and not self._proc.is_alive():
            if not self._run_finished:
                self._drain_events(0.15)
            self._on_proc_exit()
            if self._closing_done:
                return
        if self._closing and time.monotonic() - self._closing_t > CLOSE_TIMEOUT:
            self._force_close()
            return
        self._refresh_view()

    def _on_proc_exit(self):
        proc = self._proc
        if proc is None:
            return
        code = proc.exitcode
        try:
            proc.join(0.2)
        except Exception:
            pass
        self._proc = None
        self._close_queues()
        # A crashed worker cannot remove its own staging files; clean leftovers for
        # this exact output path (never touches another run's or completed output).
        if self._active_out_path:
            try:
                pi_io.cleanup_temp_files(self._active_out_path, None)
            except Exception:
                pass
        if self._closing:
            self._finish_close()
            return
        if not self._run_finished:
            self._run_finished = True
            if self.controller.backend == "gpu":
                msg = (f"پردازش GPU به‌طور غیرمنتظره پایان یافت (کد خروج "
                       f"{ac.to_fa_digits(code)}). حالت GPU checkpoint ندارد؛ "
                       "برای اجرای دوباره، محاسبه از ابتدا آغاز می‌شود.")
            else:
                msg = (f"پردازش محاسبه به‌طور غیرمنتظره پایان یافت (کد خروج "
                       f"{ac.to_fa_digits(code)}). آخرین checkpoint معتبر حفظ شده است؛ "
                       "ممکن است کمبود حافظه علت آن باشد.")
            self.controller.on_error(msg)
            self._log(msg, "error")
        self._refresh_view()

    def _tick(self):
        self._cpu = psutil.cpu_percent(None)
        self._tick_count += 1
        if self._tick_count % 2 == 1 or not self._rss_bytes:
            self._rss_bytes = process_tree_rss()
        snap = self.controller.snapshot()
        if (snap["state"] == "running" and snap["speed"] > 0
                and snap["active"] - self._last_speed_active >= 0.5):
            self._last_speed_active = snap["active"]
            self.spark.add_value(snap["speed"])
        if self._closing and time.monotonic() - self._closing_t > CLOSE_TIMEOUT:
            self._force_close()
            return
        self._refresh_view()

    # ------------------------------------------------------------------ closing
    def _finish_close(self):
        if self._closing_done:
            return
        self._closing_done = True
        self._stop_services()
        self._save_settings()
        self._allow_close = True
        self.close()

    def _force_close(self):
        proc = self._proc
        out_path = self._active_out_path
        pids = set()
        if proc is not None:
            pid = getattr(proc, "pid", None)
            if pid:
                pids.add(pid)
            try:
                parent = psutil.Process(pid) if pid else None
                if parent is not None:
                    children = parent.children(recursive=True)
                    for c in children:
                        if getattr(c, "pid", None):
                            pids.add(c.pid)
                        try:
                            c.kill()
                        except Exception:
                            pass
                    try:
                        parent.kill()
                    except Exception:
                        pass
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.join(2)
            except Exception:
                pass
            try:
                if proc.is_alive():
                    proc.kill()
                    proc.join(1)
            except Exception:
                pass
            if self.controller.backend == "gpu":
                self._log("مهلت خروج پایان یافت؛ پردازش GPU به اجبار بسته شد (بدون checkpoint).", "warn")
            else:
                self._log("مهلت خروج پایان یافت؛ پردازش به اجبار بسته شد. آخرین checkpoint معتبر باقی ماند.", "warn")
        # Remove staging files of this exact output for every known worker/child pid
        # (and any leftover pid of the same output), never touching other outputs.
        if out_path:
            for pid in pids:
                try:
                    pi_io.cleanup_temp_files(out_path, pid)
                except Exception:
                    pass
            try:
                pi_io.cleanup_temp_files(out_path, None)
            except Exception:
                pass
        self._proc = None
        self._close_queues()
        self._finish_close()

    def closeEvent(self, event):
        if self._allow_close:
            self._stop_services()
            self._save_settings()
            event.accept()
            return
        if self._closing:
            event.ignore()
            return
        self._poll_events()
        state = self.controller.state
        if not self._alive() and state not in ACTIVE_STATES:
            self._allow_close = True
            self._stop_services()
            self._save_settings()
            event.accept()
            return
        if self.controller.backend == "gpu":
            question = ("محاسبه‌ی GPU در حال اجراست. با خروج، درخواست توقف پردازش فرستاده "
                        "می‌شود؛ حالت GPU checkpoint ندارد و پیشرفت ذخیره نمی‌شود. خارج می‌شوید؟")
        elif state == "saving":
            question = ("ذخیره‌ی خروجی میانی در حال اجراست. با خروج، درخواست توقف فرستاده "
                        "می‌شود و فایل ناقص ساخته نمی‌شود. خارج می‌شوید؟")
        else:
            question = ("محاسبه در حال اجراست. با خروج، درخواست توقف فرستاده می‌شود، پیشرفت در checkpoint "
                        "ذخیره می‌شود و اجرای بعدی می‌تواند ادامه دهد. خارج می‌شوید؟")
        ans = QMessageBox.question(
            self, "خروج از برنامه", question,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if ans != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        self._closing = True
        self._closing_t = time.monotonic()
        event.ignore()
        if self._alive():
            # Send STOP for every active state, including saving; when already
            # stopping the request is on its way and no duplicate is queued.
            if state != "stopping" and self._send_cmd(("stop",)):
                self.controller.mark_stop_requested()
            if self.controller.backend == "gpu":
                self._log("در حال توقف پردازش GPU و خروج (بدون ذخیره‌ی پیشرفت)…", "warn")
            elif state == "saving":
                self._log("در حال توقف ذخیره‌ی خروجی میانی و خروج…", "warn")
            else:
                self._log("در حال ذخیره‌ی پیشرفت و خروج…", "warn")
            self._refresh_view()
        else:
            self._finish_close()

    def _force_close_if_needed(self):
        if self._closing and time.monotonic() - self._closing_t > CLOSE_TIMEOUT:
            self._force_close()
            return True
        return False

    # ------------------------------------------------------------------ view refresh
    def _set_btn(self, btn, text, icon_name, color, enabled, tooltip=""):
        key = (text, icon_name, color, tooltip)
        if self._btn_keys.get(id(btn)) != key:
            self._btn_keys[id(btn)] = key
            btn.setText(text)
            if icon_name:
                btn.setIcon(W.make_icon(icon_name, color, 17))
            btn.setToolTip(tooltip)
        if btn.isEnabled() != bool(enabled):
            btn.setEnabled(bool(enabled))

    def _hero_texts(self, snap):
        state = snap["state"]
        stage = snap["stage"]
        digits = snap["digits"]
        gpu_stage = (snap["backend"] == "gpu" and state in ("running", "stopping"))
        if gpu_stage:
            stage_label = STAGE_SHORT.get(stage or "split", "پیشرفت")
            return ("در حال محاسبه‌ی π روی GPU",
                    f"{FINAL_STAGE_TEXT.get(stage or 'split', stage_label)} "
                    "بدون checkpoint؛ توقف کامل ممکن است.")
        if state == "running":
            parts = []
            if snap["workers"]:
                parts.append(f"{ac.fa_num(snap['workers'])} worker")
            if self.controller.block_size:
                parts.append(f"بلوک {ac.fa_num(self.controller.block_size)} ترمی")
            sub = "ارقام نمایش‌داده‌شده با کران خطای ریاضی تأیید شده‌اند."
            if parts:
                sub += " " + " • ".join(parts)
            if self.controller.resumed:
                sub += " • ادامه از checkpoint"
            return "در حال محاسبه‌ی π", sub
        if state == "pausing":
            return ("در حال توقف موقت…",
                    "پس از پایان بلوک جاری، checkpoint ذخیره و پردازش متوقف می‌شود.")
        if state == "paused":
            return ("محاسبه متوقف شده است",
                    "زمان و منابع مصرف نمی‌شوند؛ برای ادامه دکمه‌ی «ادامه‌ی محاسبه» را بزنید.")
        if state == "finalizing":
            stage_txt = FINAL_STAGE_TEXT.get(stage or "fold", FINAL_STAGE_TEXT["fold"])
            return ("مرحله‌ی نهایی در حال اجراست",
                    stage_txt + " توقف با دکمه‌ی «توقف و ذخیره» ممکن است و checkpoint حفظ می‌شود.")
        if state == "stopping":
            if snap["backend"] == "gpu":
                return ("در حال توقف محاسبه‌ی GPU…",
                        "حالت GPU checkpoint ندارد؛ پیشرفت ذخیره نمی‌شود و نتیجه‌ی ناقصی نوشته نمی‌شود.")
            if snap["phase"] == "final":
                return ("در حال توقف مرحله‌ی نهایی…",
                        "استخراج متوقف و checkpoint اصلی حفظ می‌شود؛ با شروع دوباره، مرحله‌ی نهایی از نو اجرا می‌شود.")
            return ("در حال توقف و ذخیره‌ی پیشرفت…",
                    "checkpoint تا آخرین بلوک کامل نوشته می‌شود؛ چند لحظه شکیبا باشید.")
        if state == "saving":
            return ("ذخیره‌ی خروجی میانی",
                    "استخراج ارقام تأییدشده از checkpoint و نوشتن اتمی فایل خروجی…")
        if state == "done":
            return ("محاسبه با موفقیت کامل شد",
                    f"{ac.fa_num(digits)} رقم تأییدشده در {ac.fmt_time(snap['active'])} محاسبه و ذخیره شد. "
                    "فایل خروجی و متادیتای SHA-256 آماده‌اند.")
        if state == "error":
            return "خطا در اجرای محاسبه", (snap["error"] or "خطای نامشخص")
        # idle
        if self._selected_backend() == "gpu":
            if not self._planned_ok:
                return "آماده برای شروع", self._planned_error or "ورودی هدف نامعتبر است."
            if self._planned_unlimited:
                return ("آماده برای شروع",
                        "حالت نامحدود در GPU پشتیبانی نمی‌شود؛ یک تعداد ارقام مشخص وارد کنید.")
            return ("آماده برای شروع",
                    f"هدف: {ac.fa_num(self._planned_target)} رقم • موتور GPU بدون checkpoint و "
                    "توقف موقت است؛ نتیجه در پایان ذخیره می‌شود.")
        if digits > 0 or snap["active"] > 0:
            return ("متوقف شد — آماده‌ی ادامه",
                    "پیشرفت در checkpoint ذخیره شده است؛ با «شروع محاسبه» برای همین هدف، کار از همان نقطه ادامه می‌یابد.")
        if not self._planned_ok:
            return "آماده برای شروع", self._planned_error or "ورودی هدف نامعتبر است."
        if self._planned_unlimited:
            return ("آماده برای شروع",
                    "حالت نامحدود فعال است؛ محاسبه تا زدن دکمه‌ی «توقف و ذخیره» ادامه می‌یابد.")
        return ("آماده برای شروع",
                f"هدف: {ac.fa_num(self._planned_target)} رقم • برای شروع «شروع محاسبه» را بزنید.")

    @staticmethod
    def _timeline_index(stage):
        if stage in ("sqrt", "div", "decimal"):
            return 2
        if stage == "write":
            return 3
        return 1

    @staticmethod
    def _set_text(label, text):
        """Update a QLabel only when the text actually changed (avoids relayout churn)."""
        text = str(text)
        if label.text() != text:
            label.setText(text)

    def _refresh_ring(self, snap, state, stage, target):
        if snap["backend"] == "gpu" and state in ("running", "stopping"):
            gstage = stage or "split"
            cap = "در حال توقف" if state == "stopping" else STAGE_SHORT.get(gstage, "پیشرفت")
            self.ring.set_state(snap["progress"] or 0.0, center_text=None, caption=cap,
                                indeterminate=False, busy=False)
            return
        if state == "finalizing" or (state == "stopping" and snap["phase"] == "final"):
            self.ring.set_state(
                snap["progress"] or 0.0,
                center_text="توقف" if state == "stopping" else "نهایی",
                caption=STAGE_SHORT.get(stage or "fold", "مرحله‌ی نهایی"),
                indeterminate=True, busy=(state == "finalizing"))
            return
        if state == "saving":
            self.ring.set_state(0.0, center_text="ذخیره", caption="خروجی میانی",
                                indeterminate=True, busy=True)
            return
        if target is None and not self._planned_unlimited and state in ("idle", "error"):
            # Invalid / empty target typed by the user while no run is active.
            cap = "خطا" if state == "error" else ("آماده برای شروع" if self._planned_ok
                                                   else "هدف نامعتبر")
            self.ring.set_state(0.0, center_text="—", caption=cap,
                                indeterminate=False, busy=False)
            return
        if target is None and state != "done":
            caps = {"running": "تا توقف", "pausing": "در حال توقف", "stopping": "در حال توقف",
                    "paused": "متوقف موقت", "error": "خطا"}
            cap = caps.get(state)
            if cap is None:
                cap = "آماده برای شروع" if snap["digits"] == 0 else "آماده برای ادامه"
            self.ring.set_state(0.0, center_text="∞", caption=cap,
                                indeterminate=True, busy=(state == "running"))
            return
        if target is None:
            self.ring.set_state(1.0, center_text=None, caption="پیشرفت کل",
                                indeterminate=False, busy=False)
            return
        caps = {"paused": "متوقف موقت", "pausing": "در حال توقف", "stopping": "در حال توقف",
                "error": "خطا"}
        if state == "idle" and snap["digits"] > 0:
            cap = "آماده برای ادامه"
        else:
            cap = caps.get(state, "آماده برای شروع" if (state == "idle" and snap["digits"] == 0)
                           else "پیشرفت کل")
        self.ring.set_state(snap["progress"] or 0.0, center_text=None, caption=cap,
                            indeterminate=False, busy=False)

    def _refresh_timeline(self, snap, state, stage):
        if state == "saving":
            active_tl, tone = 2, "normal"
        elif state in ("idle",):
            active_tl, tone = -1, "normal"
        elif state == "done":
            active_tl, tone = 4, "normal"
        elif state == "error":
            active_tl = self._timeline_index(stage) if snap["phase"] == "final" else 0
            tone = "error"
        elif snap["backend"] == "gpu" and state in ("running", "stopping"):
            active_tl = self._timeline_index(stage) if stage else 0
            tone = "paused" if state == "stopping" else "normal"
        elif state == "finalizing" or snap["phase"] == "final":
            active_tl = self._timeline_index(stage)
            tone = "paused" if state in ("paused", "stopping") else "normal"
        else:
            active_tl = 0
            tone = "paused" if state in ("pausing", "paused", "stopping") else "normal"
        self.timeline.set_state(active_tl, tone)

    def _refresh_metrics(self, snap, state, target):
        digits = snap["digits"]
        gpu_run = snap["backend"] == "gpu" and state in ("running", "stopping")
        if state == "saving":
            self.m_digits.set_value("—", "در حال استخراج از checkpoint")
        elif gpu_run:
            sub = (f"هدف {ac.fa_num(target)} رقم • تأیید در پایان" if target
                   else "بدون شمارش تدریجی")
            self.m_digits.set_value("—", sub)
        else:
            if target:
                sub = f"از {ac.fa_num(target)} رقم"
            elif self._planned_unlimited:
                sub = "بدون سقف (نامحدود)"
            elif state == "idle" and not self._planned_ok and digits == 0:
                sub = "هدف نامعتبر است"
            else:
                sub = "بدون سقف"
            self.m_digits.set_value(ac.fa_num(digits), sub)

        speed = snap["speed"]
        if gpu_run:
            self.m_speed.set_value("—", "حالت GPU: فقط FFT/CUDA")
        elif speed >= 1:
            speed_txt = ac.fa_num(round(speed))
        elif speed > 0:
            speed_txt = ac.fa_decimal(speed, 1)
        else:
            speed_txt = "۰"
        if not gpu_run:
            self.m_speed.set_value(speed_txt, "رقم بر ثانیه")
        self.m_elapsed.set_value(ac.fmt_time(snap["active"]), "زمان فعال بدون توقف")

        eta = snap["eta"]
        if state == "paused":
            eta_txt, eta_sub = "متوقف", "زمان‌سنج متوقف است"
        elif state == "pausing":
            eta_txt, eta_sub = "—", "در حال توقف موقت"
        elif state == "stopping":
            eta_txt, eta_sub = "—", ("توقف محاسبه‌ی GPU" if snap["backend"] == "gpu"
                                     else "ذخیره‌ی checkpoint / توقف")
        elif state == "saving":
            eta_txt, eta_sub = "—", "استخراج خروجی میانی"
        elif state == "finalizing":
            eta_txt, eta_sub = ac.fmt_eta(eta), "تخمین (شامل مرحله‌ی نهایی)"
        elif state == "done":
            eta_txt, eta_sub = "پایان", "محاسبه کامل شد"
        elif state == "error":
            eta_txt, eta_sub = "—", "اجرای محاسبه متوقف شد"
        elif state == "idle":
            eta_txt = "—"
            if self._planned_unlimited and target is None:
                eta_sub = "حالت نامحدود (تا توقف)"
            else:
                eta_sub = "برای ادامه از checkpoint" if digits > 0 else "پس از شروع تخمین زده می‌شود"
        elif target is None:
            eta_txt, eta_sub = "—", "حالت نامحدود (تا توقف)"
        else:
            eta_txt, eta_sub = ac.fmt_eta(eta), "تخمین زنده"
        self.m_eta.set_value(eta_txt, eta_sub)

    def _refresh_view(self):
        if not hasattr(self, "pill_status"):
            return
        snap = self.controller.snapshot()
        self._snap = snap
        state = snap["state"]
        stage = snap["stage"]
        target = snap["target"]
        alive = self._alive()
        closing = self._closing

        self.pill_status.set_state(state)
        editable = state not in ACTIVE_STATES and not alive and not closing
        self._inputs_locked = not editable
        gpu_sel = self._selected_backend() == "gpu"
        unlimited = self.sw_unlimited.isChecked()
        self.combo_backend.setEnabled(editable)
        self.edit_target.setEnabled(editable and not unlimited)
        for btn in self._preset_buttons.values():
            btn.setEnabled(editable and not unlimited)
        self.sw_unlimited.setEnabled(editable and not gpu_sel)
        self.combo_workers.setEnabled(editable and not gpu_sel)
        self.edit_mem.setEnabled(editable and not gpu_sel)
        self.edit_out.setEnabled(editable)
        self.btn_browse.setEnabled(editable)

        headline, subline = self._hero_texts(snap)
        self._set_text(self.lbl_headline, headline)
        self._set_text(self.lbl_subline, subline)
        self._refresh_ring(snap, state, stage, target)
        self._refresh_timeline(snap, state, stage)
        self._refresh_metrics(snap, state, target)

        resumed_visible = bool(self.controller.resumed) and state in (
            "running", "pausing", "paused", "finalizing", "stopping")
        if resumed_visible != self._resume_visible:
            self._resume_visible = resumed_visible
            self.lbl_resume_chip.setVisible(resumed_visible)

        start_ok = state in ("idle", "done", "error") and not alive and not closing
        self._set_btn(self.btn_start, "  شروع محاسبه", "play", "#041323", start_ok,
                      "شروع یا ادامه‌ی محاسبه برای هدف انتخاب‌شده")
        if gpu_sel:
            self._set_btn(self.btn_pause, "توقف موقت", "pause", "#5b6b90", False,
                          "توقف موقت در حالت GPU پشتیبانی نمی‌شود؛ از «توقف» استفاده کنید.")
        elif state == "running":
            self._set_btn(self.btn_pause, "توقف موقت", "pause", T.CYAN_SOFT, True,
                          "توقف موقت پس از پایان بلوک جاری و ذخیره‌ی checkpoint")
        elif state == "pausing":
            self._set_btn(self.btn_pause, "در حال توقف…", "pause", T.AMBER, False,
                          "در انتظار پایان بلوک جاری")
        elif state == "paused":
            self._set_btn(self.btn_pause, "  ادامه‌ی محاسبه", "play", "#6ee7b7", True,
                          "ادامه‌ی محاسبه از checkpoint")
        else:
            tip = ("توقف موقت در مرحله‌ی نهایی ممکن نیست؛ از «توقف و ذخیره» استفاده کنید."
                   if state == "finalizing" else "در حالت فعلی قابل استفاده نیست")
            self._set_btn(self.btn_pause, "توقف موقت", "pause", "#5b6b90",
                          False, tip)
        if state == "stopping":
            self._set_btn(self.btn_stop, "در حال توقف…", "stop", "#fda4af", False,
                          "در حال متوقف کردن پردازش GPU" if gpu_sel
                          else "در حال ذخیره‌ی checkpoint و پایان پردازش")
        elif gpu_sel:
            stop_ok = state in ("running",) and alive and not closing
            self._set_btn(self.btn_stop, "توقف محاسبه", "stop", "#fecdd6", stop_ok,
                          "توقف کامل محاسبه‌ی GPU (بدون ذخیره‌ی پیشرفت)")
        else:
            stop_ok = state in ("running", "pausing", "paused", "finalizing") and alive and not closing
            self._set_btn(self.btn_stop, "توقف و ذخیره", "stop", "#fecdd6", stop_ok,
                          "توقف محاسبه و ذخیره‌ی پیشرفت در checkpoint")
        if gpu_sel:
            self._set_btn(self.btn_save, "  ذخیره‌ی خروجی میانی", "save", T.CYAN_SOFT, False,
                          "ذخیره‌ی خروجی میانی در حالت GPU پشتیبانی نمی‌شود؛ "
                          "نتیجه فقط در پایان محاسبه ذخیره می‌شود.")
        else:
            save_ok = ((state in ("idle", "done", "error") and not alive and not closing)
                       or (state in ("running", "paused") and alive and not closing))
            save_tip = ("استخراج ارقام تأییدشده از checkpoint و ذخیره در فایل انتخاب‌شده")
            if state == "paused":
                save_tip += "؛ در حالت توقف موقت نیز ممکن است"
            self._set_btn(self.btn_save, "  ذخیره‌ی خروجی میانی", "save", T.CYAN_SOFT, save_ok, save_tip)
        open_ok = bool(self._last_output and os.path.exists(self._last_output))
        self._set_btn(self.btn_open_dir, " پوشه‌ی خروجی", "folder", T.CYAN_SOFT, open_ok,
                      "نمایش پوشه‌ی فایل خروجی در پنجره‌ی ویندوز")

        # system resources
        total_ram = float(self._hw.get("ram_total_gb") or 0.0)
        if total_ram <= 0:
            total_ram = psutil.virtual_memory().total / 2**30
        cpu = max(0.0, min(100.0, float(self._cpu or 0.0)))
        self._set_text(self.lbl_cpu_value, f"{ac.fa_num(round(cpu))}٪")
        self.bar_cpu.set_value(cpu / 100.0)
        rss_gb = self._rss_bytes / 2**30
        self._set_text(self.lbl_ram_value,
                       f"{ac.fa_decimal(rss_gb, 2)} از {ac.fa_decimal(total_ram, 1)} گیگ")
        self.bar_ram.set_value(min(1.0, rss_gb / total_ram) if total_ram > 0 else 0.0)


# ---------------------------------------------------------------------- entry point
CLOSE_TIMEOUT = 15.0
SELFTEST_PREFIX = "3.14159265358979323846264338327950288419716939937510"


def _say(text):
    """best-effort stdout print (a --windowed PyInstaller build has no console)."""
    try:
        print(text, flush=True)
    except Exception:
        pass


def _run_selftest(win, app, digits, out_dir, backend="cpu"):
    """Headless end-to-end check: start a real run through the GUI and verify the output.

    Used by `PiCalculator.exe --self-test [digits]` to prove that the frozen build can
    spawn its worker + final-phase child, compute, write and clean up correctly, and
    by `--self-test-gpu [digits]` to verify the CUDA/CuPy engine the same way.
    Returns a process exit code (0 on success).
    """
    import hashlib
    import json as _json

    out_path = os.path.join(out_dir, f"pi_{digits}.txt")
    win.sw_unlimited.setChecked(False)
    bidx = win.combo_backend.findData("gpu" if backend == "gpu" else "cpu")
    win.combo_backend.setCurrentIndex(bidx if bidx >= 0 else 0)
    win.edit_target.setText(ac.fa_num(digits))
    win.edit_mem.setText("0")
    if backend != "gpu":
        idx = win.combo_workers.findData(1)
        win.combo_workers.setCurrentIndex(idx if idx >= 0 else 0)
    win.edit_out.setText(out_path)
    win._out_auto = False
    state = {"finished": False, "code": 1}
    t0 = time.monotonic()

    def finish(code, msg):
        if state["finished"]:
            return
        state["finished"] = True
        state["code"] = code
        _say(("SELF-TEST OK: " if code == 0 else "SELF-TEST FAILED: ") + msg)
        win._allow_close = True
        win.close()

    def check():
        st = win.controller.state
        if st == "done" and win._proc is None:
            try:
                raw = open(out_path, encoding="ascii").read()
                meta = _json.load(open(out_path + ".meta.json", encoding="utf-8"))
                sha = hashlib.sha256(raw.encode("ascii")).hexdigest()
                problems = []
                if len(raw) != digits + 2:
                    problems.append(f"length {len(raw)} != {digits + 2}")
                if not raw.startswith(SELFTEST_PREFIX):
                    problems.append("first 50 decimals of pi are wrong")
                if meta.get("digits_saved") != digits:
                    problems.append("meta digits_saved mismatch")
                if meta.get("sha256") != sha or not meta.get("certified"):
                    problems.append("meta sha256/certified mismatch")
                if backend == "gpu" and meta.get("backend") != "gpu":
                    problems.append("meta backend is not gpu")
                ck = pi_checkpoint.path_for(APP_DIR, digits)
                if os.path.exists(ck):
                    problems.append("checkpoint was not removed")
                if any(".tmp-" in f for f in os.listdir(out_dir)):
                    problems.append("temporary files left behind")
                if problems:
                    finish(1, "; ".join(problems))
                else:
                    finish(0, f"{digits} digits ({backend}) in {time.monotonic() - t0:.2f}s, "
                               f"sha256={sha[:12]}…")
            except Exception as e:                  # noqa: BLE001
                finish(1, f"verification error: {e!r}")
        elif st == "error":
            finish(1, str(win.controller.error))

    timer = QTimer(win)
    timer.timeout.connect(check)
    timer.start(100)
    QTimer.singleShot(300_000 if backend == "gpu" else 120_000, lambda: finish(1, "timeout"))
    win._poll_timer.start()                 # hardware service is off in headless mode
    win._ui_timer.start()
    win._start()
    if win.controller.state not in ("running", "finalizing"):
        QTimer.singleShot(0, lambda: finish(1, "run did not start: "
                                                + (win.controller.error or "invalid input/preflight")))
    app.exec()
    return state["code"]


def main(argv=None):
    mp.freeze_support()
    argv = list(sys.argv if argv is None else argv)
    smoke = "--smoke-test" in argv
    if smoke:
        argv = [a for a in argv if a != "--smoke-test"]
    selftest = None
    selftest_backend = "cpu"
    if "--self-test" in argv:
        i = argv.index("--self-test")
        argv.pop(i)
        selftest = 5000
        if i < len(argv) and argv[i].isdigit():
            selftest = max(100, min(int(argv.pop(i)), 200_000))
    if "--self-test-gpu" in argv:
        i = argv.index("--self-test-gpu")
        argv.pop(i)
        selftest_backend = "gpu"
        selftest = 100_000
        if i < len(argv) and argv[i].isdigit():
            selftest = max(100, min(int(argv.pop(i)), 2_000_000))
    headless = smoke or selftest is not None
    if headless:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        smoke = smoke and selftest is None
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PiStudio.PiCalculator.3")
        except Exception:
            pass
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(SETTINGS_ORG)
    app.setApplicationDisplayName("Pi Studio — استودیوی محاسبه‌ی π")
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    family = T.load_fonts()
    T.apply_theme(app, family)
    global APP_DIR, LEGACY_CKPT
    selftest_dir = None
    if selftest is not None:
        import tempfile
        selftest_dir = tempfile.mkdtemp(prefix="pi_selftest_")
        APP_DIR = selftest_dir
        LEGACY_CKPT = os.path.join(selftest_dir, "progress.ckpt")
    win = PiStudioWindow(persist=not headless, auto_services=not headless)
    win.show()
    if smoke:
        QTimer.singleShot(700, win.close)
    elif selftest is not None:
        rc = _run_selftest(win, app, selftest, selftest_dir, selftest_backend)
        shutil.rmtree(selftest_dir, ignore_errors=True)
        return rc
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())



