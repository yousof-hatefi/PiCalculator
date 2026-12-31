"""Pure-Python UI logic: number parsing, formatting and the application state machine.

Keeping this module free of Qt makes the tricky parts (Persian digit input, ETA
countdown, state transitions, preflight checks) unit-testable without a display
server.
"""
import math
import re
import time

MAX_TARGET = 10**12 - 1
_FA_TO_EN = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_EN_TO_FA = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
_SEPARATORS = (",", "٬", "،", "_", " ", "\u00a0", "\u202f", "\t", "\u200c", "\u200e", "\u200f")


def to_fa_digits(text):
    """Convert ASCII digits in *text* to Persian digits (other characters untouched)."""
    return str(text).translate(_EN_TO_FA)


def fa_num(value):
    """Format an integer with Persian digits and the Arabic thousands separator."""
    return to_fa_digits(f"{int(value):,}".replace(",", "٬"))


def fa_decimal(value, digits=1):
    """Format a non-negative float with Persian digits and the Persian decimal mark."""
    return to_fa_digits(f"{float(value):.{int(digits)}f}").replace(".", "٫")


def fa_percent(frac):
    """Format a 0..1 fraction as a Persian percentage, e.g. 42% -> '۴۲٪'."""
    try:
        p = max(0.0, min(100.0, float(frac) * 100.0))
    except (TypeError, ValueError):
        p = 0.0
    return to_fa_digits(f"{p:.0f}") + "٪"


def normalize_digits(text):
    """Return an ASCII-only digit string from Persian/Arabic digits and separators."""
    s = str(text).translate(_FA_TO_EN)
    for ch in _SEPARATORS:
        s = s.replace(ch, "")
    return s


def parse_digits(text):
    """Parse a positive decimal count written with Persian or ASCII digits/separators.

    Raises ValueError with a user-presentable (Persian) message on invalid input.
    """
    s = normalize_digits(text)
    # isdecimal() accepts every Unicode decimal digit int() can parse (e.g. fullwidth
    # or Devanagari) but rejects superscripts/circled digits that isdigit() lets through.
    if not s or not s.isdecimal():
        raise ValueError("تعداد ارقام باید یک عدد صحیح مثبت باشد.")
    s = s.lstrip("0") or "0"            # leading zeros do not make the value too large
    if len(s) > 13:
        raise ValueError("تعداد ارقام بیش از حد بزرگ است.")
    try:
        value = int(s)
    except ValueError as exc:                   # defensive: no int()-able decimals remain
        raise ValueError("تعداد ارقام باید یک عدد صحیح مثبت باشد.") from exc
    if value < 1:
        raise ValueError("تعداد ارقام باید حداقل ۱ باشد.")
    if value > MAX_TARGET:
        raise ValueError("حداکثر تعداد ارقام پشتیبانی‌شده ۹۹۹٬۹۹۹٬۹۹۹٬۹۹۹ است.")
    return value


def parse_memory_gb(text):
    """Parse a non-negative memory limit in GB, accepting Persian digits and 2٫5/2.5."""
    raw = str(text).translate(_FA_TO_EN).strip()
    for ch in (" ", "\u00a0", "\u202f", "\t", "\u200c", "\u200e", "\u200f", "٬", "،"):
        raw = raw.replace(ch, "")
    if not raw:
        return 0.0
    raw = raw.replace("٫", ".")
    if "," in raw:
        if "." in raw:
            raw = raw.replace(",", "")          # 1,234.5 -> 1234.5
        elif raw.count(",") == 1:
            raw = raw.replace(",", ".")         # Persian decimal comma 2,5 -> 2.5
        else:
            raise ValueError("سقف RAM باید یک عدد معتبر باشد.")
    if not re.fullmatch(r"\d+(\.\d+)?", raw):
        raise ValueError("سقف RAM باید یک عدد معتبر باشد.")
    value = float(raw)
    if not math.isfinite(value) or value < 0 or value > 1_000_000:
        raise ValueError("سقف RAM باید عددی بین ۰ تا ۱٬۰۰۰٬۰۰۰ باشد.")
    return value


def fmt_time(sec):
    """Format seconds as HH:MM:SS with Persian digits; None -> em dash."""
    if sec is None:
        return "—"
    try:
        s = max(0, int(sec))
    except (TypeError, ValueError):
        return "—"
    return to_fa_digits(f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}")


def fmt_eta(sec):
    """Human-friendly remaining time for display (Persian digits)."""
    if sec is None:
        return "—"
    try:
        s = max(0, int(round(float(sec))))
    except (TypeError, ValueError):
        return "—"
    if s < 60:
        return f"{to_fa_digits(s)} ثانیه"
    h, m, s2 = s // 3600, s % 3600 // 60, s % 60
    if h:
        return f"{to_fa_digits(h)} ساعت و {to_fa_digits(m)} دقیقه"
    return f"{to_fa_digits(m)} دقیقه و {to_fa_digits(s2)} ثانیه"


def preflight_run(target, mem_gb=0.0, available_ram_gb=None, total_ram_gb=None,
                  free_disk_gb=None, backend="cpu", vram_total_gb=None,
                  existing_output_bytes=None):
    """Return a list of (level, message) preflight findings for a run.

    level is 'error' (do not start) or 'warn' (ask the user to confirm).
    Estimates come from pi_engine (CPU) or pi_gpu (GPU) so the UI and engines
    share one cost model.  ``existing_output_bytes`` is the size of output files
    already at the destination, kept intact until the atomic commit.
    """
    issues = []
    if target is None:
        return issues
    is_gpu = backend == "gpu"
    old = 0 if existing_output_bytes is None else max(0, int(existing_output_bytes))
    if is_gpu:
        import pi_gpu
        est = pi_gpu.estimate_resources(target, existing_bytes=old)
    else:
        import pi_engine
        est = pi_engine.estimate_resources(target, existing_bytes=old)
    if not est:
        return issues
    ram, disk = est["ram_gb"], est["disk_gb"]
    vram = est.get("vram_gb", 0.0)
    if free_disk_gb is not None and disk > free_disk_gb:
        issues.append(("error", "فضای دیسک کافی نیست: حدود "
                       f"{fa_decimal(disk, 2)} گیگابایت لازم است، اما فقط "
                       f"{fa_decimal(max(0.0, free_disk_gb), 2)} گیگابایت آزاد است."))
    if total_ram_gb is not None and ram > total_ram_gb:
        issues.append(("error", "برآورد حافظه‌ی لازم (حدود "
                       f"{fa_decimal(ram, 2)} گیگابایت) از RAM کل دستگاه "
                       f"({fa_decimal(total_ram_gb, 2)} گیگابایت) بیشتر است؛ این هدف روی این "
                       "دستگاه قابل تکمیل نیست."))
    elif available_ram_gb is not None and ram > available_ram_gb * 0.95:
        issues.append(("warn", "برآورد حافظه‌ی لازم (حدود "
                       f"{fa_decimal(ram, 2)} گیگابایت) از RAM آزاد فعلی "
                       f"({fa_decimal(available_ram_gb, 2)} گیگابایت) بیشتر است؛ ممکن است "
                       "سیستم کند شود یا از حافظه‌ی مجازی استفاده کند."))
    if is_gpu:
        if vram_total_gb is not None and vram_total_gb > 0 and vram > vram_total_gb * 0.9:
            issues.append(("error", "برآورد حافظه‌ی کارت گرافیک لازم (حدود "
                           f"{fa_decimal(vram, 2)} گیگابایت) از VRAM کارت "
                           f"({fa_decimal(vram_total_gb, 2)} گیگابایت) بیشتر است؛ "
                           "این هدف در حالت GPU روی این کارت قابل اجرا نیست."))
    elif mem_gb and mem_gb > 0 and ram > mem_gb:
        issues.append(("warn", "سقف حافظه‌ی انتخابی ("
                       f"{fa_decimal(mem_gb, 2)} گیگابایت) از برآورد نیاز این هدف "
                       f"({fa_decimal(ram, 2)} گیگابایت) کمتر است؛ محاسبه به‌محض رسیدن به سقف "
                       "متوقف می‌شود و پیشرفت در checkpoint ذخیره می‌شود."))
    return issues


class AppController:
    """UI state machine driven by engine events (see pi_engine.worker)."""

    def __init__(self, clock=time.time):
        self.clock = clock
        self.target = None
        self.state = "idle"
        self.digits = 0
        self.active = 0.0
        self.eta = None
        self.eta_t = 0.0
        self.frac = None
        self.phase = "compute"
        self.stage = None
        self.actual_workers = None
        self.block_size = None
        self.resumed = False
        self.out_path = None
        self.stats = None
        self.error = None
        self.save_only = False
        self.backend = "cpu"
        self.work_frac = None

    # -- lifecycle ---------------------------------------------------------
    def begin(self, target, now=None, backend="cpu"):
        """Reset for a fresh run (target digits, or None for unlimited)."""
        self.target = target
        self.state = "running"
        self.digits = 0
        self.active = 0.0
        self.eta = None
        self.eta_t = self.clock() if now is None else now
        self.frac = None
        self.phase = "compute"
        self.stage = None
        self.actual_workers = None
        self.block_size = None
        self.resumed = False
        self.out_path = None
        self.stats = None
        self.error = None
        self.save_only = False
        self.backend = "gpu" if backend == "gpu" else "cpu"
        self.work_frac = None

    def begin_save_only(self, target, now=None):
        self.target = target
        self.state = "saving"
        self.save_only = True
        self.backend = "cpu"
        self.work_frac = None
        self.eta = None
        self.frac = None
        self.error = None

    def mark_reset(self):
        self.state = "idle"
        self.phase = "compute"
        self.stage = None
        self.eta = None
        self.frac = None

    def reset_preview(self, target=None):
        """Clear the dashboard when the user edits the target while no run is active."""
        self.target = target
        self.state = "idle"
        self.digits = 0
        self.active = 0.0
        self.eta = None
        self.frac = None
        self.phase = "compute"
        self.stage = None
        self.actual_workers = None
        self.block_size = None
        self.resumed = False
        self.out_path = None
        self.stats = None
        self.error = None
        self.save_only = False
        self.backend = "cpu"
        self.work_frac = None

    def mark_pause_requested(self):
        if self.state == "running":
            self.state = "pausing"

    def mark_resume_requested(self):
        if self.state in ("paused", "pausing", "running"):
            self.state = "running"

    def mark_stop_requested(self):
        if self.state in ("running", "pausing", "paused", "finalizing"):
            self.state = "stopping"

    # -- engine events -----------------------------------------------------
    def on_init(self, info):
        self.actual_workers = info.get("workers")
        self.block_size = info.get("block_size")
        self.resumed = bool(info.get("resumed"))
        if info.get("backend") in ("cpu", "gpu"):
            self.backend = info.get("backend")
        if info.get("k"):
            self.digits = 0   # actual certified digits arrive with the first progress event

    def on_progress(self, digits, active, state="running", now=None, frac=None):
        self.digits, self.active = int(digits), float(active)
        if frac is not None:
            try:
                self.work_frac = max(0.0, min(1.0, float(frac)))
            except (TypeError, ValueError):
                pass
        if state == "paused":
            if self.state in ("running", "pausing"):
                self.state = "paused"
        elif state == "running":
            # A block that finished right after PAUSE was clicked still reports
            # "running"; keep the pending "pausing" state so the UI does not flicker.
            if self.state in ("paused", "running"):
                self.state = "running"

    def on_eta(self, remaining, frac, phase="compute", now=None):
        self.eta = remaining
        self.frac = frac
        self.eta_t = self.clock() if now is None else now

    def on_phase(self, kind, remaining=None, now=None):
        if kind == "finalizing":
            self.state = "finalizing"
            self.phase = "final"
            self.stage = "fold"
            self.frac = None
            if remaining is not None:
                self.eta = remaining
                self.eta_t = self.clock() if now is None else now

    def on_stage(self, stage, remaining=None, now=None):
        self.stage = stage
        if remaining is not None:
            self.eta = remaining
            self.eta_t = self.clock() if now is None else now

    def on_saved(self, path, digits):
        self.digits = int(digits)
        if self.save_only:
            self.save_only = False
            self.state = "idle"
            self.eta = None

    def on_stopped(self, digits=0):
        self.state = "idle"
        self.phase = "compute"
        self.stage = None
        self.eta = None
        self.frac = None
        self.work_frac = None
        try:
            self.digits = max(self.digits, int(digits))
        except (TypeError, ValueError):
            pass

    def on_done(self, path, digits_count, active, stats=None, now=None):
        self.state = "done"
        self.phase = "final"
        self.stage = "write"
        self.digits = int(digits_count)
        self.active = float(active)
        self.eta = 0.0
        self.frac = 1.0
        self.work_frac = 1.0
        self.out_path = path
        self.stats = stats or {}
        self.save_only = False

    def on_error(self, message):
        self.state = "error"
        self.error = str(message)
        self.eta = None
        self.work_frac = None
        self.save_only = False

    # -- derived values ----------------------------------------------------
    def snapshot(self, now=None):
        now = self.clock() if now is None else now
        speed = self.digits / self.active if self.active and self.active > 0 else 0.0
        eta_rem = None
        if self.eta is not None and self.state in ("running", "pausing", "finalizing"):
            eta_rem = max(0.0, self.eta - (now - self.eta_t))
        progress = None
        if self.state == "done":
            progress = 1.0
        elif self.backend == "gpu" and self.digits == 0 and self.work_frac is not None:
            # GPU mode does not certify digits incrementally; use the engine's
            # calibrated work fraction (split / sqrt / div / decimal / write).
            progress = max(0.0, min(1.0, self.work_frac))
        elif self.target:
            progress = max(0.0, min(1.0, self.digits / self.target))
        return {
            "state": self.state, "phase": self.phase, "stage": self.stage,
            "digits": self.digits, "target": self.target, "active": self.active,
            "speed": speed, "eta": eta_rem, "progress": progress,
            "workers": self.actual_workers, "resumed": self.resumed,
            "out_path": self.out_path, "stats": self.stats, "error": self.error,
            "backend": self.backend, "work_frac": self.work_frac,
        }
