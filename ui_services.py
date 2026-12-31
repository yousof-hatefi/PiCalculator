"""Background services for the UI: asynchronous hardware/GPU polling, GPU
backend probing and process RSS."""
import multiprocessing as mp
import os
import platform
import sys
import threading
import time

import psutil
from PySide6.QtCore import QObject, Signal

import hardware

FROZEN_GPU_ERROR = ("نسخه‌ی بسته‌بندی‌شده‌ی exe کتابخانه‌های CUDA/CuPy را همراه ندارد؛ "
                    "برای حالت GPU برنامه را از سورس با requirements-gpu.txt اجرا کنید.")


def frozen_gpu_error():
    """Result dict returned when the frozen exe cannot run the GPU backend."""
    return {"ok": False, "frozen": True, "info": None, "error": FROZEN_GPU_ERROR}


def empty_hw():
    return {
        "os": "", "arch": "", "cpu": "", "cores_physical": 0, "cores_logical": 0,
        "mhz": 0, "ram_total_gb": psutil.virtual_memory().total / 2**30,
        "cpu_flags": [], "gpu": None,
    }


def fallback_hw():
    """Cheap synchronous fallback used only if hardware.detect() itself fails."""
    info = empty_hw()
    try:
        info["os"] = f"{platform.system()} {platform.release()}"
        info["arch"] = platform.machine()
        info["cpu"] = platform.processor() or platform.machine()
        info["cores_physical"] = psutil.cpu_count(logical=False) or 1
        info["cores_logical"] = psutil.cpu_count(logical=True) or 1
        freq = psutil.cpu_freq()
        info["mhz"] = int(freq.max or freq.current) if freq else 0
    except Exception:
        pass
    return info


class HardwareService(QObject):
    """Runs hardware.detect() once and periodically refreshes GPU stats off the UI thread.

    Emitting Qt signals from the worker thread is safe: Qt queues them onto the
    receiver's (main) thread, so painting never waits for nvidia-smi.
    """

    detected = Signal(dict)
    gpu_updated = Signal(object)

    def __init__(self, refresh_seconds=2.5, parent=None):
        super().__init__(parent)
        self._refresh = float(refresh_seconds)
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="pi-hardware", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _safe_emit(self, signal, payload):
        try:
            signal.emit(payload)
        except RuntimeError:
            pass          # window/QObject already destroyed during shutdown

    def _run(self):
        try:
            info = hardware.detect()
        except Exception:
            info = fallback_hw()
        if self._stop.is_set():
            return
        self._safe_emit(self.detected, info)
        gpu = info.get("gpu") if isinstance(info, dict) else None
        while gpu and not self._stop.wait(self._refresh):
            try:
                g = hardware._gpu()
            except Exception:
                g = None
            if self._stop.is_set():
                break
            self._safe_emit(self.gpu_updated, g)
            if g is None:
                gpu = None


def _probe_gpu_child(conn):
    """Child-process entry: import CuPy, create the CUDA context, report availability."""
    try:
        import pi_gpu
        ok, info = pi_gpu.availability()
        if ok:
            conn.send({"ok": True, "frozen": False, "info": info, "error": ""})
        else:
            conn.send({"ok": False, "frozen": False, "info": None,
                       "error": str(info.get("error") or "CUDA/CuPy در دسترس نیست")})
    except BaseException as exc:                # noqa: BLE001
        try:
            conn.send({"ok": False, "frozen": False, "info": None, "error": str(exc)})
        except Exception:                       # noqa: BLE001
            pass
    finally:
        try:
            conn.close()
        except Exception:                       # noqa: BLE001
            pass


def probe_gpu_backend(timeout=30.0, stop_event=None):
    """Probe CUDA/CuPy availability without loading CUDA into the GUI process.

    The probe runs in a short-lived spawned child (CuPy, cuFFT and the CUDA
    context would otherwise stay resident in the window process).  Returns
    {"ok": bool, "frozen": bool, "info": dict|None, "error": str}.

    The child is always reaped and both pipe ends are closed on every path
    (valid result, timeout, cancellation, spawn error, exception).  The wait is
    sliced so a caller-supplied ``stop_event`` can cancel promptly.
    """
    if getattr(sys, "frozen", False):
        return frozen_gpu_error()
    recv = send = proc = None
    started = False
    try:
        ctx = mp.get_context("spawn")
        recv, send = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_probe_gpu_child, args=(send,), name="pi-gpu-probe",
                           daemon=True)
        proc.start()
        started = True
        send.close()
        send = None
        res = None
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if recv.poll(min(0.1, remaining)):
                try:
                    res = recv.recv()
                except EOFError:
                    res = None
                break
        if not isinstance(res, dict):
            cancelled = stop_event is not None and stop_event.is_set()
            return {"ok": False, "frozen": False, "info": None,
                    "error": ("بررسی موتور GPU لغو شد." if cancelled else
                              "بررسی موتور GPU ناموفق بود یا زمان آن تمام شد.")}
        return res
    except Exception as exc:                    # noqa: BLE001
        return {"ok": False, "frozen": False, "info": None, "error": str(exc)}
    finally:
        for conn in (recv, send):
            if conn is not None:
                try:
                    conn.close()
                except Exception:               # noqa: BLE001
                    pass
        if started and proc is not None:
            try:
                proc.terminate()
            except Exception:                   # noqa: BLE001
                pass
            try:
                proc.join(2)
            except Exception:                   # noqa: BLE001
                pass
            try:
                if proc.is_alive():
                    proc.kill()
                    proc.join(2)
            except Exception:                   # noqa: BLE001
                pass


class GpuProbeService(QObject):
    """Runs probe_gpu_backend() on a daemon thread and emits the result dict."""

    probed = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._thread = None
        self._started = False
        self._stop_event = None

    def start(self):
        if self._started:
            return
        self._started = True
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pi-gpu-probe", daemon=True)
        self._thread.start()

    def stop(self):
        ev = self._stop_event
        if ev is not None:
            ev.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=5.0)

    def _run(self):
        try:
            res = probe_gpu_backend(stop_event=self._stop_event)
        except Exception as exc:                    # noqa: BLE001
            res = {"ok": False, "frozen": False, "info": None, "error": str(exc)}
        if not isinstance(res, dict):
            res = {"ok": False, "frozen": False, "info": None,
                   "error": "پاسخ نامعتبر از بررسی GPU"}
        if self._stop_event is not None and self._stop_event.is_set():
            return                                  # shutting down: do not emit
        try:
            self.probed.emit(res)
        except RuntimeError:
            pass                                    # window/QObject already destroyed


def process_tree_rss():
    """Resident memory of this GUI process plus all worker children (bytes)."""
    try:
        root = psutil.Process(os.getpid())
        total = root.memory_info().rss
        for child in root.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return total
    except Exception:
        return 0
