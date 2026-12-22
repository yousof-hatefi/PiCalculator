"""تشخیص سخت‌افزار: CPU، RAM، GPU (NVIDIA) و سیستم‌عامل."""
import platform
import shutil
import subprocess

import psutil

GPU_QUERY_ARGS = ["--query-gpu=name,memory.total,memory.used,utilization.gpu",
                  "--format=csv,noheader,nounits"]


def _cpu_name():
    try:
        if platform.system() == "Windows":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "نامشخص"


def _cpu_flags():
    try:
        import cpuinfo  # اختیاری: pip install py-cpuinfo
        flags = set(cpuinfo.get_cpu_info().get("flags", []))
        wanted = ["sse4_2", "avx", "avx2", "fma", "avx512f", "bmi2", "adx"]
        return [w.upper() for w in wanted if w in flags]
    except Exception:
        return []


def gpu_executable():
    """Return the full path of nvidia-smi, or None."""
    return shutil.which("nvidia-smi")


def parse_gpu_output(text):
    """Parse nvidia-smi CSV output into the dict used by the GUI (or None)."""
    try:
        out = (text or "").strip()
        if not out:
            return None
        name, total, used, util = [x.strip() for x in out.splitlines()[0].split(",")]
        return {"name": name, "vram_total_mb": int(total), "vram_used_mb": int(used),
                "util": int(util)}
    except Exception:
        return None


def _gpu():
    exe = gpu_executable()
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe] + GPU_QUERY_ARGS,
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return parse_gpu_output(out)
    except Exception:
        return None


def detect():
    freq = psutil.cpu_freq()
    vm = psutil.virtual_memory()
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "arch": platform.machine(),
        "cpu": _cpu_name(),
        "cores_physical": psutil.cpu_count(logical=False) or 1,
        "cores_logical": psutil.cpu_count(logical=True) or 1,
        "mhz": int(freq.max or freq.current) if freq else 0,
        "ram_total_gb": vm.total / 2**30,
        "cpu_flags": _cpu_flags(),
        "gpu": _gpu(),
    }
