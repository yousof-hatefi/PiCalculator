"""Benchmark of the GPU backend (pi_gpu.py) through the real GPU worker process.

Mirrors benchmark_phase3.py: each run spawns the real worker (pi_gpu.worker) with
queue events, measures wall/active/compute/write time, samples the summed RSS of
the process tree, and verifies the written file (length, sha256 meta, exact
prefix against reference/pi_1000000.txt; full match when the target fits).

Usage (from the project root):
    python benchmarks/benchmark_gpu.py --digits 1000000 10000000 100000000 \
        --repeat 3 --repeat-last 1 --ref reference/pi_1000000.txt \
        --json docs/benchmark_gpu.json
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import psutil  # noqa: E402

import pi_gpu  # noqa: E402


class PeakRSS(threading.Thread):
    """Samples summed RSS of a process tree (worker + leaf pool)."""

    def __init__(self, pid, period=0.02):
        super().__init__(daemon=True)
        self.pid, self.period, self.peak, self._stop_evt = pid, period, 0, threading.Event()

    def run(self):
        try:
            root = psutil.Process(self.pid)
        except psutil.Error:
            return
        while not self._stop_evt.is_set():
            tot = 0
            try:
                for p in [root] + root.children(recursive=True):
                    try:
                        tot += p.memory_info().rss
                    except psutil.Error:
                        pass
            except psutil.Error:
                break
            self.peak = max(self.peak, tot)
            time.sleep(self.period)

    def stop(self):
        self._stop_evt.set()
        self.join()


def _gpu_used_mb():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        vals = [int(x.strip()) for x in out.stdout.splitlines() if x.strip().isdigit()]
        return sum(vals) if vals else None
    except Exception:                           # noqa: BLE001
        return None


class PeakVRAM(threading.Thread):
    """Samples total GPU memory used (delta over the pre-run baseline)."""

    def __init__(self, period=0.25):
        super().__init__(daemon=True)
        self.period, self.baseline, self.peak, self._stop_evt = period, None, None, threading.Event()

    def run(self):
        try:
            self.baseline = _gpu_used_mb()
        except Exception:                       # noqa: BLE001
            self.baseline = None
        while not self._stop_evt.is_set():
            cur = _gpu_used_mb()
            if cur is not None and self.baseline is not None:
                delta = max(0.0, float(cur - self.baseline))
                self.peak = delta if self.peak is None else max(self.peak, delta)
            self._stop_evt.wait(self.period)

    def stop(self):
        self._stop_evt.set()
        self.join()


def run_once(digits, outdir):
    out = os.path.join(outdir, f"pi_{digits}.txt")
    for f in (out, out + ".meta.json"):
        if os.path.exists(f):
            os.remove(f)
    cmd_q, evt_q = mp.Queue(), mp.Queue()
    meta = {"bench": True}
    proc = mp.Process(target=pi_gpu.worker,
                      args=(digits, None, out, cmd_q, evt_q, 1, False, meta))
    t0 = time.perf_counter()
    proc.start()
    mon = PeakRSS(proc.pid)
    mon.start()
    vram = PeakVRAM()
    vram.start()
    done, err, init = None, None, None
    stages, warnings, n_progress = [], [], 0
    fracs = []
    while True:
        try:
            msg = evt_q.get(timeout=0.2)
        except Exception:
            if not proc.is_alive():
                err = "process died without done/error event"
                break
            continue
        kind = msg[0]
        if kind == "init":
            init = msg[1]
        elif kind == "progress":
            n_progress += 1
            if len(msg) >= 5:
                fracs.append(msg[4])
        elif kind == "stage":
            stages.append(msg[1])
        elif kind == "warning":
            warnings.append(msg[1])
        elif kind == "done":
            done = msg
            break
        elif kind == "error":
            err = msg[1]
            break
    wall = time.perf_counter() - t0
    proc.join()
    mon.stop()
    vram.stop()
    active = done[3] if done else None
    stats = done[4] if done else {}
    return {
        "wall_s": wall,
        "active_s": active,
        "compute_s": stats.get("compute_s"),
        "write_s": stats.get("write_s"),
        "peak_rss_gb": mon.peak / 2**30,
        "peak_vram_gb": (vram.peak / 1024.0) if vram.peak is not None else None,
        "vram_baseline_mb": vram.baseline,
        "init": init,
        "stages": stages,
        "progress_events": n_progress,
        "frac_monotonic": all(b >= a - 1e-9 for a, b in zip(fracs, fracs[1:])),
        "warnings": warnings,
        "error": err,
        "out": out,
    }


def verify(out_path, digits, ref_text, full_ref, use_agm):
    with open(out_path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    res = {"bytes": len(raw), "sha256": sha, "length_ok": len(raw) == digits + 2}
    meta_path = out_path + ".meta.json"
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        res["meta_sha256_matches"] = meta.get("sha256") == sha
        res["meta_digits_saved"] = meta.get("digits_saved")
        res["meta_certified"] = meta.get("certified")
        res["meta_backend"] = meta.get("backend")
    else:
        res["meta_sha256_matches"] = False
        res["meta_backend"] = None
    got = raw.decode("ascii")
    if res["length_ok"] and got[:2] != "3.":
        res["length_ok"] = False
        res["reason"] = "missing decimal point"
    if res["length_ok"] and full_ref:
        res["full_reference"] = True
        res["prefix_ok"] = got == ref_text[: digits + 2]
        res["full_exact"] = res["prefix_ok"]
    elif res["length_ok"]:
        n = min(len(got), len(ref_text))
        res["full_reference"] = False
        res["prefix_ok"] = got[:n] == ref_text[:n]
        res["prefix_chars_checked"] = n
    else:
        res["prefix_ok"] = False
    if use_agm:
        from reference_agm import pi_digits_agm
        ref = pi_digits_agm(digits)
        res["agm_exact"] = got == ref[: digits + 2] if res["length_ok"] else False
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--digits", type=int, nargs="+", default=[1_000_000, 10_000_000, 100_000_000])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--repeat-last", type=int, default=1,
                    help="repeats for the largest target (or use --repeat for all)")
    ap.add_argument("--ref", default=os.path.join(ROOT, "reference", "pi_1000000.txt"))
    ap.add_argument("--agm", action="store_true", help="also verify with independent AGM (small targets)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-vram", action="store_true", help="skip nvidia-smi polling")
    a = ap.parse_args()

    ok, gpu_info = pi_gpu.availability()
    if not ok:
        print("GPU unavailable:", gpu_info.get("error"))
        sys.exit(2)
    cp = pi_gpu._load_cupy()
    if a.no_vram:
        PeakVRAM.run = lambda self: setattr(self, "baseline", None)  # noqa: ARG005

    with open(a.ref, encoding="ascii") as f:
        ref_text = f.read().strip()
    if not ref_text.startswith("3."):
        ref_text = "3." + ref_text

    import gmpy2
    hw = {"python": sys.version.split()[0], "platform": platform.platform(),
          "cpu_logical": psutil.cpu_count(True), "cpu_physical": psutil.cpu_count(False),
          "ram_gb": round(psutil.virtual_memory().total / 2**30, 2),
          "gmpy2": gmpy2.version(), "gmp": gmpy2.mp_version(),
          "gpu": gpu_info, "cupy": cp.__version__,
          "cuda_runtime": int(cp.cuda.runtime.runtimeGetVersion()),
          "engine": "gpu",
          "gpu_tuning": {"GPU_MIN_BYTES": pi_gpu.GPU_MIN_BYTES,
                         "UNBALANCED_MIN": pi_gpu.UNBALANCED_MIN,
                         "DEFAULT_LEAF_TERMS": pi_gpu.DEFAULT_LEAF_TERMS,
                         "max_fft_log2_default": pi_gpu.DEFAULT_MAX_FFT_LOG2}}
    print("hardware:", hw, flush=True)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for d in a.digits:
            repeat = a.repeat if d != a.digits[-1] else a.repeat_last
            runs = []
            for i in range(repeat):
                r = run_once(d, td)
                if not r["error"]:
                    r["verify"] = verify(r["out"], d, ref_text,
                                         full_ref=len(ref_text) >= d + 2,
                                         use_agm=a.agm and d <= 2_000_000)
                else:
                    r["verify"] = {"ok": False, "reason": r["error"]}
                runs.append(r)
                print(f"  run {d:,} #{i + 1}: wall={r['wall_s']:.2f}s "
                      f"active={r['active_s']} compute={r['compute_s']} "
                      f"write={r['write_s']} rss~{r['peak_rss_gb']:.2f}GB "
                      f"vram~{r['peak_vram_gb']}GB err={r['error']}", flush=True)
            walls = [r["wall_s"] for r in runs]
            inits = [r["init"] for r in runs if r["init"]]
            vs = [r["verify"] for r in runs]
            stats_med = {}
            for key in ("compute_s", "write_s"):
                vals = [r[key] for r in runs if isinstance(r[key], (int, float))]
                stats_med[key] = statistics.median(vals) if vals else None
            vram_vals = [r["peak_vram_gb"] for r in runs if r["peak_vram_gb"] is not None]
            row = {
                "digits": d,
                "backend": "gpu",
                "device": [x.get("device") for x in inits],
                "max_fft_log2": [x.get("max_fft_log2") for x in inits],
                "repeat": repeat,
                "wall_s": walls,
                "wall_median_s": statistics.median(walls),
                "wall_min_s": min(walls),
                "wall_max_s": max(walls),
                "active_median_s": statistics.median(
                    [r["active_s"] for r in runs if r["active_s"] is not None]),
                "compute_median_s": stats_med["compute_s"],
                "write_median_s": stats_med["write_s"],
                "peak_rss_gb": max(r["peak_rss_gb"] for r in runs),
                "peak_vram_gb": max(vram_vals) if vram_vals else None,
                "digits_per_s_median": d / statistics.median(walls),
                "all_ok": all(not r["error"] and v.get("length_ok") and v.get("prefix_ok")
                              and v.get("meta_sha256_matches") and v.get("meta_certified")
                              and v.get("meta_backend") == "gpu" for r, v in zip(runs, vs)),
                "full_reference": vs[0].get("full_reference", False),
                "agm_exact": vs[0].get("agm_exact"),
                "prefix_chars_checked": vs[0].get("prefix_chars_checked"),
                "verify": vs,
                "stages": runs[-1]["stages"],
                "progress_events": runs[-1]["progress_events"],
                "frac_monotonic": all(r["frac_monotonic"] for r in runs),
                "checkpoints_removed": True,          # GPU mode is stateless: never writes one
                "warnings": [w for r in runs for w in r["warnings"]],
            }
            rows.append(row)
            print(f"digits={d:>12,} device={row['device']} "
                  f"wall(median)={row['wall_median_s']:.3f}s "
                  f"[{row['wall_min_s']:.3f}-{row['wall_max_s']:.3f}] "
                  f"compute={stats_med['compute_s']}s+write={stats_med['write_s']}s "
                  f"rss~{row['peak_rss_gb']:.2f}GB vram~{row['peak_vram_gb']}GB "
                  f"ok={row['all_ok']} full_ref={row['full_reference']}", flush=True)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "hardware": hw, "reference": a.ref, "results": rows},
                      f, indent=2, ensure_ascii=False)
        print("wrote", a.json)
    if not all(r["all_ok"] for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    mp.freeze_support()
    main()
