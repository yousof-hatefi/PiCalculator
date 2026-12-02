"""Baseline benchmark of the ORIGINAL Python engine (pi_engine.py), unchanged.

Runs the real `pi_engine.worker` the same way the GUI does (separate process + Pool),
samples peak RSS of the whole process tree, and verifies the output file against an
independent AGM reference (or a user supplied reference file such as pi_1000000.txt).

Usage (from the project root):
    python benchmarks/baseline_python_engine.py --digits 100000 1000000 10000000 \
        --workers 1 6 --repeat 3 --ref pi_1000000.txt --json baseline.json

Results are only meaningful for the machine they were produced on; the JSON records
the hardware so runs can be compared like-for-like.
"""
import argparse
import json
import multiprocessing as mp
import os
import platform
import statistics
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# PI_ENGINE_DIR lets the same benchmark run an older engine (e.g. a git worktree of the
# baseline tag) so both engines are measured by identical code and settings.
ENGINE_DIR = os.environ.get("PI_ENGINE_DIR", ROOT)
sys.path.insert(0, ENGINE_DIR)
sys.path.insert(0, HERE)

import psutil  # noqa: E402

import pi_engine  # noqa: E402
from reference_agm import pi_digits_agm, PI_100  # noqa: E402


class PeakRSS(threading.Thread):
    """Samples summed RSS of a process tree. A sampler can miss very short spikes,
    so values are a lower bound of the true peak."""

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


def run_once(digits, workers, outdir):
    out = os.path.join(outdir, f"pi_{digits}.txt")
    ck = os.path.join(outdir, "bench.ckpt")
    for f in (out, ck):
        if os.path.exists(f):
            os.remove(f)
    cmd_q, evt_q = mp.Queue(), mp.Queue()
    meta = {"bench": True}
    proc = mp.Process(target=pi_engine.worker,
                      args=(digits, ck, out, cmd_q, evt_q, workers, False, meta))
    t0 = time.perf_counter()
    proc.start()
    mon = PeakRSS(proc.pid)
    mon.start()
    events, done, err, tl = [], None, None, []
    while True:
        try:
            msg = evt_q.get(timeout=0.2)
            if msg[0] == "progress":
                tl.append((time.perf_counter() - t0, msg[1], msg[2]))
            elif msg[0] == "done":
                done = msg
                break
            elif msg[0] == "error":
                err = msg[1]
                break
        except Exception:
            if not proc.is_alive():
                err = "process died without done/error event"
                break
    wall = time.perf_counter() - t0
    proc.join()
    mon.stop()
    return {"wall_s": wall, "reported_active_s": done[3] if done else None,
            "peak_rss_gb_sampled": mon.peak / 2**30, "error": err,
            "out": out, "timeline": tl}


def verify(out_path, digits, ref_text):
    with open(out_path, encoding="ascii") as f:
        got = f.read()
    want = ref_text[: digits + 2]
    if len(got) != digits + 2:
        return {"ok": False, "reason": f"length {len(got)} != {digits + 2}"}
    if got != want:
        i = next(i for i, (a, b) in enumerate(zip(got, want)) if a != b)
        return {"ok": False, "reason": f"first mismatch at char {i}"}
    return {"ok": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--digits", type=int, nargs="+", default=[100_000, 1_000_000])
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--ref", help="reference file (e.g. pi_1000000.txt); else independent AGM")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    ref_cache = {}
    ref_src = "user file" if a.ref else "independent AGM (Gauss-Legendre)"
    if a.ref:
        with open(a.ref, encoding="ascii") as f:
            ref_cache["file"] = f.read().strip()

    hw = {"python": sys.version.split()[0], "platform": platform.platform(),
          "cpu_logical": psutil.cpu_count(True), "cpu_physical": psutil.cpu_count(False),
          "ram_gb": round(psutil.virtual_memory().total / 2**30, 1)}
    try:
        import gmpy2
        hw["gmpy2"] = gmpy2.version()
        hw["gmp"] = gmpy2.mp_version()
    except Exception:
        pass
    hw["engine_dir"] = ENGINE_DIR
    print("hardware:", hw)
    results = []
    with tempfile.TemporaryDirectory() as td:
        for d in a.digits:
            if "file" in ref_cache and len(ref_cache["file"]) >= d + 2:
                ref = ref_cache["file"]
            else:
                if d not in ref_cache:
                    t = time.perf_counter()
                    ref_cache[d] = pi_digits_agm(d)
                    print(f"[ref] AGM {d:,} digits in {time.perf_counter() - t:.2f}s")
                ref = ref_cache[d]
            assert ref[: len(PI_100)] == PI_100[: len(ref)]
            for w in a.workers:
                runs = []
                for _ in range(a.repeat):
                    r = run_once(d, w, td)
                    v = verify(r["out"], d, ref) if not r["error"] else {"ok": False,
                                                                            "reason": r["error"]}
                    r["verify"] = v
                    r.pop("timeline_dummy", None)
                    runs.append(r)
                walls = [r["wall_s"] for r in runs]
                row = {"digits": d, "workers": w, "repeat": a.repeat,
                       "wall_median_s": statistics.median(walls), "wall_min_s": min(walls),
                       "wall_max_s": max(walls),
                       "peak_rss_gb": max(r["peak_rss_gb_sampled"] for r in runs),
                       "digits_per_s_median": d / statistics.median(walls),
                       "verified_all": all(r["verify"]["ok"] for r in runs),
                       "verify_detail": [r["verify"] for r in runs],
                       "reported_active_s": [r["reported_active_s"] for r in runs],
                       "reference": ref_src}
                results.append(row)
                print(f"digits={d:>11,} workers={w} wall(median)={row['wall_median_s']:.3f}s "
                      f"[{row['wall_min_s']:.3f}-{row['wall_max_s']:.3f}] "
                      f"peakRSS~{row['peak_rss_gb']:.2f}GB verified={row['verified_all']}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"hardware": hw, "results": results}, f, indent=2)


if __name__ == "__main__":
    mp.freeze_support()
    main()
