"""Benchmark of the phase-3 engine (pi_engine.py) through the real worker process.

Unlike baseline_python_engine.py this runner also records the engine's own phase
breakdown (compute / extract / write), the auto-selected worker count and block size,
and verifies large outputs by exact length plus an exact prefix against the reference
file (a full independent AGM check is available for small targets with --agm).

Usage (from the project root):
    python benchmarks/benchmark_phase3.py --digits 1000000 10000000 100000000 \
        --workers 0 --repeat 3 --repeat-last 1 --ref reference/pi_1000000.txt \
        --json docs/benchmark_phase3.json
"""
import argparse
import hashlib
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
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import psutil  # noqa: E402

import pi_engine  # noqa: E402


class PeakRSS(threading.Thread):
    """Samples summed RSS of a process tree (worker + pool + final child)."""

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


def run_once(digits, workers, outdir, legacy_ckpt=None):
    out = os.path.join(outdir, f"pi_{digits}.txt")
    ck = os.path.join(outdir, "bench.ckpt")
    for f in (out, out + ".meta.json", ck, ck + ".prev", ck + ".tmp"):
        if os.path.exists(f):
            os.remove(f)
    cmd_q, evt_q = mp.Queue(), mp.Queue()
    meta = {"bench": True}
    proc = mp.Process(target=pi_engine.worker,
                      args=(digits, ck, out, cmd_q, evt_q, workers, False, meta,
                            None, pi_engine.BLOCK_TERMS, legacy_ckpt))
    t0 = time.perf_counter()
    proc.start()
    mon = PeakRSS(proc.pid)
    mon.start()
    done, err, init = None, None, None
    stages, warnings, n_progress = [], [], 0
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
    active = done[3] if done else None
    stats = done[4] if done else {}
    return {
        "wall_s": wall,
        "active_s": active,
        "compute_s": stats.get("compute_s"),
        "extract_s": stats.get("extract_s"),
        "write_s": stats.get("write_s"),
        "peak_rss_gb": mon.peak / 2**30,
        "init": init,
        "stages": stages,
        "progress_events": n_progress,
        "warnings": warnings,
        "error": err,
        "out": out,
        "ckpt_exists_after": os.path.exists(ck),
    }


def verify(out_path, digits, ref_text, full_ref, use_agm):
    with open(out_path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    res = {"bytes": len(raw), "sha256": sha, "length_ok": len(raw) == digits + 2}
    meta_path = out_path + ".meta.json"
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path, encoding="utf-8"))
        res["meta_sha256_matches"] = meta.get("sha256") == sha
        res["meta_digits_saved"] = meta.get("digits_saved")
        res["meta_certified"] = meta.get("certified")
    else:
        res["meta_sha256_matches"] = False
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
    ap.add_argument("--workers", type=int, nargs="+", default=[0],
                    help="0 = automatic worker selection")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--repeat-last", type=int, default=1,
                    help="repeats for the largest target (or use --repeat for all)")
    ap.add_argument("--ref", default=os.path.join(ROOT, "reference", "pi_1000000.txt"))
    ap.add_argument("--agm", action="store_true", help="also verify with independent AGM (small targets)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    with open(a.ref, encoding="ascii") as f:
        ref_text = f.read().strip()
    if ref_text.startswith("3."):
        ref_text = ref_text          # full file includes '3.'
    else:
        ref_text = "3." + ref_text

    import gmpy2
    hw = {"python": sys.version.split()[0], "platform": platform.platform(),
          "cpu_logical": psutil.cpu_count(True), "cpu_physical": psutil.cpu_count(False),
          "ram_gb": round(psutil.virtual_memory().total / 2**30, 2),
          "gmpy2": gmpy2.version(), "gmp": gmpy2.mp_version(),
          "engine": "phase3"}
    print("hardware:", hw)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for d in a.digits:
            repeat = a.repeat if d != a.digits[-1] else a.repeat_last
            for w in a.workers:
                runs = []
                for i in range(repeat):
                    r = run_once(d, w, td)
                    if not r["error"]:
                        r["verify"] = verify(r["out"], d, ref_text,
                                             full_ref=len(ref_text) >= d + 2,
                                             use_agm=a.agm and d <= 2_000_000)
                    else:
                        r["verify"] = {"ok": False, "reason": r["error"]}
                    runs.append(r)
                    print(f"  run {d:,} w={w} #{i + 1}: wall={r['wall_s']:.2f}s "
                          f"active={r['active_s']} compute={r['compute_s']} "
                          f"extract={r['extract_s']} write={r['write_s']} "
                          f"rss~{r['peak_rss_gb']:.2f}GB err={r['error']}")
                walls = [r["wall_s"] for r in runs]
                inits = [r["init"] for r in runs if r["init"]]
                stats_med = {}
                for key in ("compute_s", "extract_s", "write_s"):
                    vals = [r[key] for r in runs if isinstance(r[key], (int, float))]
                    stats_med[key] = statistics.median(vals) if vals else None
                vs = [r["verify"] for r in runs]
                row = {
                    "digits": d,
                    "workers_requested": w,
                    "workers_auto": w == 0,
                    "workers_used": [x.get("workers") for x in inits],
                    "block_size_terms": [x.get("block_size") for x in inits],
                    "repeat": repeat,
                    "wall_s": walls,
                    "wall_median_s": statistics.median(walls),
                    "wall_min_s": min(walls),
                    "wall_max_s": max(walls),
                    "active_median_s": statistics.median(
                        [r["active_s"] for r in runs if r["active_s"] is not None]),
                    "compute_median_s": stats_med["compute_s"],
                    "extract_median_s": stats_med["extract_s"],
                    "write_median_s": stats_med["write_s"],
                    "peak_rss_gb": max(r["peak_rss_gb"] for r in runs),
                    "digits_per_s_median": d / statistics.median(walls),
                    "all_ok": all(not r["error"] and v.get("length_ok") and v.get("prefix_ok")
                                  and v.get("meta_sha256_matches") for r, v in zip(runs, vs)),
                    "full_reference": vs[0].get("full_reference", False),
                    "agm_exact": vs[0].get("agm_exact"),
                    "prefix_chars_checked": vs[0].get("prefix_chars_checked"),
                    "verify": vs,
                    "stages": runs[-1]["stages"],
                    "checkpoints_removed": all(not r["ckpt_exists_after"] for r in runs),
                    "warnings": [w for r in runs for w in r["warnings"]],
                }
                rows.append(row)
                print(f"digits={d:>12,} workers={row['workers_used']} "
                      f"wall(median)={row['wall_median_s']:.3f}s "
                      f"[{row['wall_min_s']:.3f}-{row['wall_max_s']:.3f}] "
                      f"sys={stats_med['compute_s']}s+{stats_med['extract_s']}s"
                      f"+{stats_med['write_s']}s rss~{row['peak_rss_gb']:.2f}GB "
                      f"ok={row['all_ok']} full_ref={row['full_reference']}")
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
