"""Probes that demonstrate (or fail to demonstrate) suspected defects in the ORIGINAL
pi_engine.py. Nothing here modifies the engine. Each probe prints OBSERVED facts."""
import multiprocessing as mp
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pi_engine  # noqa: E402


def start(target, ck, out, workers=1, save_only=False):
    c, e = mp.Queue(), mp.Queue()
    p = mp.Process(target=pi_engine.worker,
                   args=(target, ck, out, c, e, workers, save_only, {}))
    p.start()
    return p, c, e


def drain_until(e, kinds, timeout=120):
    evs, t0 = [], time.time()
    while time.time() - t0 < timeout:
        try:
            m = e.get(timeout=0.1)
        except Exception:
            continue
        evs.append((time.time(), m))
        if m[0] in kinds:
            return evs
    return evs


def probe_progress_eta(td):
    print("\n[P1] block growth, stop latency bound and ETA accuracy (4M digits, 1 worker)")
    out, ck = os.path.join(td, "a.txt"), os.path.join(td, "a.ckpt")
    t0 = time.time()
    p, c, e = start(4_000_000, ck, out)
    evs = drain_until(e, {"done", "error"})
    p.join()
    wall = time.time() - t0
    prog = [(t - t0, m[1], m[2]) for t, m in evs if m[0] == "progress"]
    gaps = [(prog[i][1], prog[i][0] - prog[i - 1][0]) for i in range(1, len(prog))]
    print("  events:", len(prog), "| wall %.2fs" % wall)
    print("  gap between progress events (== worst-case PAUSE/STOP latency) by digits:")
    for d, g in gaps:
        print(f"    at {d:>9,} digits: {g:.3f}s")
    done = [m for _, m in evs if m[0] == "done"][0]
    print(f"  reported 'active' time {done[3]:.2f}s vs real wall {wall:.2f}s "
          f"(unaccounted {wall - done[3]:.2f}s = merge/ckpt/final sqrt+div+str+write)")
    print("  GUI ETA formula  (remaining/(digits/active)) vs actual remaining time:")
    for frac in (0.25, 0.5, 0.75):
        i = min(range(len(prog)), key=lambda j: abs(prog[j][1] - frac * 4_000_000))
        t, d, act = prog[i]
        speed = d / act if act > 0 else 0
        eta = (4_000_000 - d) / speed if speed else float("nan")
        print(f"    at {100 * d / 4e6:4.0f}%: predicted {eta:6.2f}s | actual {wall - t:6.2f}s")


def probe_pause_thrash(td):
    print("\n[P2] checkpoint rewrite rate while PAUSED")
    out, ck = os.path.join(td, "b.txt"), os.path.join(td, "b.ckpt")
    p, c, e = start(6_000_000, ck, out)
    time.sleep(0.5)
    c.put(("pause",))
    # wait until the engine reports paused
    drain_until(e, {"never"}, timeout=0.01)
    seen, t_end = set(), time.time() + 6
    paused_seen = False
    while time.time() < t_end:
        try:
            m = e.get(timeout=0.05)
            if m[0] == "progress" and m[3] == "paused":
                paused_seen = True
        except Exception:
            pass
        if paused_seen and os.path.exists(ck):
            seen.add(os.stat(ck).st_mtime_ns)
    c.put(("stop",))
    p.join(60)
    print(f"  paused reached: {paused_seen}; distinct checkpoint writes observed in <=6s: {len(seen)}")
    if os.path.exists(ck):
        print(f"  checkpoint size: {os.path.getsize(ck) / 1024:.0f} KiB (rewritten each ~0.5s while paused)")


def probe_corrupt(td):
    print("\n[P3] corrupted / truncated checkpoint")
    out, ck = os.path.join(td, "c.txt"), os.path.join(td, "c.ckpt")
    p, c, e = start(3_000_000, ck, out)
    time.sleep(0.4)
    c.put(("stop",))
    drain_until(e, {"stopped", "error", "done"})
    p.join()
    good = open(ck, "rb").read()
    for name, blob in (("truncated 50%", good[: len(good) // 2]), ("garbage", b"not a pickle")):
        open(ck, "wb").write(blob)
        p, c, e = start(3_000_000, ck, out)
        evs = drain_until(e, {"done", "error", "stopped"})
        p.join()
        print(f"  {name}: ->", [m[0] if m[0] != 'error' else ('error', m[1][:60]) for _, m in evs][-1])
    print("  checkpoint still on disk (poisoned, never auto-repaired):", os.path.exists(ck))


def probe_target_change(td):
    print("\n[P4] changing target digits destroys the saved checkpoint")
    out, ck = os.path.join(td, "d.txt"), os.path.join(td, "d.ckpt")
    p, c, e = start(5_000_000, ck, out)
    time.sleep(0.5)
    c.put(("stop",))
    drain_until(e, {"stopped", "done", "error"})
    p.join()
    k1 = pi_engine.load_ckpt(ck)
    print("  after STOP at target=5M: checkpoint exists:", k1 is not None and f"target={k1[0]:,} k={k1[1]:,}")
    p, c, e = start(200_000, ck, out)               # user types a smaller target
    drain_until(e, {"done", "error"})
    p.join()
    print("  after running a different target (200k) to completion, old checkpoint exists:",
          os.path.exists(ck))


def probe_save_only(td):
    print("\n[P5] SAVE-from-checkpoint after app restart (GUI target is None until START)")
    out, ck = os.path.join(td, "e.txt"), os.path.join(td, "e.ckpt")
    p, c, e = start(5_000_000, ck, out)
    time.sleep(0.5)
    c.put(("stop",))
    drain_until(e, {"stopped", "done", "error"})
    p.join()
    p, c, e = start(None, ck, os.path.join(td, "partial.txt"), save_only=True)  # what GUI does
    evs = drain_until(e, {"saved", "error"})
    p.join()
    print("  result:", evs[-1][1][:2] if evs else None)


if __name__ == "__main__":
    mp.freeze_support()
    with tempfile.TemporaryDirectory() as td:
        for fn in (probe_progress_eta, probe_pause_thrash, probe_corrupt, probe_target_change,
                   probe_save_only):
            fn(td)
