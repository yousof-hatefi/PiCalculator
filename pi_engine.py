"""Pi computation engine (Python reference engine, v2).

Chudnovsky series + balanced binary splitting over fixed-size blocks.

Design (fixes the defects measured in benchmarks/probe_existing_bugs.py):
  * Fixed block size -> PAUSE/STOP latency is bounded by one block (~0.1 s), not by a
    block that grows with the amount of work already done.
  * Finished blocks are merged on a stack like a binary counter (balanced reduction).
  * Checkpoints: versioned + SHA-256 + fsync + two generations, one file per target.
    While PAUSED the checkpoint is written once, not in a loop.
  * Output files are written atomically.
  * The number of terms and the number of certified digits come from a rigorous
    truncation bound (pi_math), and the final digits are certified by interval check.
  * Elapsed time includes merge, checkpoint and final phases; paused time is excluded.
  * Optional memory limit (resident set of this process tree).

Public entry point is `worker(...)`, run in its own process by the GUI.
"""
import collections
import math
import multiprocessing as mp
import os
import queue
import time

import psutil

import pi_checkpoint as ckpt_mod
import pi_io
from pi_math import bs, merge, pi_digits, safe_digits, terms_needed

BLOCK_TERMS = 16384         # terms per task (~0.1 s of work on one core)
CKPT_INTERVAL = 60.0        # minimum seconds between automatic checkpoints
FINAL_RATIO = 0.75          # empirical (this machine, 1M-8M digits: 0.73-0.79): final-fold+sqrt+div+str time / compute time


# ------------------------------------------------------------------ helpers
def _bs_block(rng):
    return bs(rng[0], rng[1])


class ActiveClock:
    """Monotonic stopwatch that excludes paused time and can start from a saved total."""

    def __init__(self, base=0.0):
        self.base, self._t0 = base, None

    def start(self):
        if self._t0 is None:
            self._t0 = time.monotonic()

    def stop(self):
        if self._t0 is not None:
            self.base += time.monotonic() - self._t0
            self._t0 = None

    def now(self):
        return self.base + (0.0 if self._t0 is None else time.monotonic() - self._t0)


def _work(k):
    """Relative cost model of binary splitting: ~ n * log(n)^2 (FFT multiplication)."""
    return k * math.log2(k + 2) ** 2


class EtaEstimator:
    """ETA from the measured elapsed time and the n*log^2(n) cost model, plus an
    empirical allowance for the final phase (sqrt, division, str, write)."""

    def __init__(self, total_terms, final_ratio=FINAL_RATIO):
        self.K, self.ratio = total_terms, final_ratio
        self.compute_end = None          # active time when the compute phase finished

    def finish_compute(self, active):
        self.compute_end = active

    def remaining(self, k, active):
        if not self.K:
            return None
        if self.compute_end is not None:                       # final phase
            return max(0.0, self.ratio * self.compute_end - (active - self.compute_end))
        if k <= 0 or active <= 0:
            return None
        total_compute = active * _work(self.K) / _work(k)
        return max(0.0, total_compute * (1 + self.ratio) - active)


def _fold(entries):
    """Non-destructively fold stack entries into (Q, T). P of the result is never needed."""
    parts = [(P, Q, T) for _, _, P, Q, T in entries]
    acc = parts[-1]
    for e in reversed(parts[:-1]):
        acc = merge(e, acc, need_p=False)
    return acc[1], acc[2]


def _rss_tree():
    try:
        p = psutil.Process()
        return sum(q.memory_info().rss for q in [p] + p.children(recursive=True))
    except psutil.Error:
        return 0


def _parent_alive():
    pp = mp.parent_process()
    return pp is None or pp.is_alive()


# ------------------------------------------------------------------ worker
def worker(target, ckpt, out_path, cmd_q, evt_q, workers, save_only, meta,
           mem_limit_bytes=None, block_terms=BLOCK_TERMS, legacy_ckpt=None):
    """Runs in a separate process so the GUI never blocks.

    target     number of decimals, or None (run until STOP).
    ckpt       checkpoint path for this target (see pi_checkpoint.path_for).
    commands   ("pause",) ("resume",) ("stop",) ("save", path) via cmd_q.
    """
    pool = None
    terminate = False
    clock = ActiveClock()
    try:
        st, notes = ckpt_mod.load(ckpt, target, legacy_path=legacy_ckpt)
        for n in notes:
            evt_q.put(("warning", n))
        entries = list(st["entries"]) if st else []
        k = st["k"] if st else 0
        clock = ActiveClock(st["active_seconds"] if st else 0.0)
        need = None if target is None else terms_needed(target)
        saved_k = k if st else -1            # k of the last checkpoint on disk

        def do_save(path):
            if not entries:
                evt_q.put(("error", "هیچ داده‌ی ذخیره‌شده‌ای برای این هدف پیدا نشد."))
                return False
            n = safe_digits(k) if target is None else min(target, safe_digits(k))
            if n < 1:
                evt_q.put(("error", "هنوز ارقام قابل اعتمادی محاسبه نشده است."))
                return False
            Q, T = _fold(entries)
            digits = pi_digits(Q, T, n, k)
            pi_io.write_pi_output(path, digits, dict(meta, terms=k, certified=True))
            evt_q.put(("saved", path, n))
            return True

        def checkpoint():
            nonlocal saved_k
            if entries and k != saved_k:
                ckpt_mod.save(ckpt, target, entries, clock.now(), block_terms)
                saved_k = k

        if save_only:
            do_save(out_path)
            return

        if workers > 1:
            pool = mp.Pool(workers)
        window = max(2, workers * 2)
        pending = collections.deque()        # (a, b, AsyncResult) in term order
        next_a = k
        eta = EtaEstimator(need)
        inbox = []
        paused = stop = False
        last_ck = time.monotonic()
        ck_interval = CKPT_INTERVAL

        def pull():
            try:
                while True:
                    inbox.append(cmd_q.get_nowait())
            except queue.Empty:
                pass

        def emit(state="running"):
            digits = min(safe_digits(k), target) if target else safe_digits(k)
            now = clock.now()
            evt_q.put(("progress", digits, now, state))
            rem = eta.remaining(k, now) if state == "running" else None
            frac = None if (rem is None or need is None) else now / (now + rem) if now + rem > 0 else 0
            evt_q.put(("eta", rem, frac, "compute"))

        clock.start()
        emit()
        while True:
            pull()
            while inbox:
                op, *arg = inbox.pop(0)
                if op == "pause":
                    paused = True
                elif op == "resume":
                    paused = False
                elif op == "stop":
                    stop = True
                elif op == "save":
                    do_save(arg[0])
            if stop:
                clock.stop()
                checkpoint()
                terminate = True
                evt_q.put(("stopped", safe_digits(k)))
                return
            if paused:
                clock.stop()
                checkpoint()                 # once, not in a loop
                evt_q.put(("progress", safe_digits(k), clock.now(), "paused"))
                while paused and not stop:   # block: no CPU, no disk traffic
                    try:
                        inbox.append(cmd_q.get(timeout=1.0))
                    except queue.Empty:
                        if not _parent_alive():
                            stop = True
                    while inbox and not stop:
                        op, *arg = inbox.pop(0)
                        if op == "resume":
                            paused = False
                        elif op == "stop":
                            stop = True
                        elif op == "save":
                            do_save(arg[0])
                if not stop:
                    clock.start()
                    emit()
                continue
            if need is not None and k >= need:
                break

            # ---- obtain the next block (in order), staying responsive to commands
            if pool is None:
                a = next_a
                b = a + block_terms if need is None else min(a + block_terms, need)
                blk = bs(a, b)
                next_a = b
            else:
                while len(pending) < window and (need is None or next_a < need):
                    a = next_a
                    b = a + block_terms if need is None else min(a + block_terms, need)
                    pending.append((a, b, pool.apply_async(_bs_block, ((a, b),))))
                    next_a = b
                a, b, ar = pending[0]
                while not ar.ready():
                    ar.wait(0.05)
                    pull()
                    if inbox or not _parent_alive():
                        break
                if not ar.ready():
                    if not _parent_alive():
                        inbox.append(("stop",))
                    continue                 # handle the command at the top
                blk = ar.get()
                pending.popleft()

            entries.append((a, b, *blk))
            k = b
            # balanced reduction: merge while the previous entry is not larger
            while len(entries) >= 2 and (entries[-2][1] - entries[-2][0]) <= (
                    entries[-1][1] - entries[-1][0]):
                a1, _, *x = entries[-2]
                _, b2, *y = entries[-1]
                entries[-2:] = [(a1, b2, *merge(tuple(x), tuple(y)))]

            emit()
            if mem_limit_bytes and _rss_tree() > mem_limit_bytes:
                clock.stop()
                checkpoint()
                terminate = True
                evt_q.put(("error", f"سقف حافظه ({mem_limit_bytes / 2**30:.1f} GB) رد شد؛ "
                                    "پیشرفت ذخیره شد."))
                return
            if time.monotonic() - last_ck > ck_interval:
                t = time.monotonic()
                checkpoint()
                last_ck = time.monotonic()
                ck_interval = max(CKPT_INTERVAL, 10 * (last_ck - t))   # keep overhead <10%

        # ---- final phase
        eta.finish_compute(clock.now())
        evt_q.put(("phase", "finalizing", eta.ratio * eta.compute_end))   # GUI counts down
        checkpoint()                          # never lose the finished compute phase
        t_final = time.monotonic()
        Q, T = _fold(entries)
        digits = pi_digits(Q, T, target, k)
        del Q, T
        t_write = time.monotonic()
        pi_io.write_pi_output(out_path, digits, dict(meta, terms=k, certified=True))
        del digits
        t_end = time.monotonic()
        ckpt_mod.remove_all(ckpt)             # only after the output is safely on disk
        clock.stop()
        evt_q.put(("done", out_path, target, clock.now(),
                   {"compute_s": eta.compute_end, "extract_s": t_write - t_final,
                    "write_s": t_end - t_write}))
    except Exception as e:  # report to the GUI instead of crashing silently
        terminate = True
        evt_q.put(("error", repr(e)))
    finally:
        if pool is not None:
            if terminate:
                pool.terminate()
            else:
                pool.close()
            pool.join()
