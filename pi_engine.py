"""Pi computation engine (Python reference engine, v3).

Chudnovsky series + balanced binary splitting over blocks.

Design
  * Fixed target -> equal-sized blocks (block size from pi_math.plan_block_size,
    capped by the requested block_terms).  Starting from a power-of-two block
    count keeps blocks short and nearly uniform, though the actual block count
    need not itself be a power of two (see pi_math.plan_block_size).  Unlimited
    runs use fixed-size blocks of the requested block_terms.
  * Finished blocks are merged on a stack like a binary counter (balanced reduction).
  * Checkpoints: versioned + SHA-256 + fsync + two generations, one file per target.
    While PAUSED the checkpoint is written once, not in a loop.
  * Output files are written atomically, in chunks, without whole-file copies.
  * The final phase (fold, sqrt, division, decimal conversion, writing) runs in its
    own child process after a canonical checkpoint is on disk.  It reports its
    stages, lowers peak memory by releasing large temporaries early, and can be
    cancelled promptly with STOP (the checkpoint stays valid, so the next START
    resumes directly in the final phase).
  * Rows are processed by an auto-selected / lazily created process pool; small
    targets skip the pool entirely.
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

# Heavy modules (gmpy2 via pi_math/pi_checkpoint, pi_io, psutil) are imported lazily
# inside the worker so that spawning a worker process is cheap and the active-time
# clock can include their import cost (startup overhead is otherwise excluded).
BLOCK_TERMS = 16384
CKPT_INTERVAL = 60.0
_SAVE_CANCELLED = object()           # internal sentinel: save aborted, not an error
# Empirical final-phase duration (sqrt + division + decimal conversion + write) per
# output digit.  Measured ~55 s for 100M digits; the ETA uses this independently of
# the (parallel) compute phase.
FINAL_SECONDS_PER_DIGIT = 5.5e-7

# Rough resource estimates for the GUI / safety checks.  Calibrated to measured peak
# RSS and checkpoint sizes (see docs/benchmark_phase3.json); deliberately generous.
EST_BASE_RAM_BYTES = 160 * 2**20
EST_RAM_BYTES_PER_DIGIT = 13.0
EST_CKPT_BYTES_PER_DIGIT = 3.0
EST_OUTPUT_BYTES_PER_DIGIT = 1.15


def estimate_ram_bytes(target):
    """Estimated peak resident memory (bytes) for a run of `target` decimals."""
    if target is None:
        return None
    return int(EST_BASE_RAM_BYTES + max(0, int(target)) * EST_RAM_BYTES_PER_DIGIT)


def estimate_checkpoint_bytes(target):
    if target is None:
        return None
    return int(max(1, int(target)) * EST_CKPT_BYTES_PER_DIGIT)


def estimate_disk_bytes(target, existing_bytes=0):
    """Estimated free space needed: final output + up to three checkpoint generations.

    ``existing_bytes`` adds an output (and its metadata) that already exists at the
    destination and stays intact until the new file is atomically committed.
    """
    if target is None:
        return None
    t = max(1, int(target))
    ckpt = estimate_checkpoint_bytes(t)
    old = max(0, int(existing_bytes or 0))
    return int(t * EST_OUTPUT_BYTES_PER_DIGIT + 3 * ckpt + 4 * 2**20) + old


def estimate_resources(target, existing_bytes=0):
    """Return estimated RAM/disk/checkpoint sizes in GiB (or None for unlimited)."""
    if target is None:
        return None
    return {
        "ram_gb": estimate_ram_bytes(target) / 2**30,
        "disk_gb": estimate_disk_bytes(target, existing_bytes) / 2**30,
        "checkpoint_gb": estimate_checkpoint_bytes(target) / 2**30,
    }


def _psutil_mod():
    import psutil
    return psutil


def _math_mod():
    import pi_math
    return pi_math


def _ckpt_mod():
    import pi_checkpoint
    return pi_checkpoint


def _io_mod():
    import pi_io
    return pi_io


def physical_cores():
    return _psutil_mod().cpu_count(logical=False) or os.cpu_count() or 1


def auto_workers(target):
    """Pick a sensible worker count: no pool for small targets, more cores for big ones."""
    cores = physical_cores()
    if target is None:
        return max(1, min(cores, 8))
    if target < 2_000_000:
        return 1
    if target < 6_000_000:
        return max(1, min(2, cores))
    if target < 25_000_000:
        return max(1, min(4, cores))
    return max(1, min(cores, 8))


def resolve_workers(target, workers):
    """Resolve a requested worker count (0/None/'auto' = automatic) to an integer."""
    if workers in (None, 0, "auto", "Auto", "خودکار"):
        return auto_workers(target)
    try:
        w = int(workers)
    except (TypeError, ValueError):
        w = auto_workers(target)
    logical = _psutil_mod().cpu_count(logical=True) or os.cpu_count() or 1
    return max(1, min(w, logical))


# ------------------------------------------------------------------ helpers
def _bs_block(rng):
    return _math_mod().bs(rng[0], rng[1])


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
    independently estimated duration for the serial final phase."""

    def __init__(self, total_terms, final_seconds=0.0):
        self.K, self.final_seconds = total_terms, max(0.0, float(final_seconds or 0.0))
        self.compute_end = None          # active time when the compute phase finished

    def finish_compute(self, active):
        self.compute_end = active

    def final_remaining(self, active):
        if self.compute_end is None:
            return self.final_seconds
        return max(0.0, self.final_seconds - (active - self.compute_end))

    def remaining(self, k, active):
        if not self.K:
            return None
        if self.compute_end is not None:                       # final phase
            return self.final_remaining(active)
        if k <= 0 or active <= 0:
            return None
        total_compute = active * _work(self.K) / _work(k)
        return max(0.0, total_compute - active + self.final_seconds)


def _fold(entries):
    """Non-destructively fold stack entries into (Q, T). P of the result is never needed."""
    merge = _math_mod().merge
    parts = [(P, Q, T) for _, _, P, Q, T in entries]
    acc = parts[-1]
    for e in reversed(parts[:-1]):
        acc = merge(e, acc, need_p=False)
    return acc[1], acc[2]


def _rss_tree():
    ps = _psutil_mod()
    try:
        p = ps.Process()
        return sum(q.memory_info().rss for q in [p] + p.children(recursive=True))
    except ps.Error:
        return 0


def _parent_alive():
    pp = mp.parent_process()
    return pp is None or pp.is_alive()


def _abort_final_process(proc, out_path):
    """Stop the final-phase child and remove any half-written temporary output."""
    if proc is None:
        return
    pid = proc.pid
    try:
        if proc.is_alive():
            proc.terminate()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join(2)
    except Exception:
        pass
    if pid:
        _io_mod().cleanup_temp_files(out_path, pid)


# ------------------------------------------------------------------ final phase child
def _final_worker(ckpt, target, out_path, meta, expected_k, res_conn):
    """Run the serial final phase in a separate process.

    The checkpoint is the single source of truth (saved by the parent before this
    process starts); the huge P/Q/T values therefore never have to be pickled.
    Messages sent back over the pipe: ('stage', name), ('result', stats) or
    ('error', repr).  A pipe is used instead of a Queue because send() is synchronous:
    stage updates reach the GUI immediately even while gmpy2 holds the GIL.
    """
    try:
        ckpt_mod, io_mod, pm = _ckpt_mod(), _io_mod(), _math_mod()
        st, _notes = ckpt_mod.load(ckpt, target)
        if not st or not st.get("entries"):
            raise RuntimeError("checkpoint missing for final phase")
        entries = list(st["entries"])
        k = st["k"]
        if k < expected_k:
            raise RuntimeError("checkpoint is older than expected")
        res_conn.send(("stage", "fold"))
        t0 = time.monotonic()
        Q, T = _fold(entries)
        del entries
        fold_s = time.monotonic() - t0
        holder = [Q, T]
        del Q, T
        t1 = time.monotonic()
        digits = pm.pi_digits_owned(
            holder, target, k, stage_cb=lambda name: res_conn.send(("stage", name)))
        del holder
        extract_s = time.monotonic() - t1
        res_conn.send(("stage", "write"))
        t2 = time.monotonic()
        io_mod.write_pi_output(out_path, digits, dict(meta, terms=k, certified=True))
        del digits
        write_s = time.monotonic() - t2
        res_conn.send(("result", {"fold_s": fold_s, "extract_s": extract_s,
                                  "write_s": write_s}))
    except BaseException as e:  # report to the parent instead of dying silently
        try:
            res_conn.send(("error", repr(e)))
        except Exception:
            pass
    finally:
        try:
            res_conn.close()
        except Exception:
            pass


# ------------------------------------------------------------------ worker
def worker(target, ckpt, out_path, cmd_q, evt_q, workers, save_only, meta,
           mem_limit_bytes=None, block_terms=BLOCK_TERMS, legacy_ckpt=None):
    """Runs in a separate process so the GUI never blocks.

    target     number of decimals, or None (run until STOP).
    ckpt       checkpoint path for this target (see pi_checkpoint.path_for).
    workers    int >= 1, or 0/None/'auto' for automatic selection.
    commands   ("pause",) ("resume",) ("stop",) ("save", path) via cmd_q.
    """
    entry_time = time.monotonic()
    pool = None
    final_proc = None
    terminate = False
    clock = ActiveClock()
    try:
        # Validate the caller's block size before loading anything or spawning
        # workers; a bad argument is a terminal error, never a silent fallback.
        if (isinstance(block_terms, bool) or not isinstance(block_terms, int)
                or not (1 <= block_terms <= BLOCK_TERMS)):
            evt_q.put(("error", "تعداد ترم هر بلوک (block_terms) نامعتبر است؛ "
                                "باید عدد صحیح بین ۱ تا ۱۶۳۸۴ باشد."))
            return
        ckpt_mod, io_mod, pm = _ckpt_mod(), _io_mod(), _math_mod()
        st, notes = ckpt_mod.load(ckpt, target, legacy_path=legacy_ckpt)
        for n in notes:
            evt_q.put(("warning", n))
        entries = list(st["entries"]) if st else []
        k = st["k"] if st else 0
        # The active clock also covers the lazy imports above (gmpy2, psutil, ...) and
        # loading the checkpoint, so "active time" does not hide real CPU work while
        # staying free of paused time once the user pauses the run.
        startup_s = max(0.0, time.monotonic() - entry_time)
        clock = ActiveClock((st["active_seconds"] if st else 0.0) + startup_s)
        clock.start()
        need = None if target is None else pm.terms_needed(target)
        saved_k = k if st else -1            # k of the last checkpoint on disk
        canonical = bool(st and st.get("source") == ckpt and st["k"] == k)
        stored_bs = st.get("block_terms") if st else None
        if (isinstance(stored_bs, bool) or not isinstance(stored_bs, int)
                or not (1 <= stored_bs <= BLOCK_TERMS)):
            stored_bs = None
        if stored_bs is not None:
            block_size = stored_bs          # keep the plan of an existing checkpoint
        elif target is None:
            block_size = block_terms
        else:
            block_size = pm.plan_block_size(need, block_terms)

        inbox = []
        paused = stop = False

        def pull():
            if cmd_q is None:
                return
            try:
                while True:
                    inbox.append(cmd_q.get_nowait())
            except queue.Empty:
                pass

        def save_cancelled():
            """Cancel a save on STOP, parent death or shutdown; polls the queue."""
            nonlocal stop
            pull()
            for item in inbox:
                if item and item[0] == "stop":
                    stop = True
            if not _parent_alive():
                stop = True
            if stop:
                inbox.clear()
                return True
            return False

        def do_save(path, cancel=None):
            """Write the certified prefix available so far. Returns None on success,
            _SAVE_CANCELLED when cancelled/aborted, or a user-presentable error message
            (never emits a fatal "error" itself, so a live save can fail without
            killing the running computation)."""
            if not _parent_alive():
                return _SAVE_CANCELLED
            if cancel is not None and cancel():
                return _SAVE_CANCELLED
            if not entries:
                return "هیچ داده‌ی ذخیره‌شده‌ای برای این هدف پیدا نشد."
            n = pm.safe_digits(k) if target is None else min(target, pm.safe_digits(k))
            if n < 1:
                return "هنوز ارقام قابل‌اعتمادی محاسبه نشده است."
            try:
                Q, T = _fold(entries)
                holder = [Q, T]
                del Q, T
                if cancel is not None and cancel():
                    return _SAVE_CANCELLED
                digits = pm.pi_digits_owned(holder, n, k)
                del holder
                if cancel is not None and cancel():
                    return _SAVE_CANCELLED
                io_mod.write_pi_output(path, digits, dict(meta, terms=k, certified=True),
                                       cancel=cancel)
                del digits
            except io_mod.OutputCancelled:
                return _SAVE_CANCELLED
            except Exception as e:  # noqa: BLE001 - report instead of aborting the run
                return f"ذخیره‌ی خروجی میانی ناموفق بود: {e}"
            evt_q.put(("saved", path, n))
            return None

        def checkpoint():
            """Persist the current stack if needed. Returns True when a valid checkpoint
            exists at `ckpt` afterwards."""
            nonlocal saved_k, canonical
            if not entries:
                return False
            if k != saved_k or not canonical:
                ckpt_mod.save(ckpt, target, entries, clock.now(), block_size)
                saved_k = k
                canonical = True
            return True

        if save_only:
            # A save-only extraction is still cancellable: honour a STOP already
            # queued before the run, poll while folding/extracting, and let the
            # output writer abort atomically before commit.
            err = do_save(out_path, cancel=save_cancelled)
            if err is _SAVE_CANCELLED:
                evt_q.put(("stopped", pm.safe_digits(k)))
            elif err:
                evt_q.put(("error", err))
            return

        # Resolve the worker count, then cap it to the number of blocks left.
        w = resolve_workers(target, workers)
        if need is not None:
            remaining_terms = max(0, need - k)
            blocks_left = max(1, (remaining_terms + block_size - 1) // block_size)
            if blocks_left <= 1:
                w = 1
            else:
                w = min(w, blocks_left)
        evt_q.put(("init", {"workers": w, "block_size": block_size, "k": k,
                            "resumed": bool(st)}))
        window = max(2, w * 2)
        pending = collections.deque()        # (a, b, AsyncResult) in term order
        next_a = k
        final_seconds = FINAL_SECONDS_PER_DIGIT * target if target else 0.0
        eta = EtaEstimator(need, final_seconds=final_seconds)
        last_ck = time.monotonic()
        ck_interval = CKPT_INTERVAL

        def emit(state="running"):
            digits = min(pm.safe_digits(k), target) if target else pm.safe_digits(k)
            now = clock.now()
            evt_q.put(("progress", digits, now, state))
            rem = eta.remaining(k, now) if state == "running" else None
            frac = None if (rem is None or need is None) else now / (now + rem) if now + rem > 0 else 0
            evt_q.put(("eta", rem, frac, "compute"))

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
                    err = do_save(arg[0], cancel=save_cancelled)
                    if err is _SAVE_CANCELLED:
                        stop = True
                        break
                    if err:
                        evt_q.put(("warning", err))
            if not stop and not _parent_alive():
                stop = True
            if stop:
                clock.stop()
                checkpoint()
                terminate = True
                evt_q.put(("stopped", pm.safe_digits(k)))
                return
            if paused:
                clock.stop()
                if pool is not None:
                    # Free all pool processes while paused; prefetched blocks that were
                    # not committed yet are discarded and recomputed after RESUME.
                    if pending:
                        next_a = pending[0][0]
                        pending.clear()
                    pool.terminate()
                    pool.join()
                    pool = None
                checkpoint()                 # once, not in a loop
                evt_q.put(("progress", pm.safe_digits(k), clock.now(), "paused"))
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
                            err = do_save(arg[0], cancel=save_cancelled)
                            if err is _SAVE_CANCELLED:
                                stop = True
                                break
                            if err:
                                evt_q.put(("warning", err))
                if not stop:
                    clock.start()
                    emit()
                continue
            if need is not None and k >= need:
                break

            # ---- obtain the next block (in order), staying responsive to commands
            if w <= 1:
                a = next_a
                b = a + block_size if need is None else min(a + block_size, need)
                blk = pm.bs(a, b)
                next_a = b
            else:
                if pool is None:
                    pool = mp.Pool(w)
                while len(pending) < window and (need is None or next_a < need):
                    a = next_a
                    b = a + block_size if need is None else min(a + block_size, need)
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
                entries[-2:] = [(a1, b2, *pm.merge(tuple(x), tuple(y)))]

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
        if pool is not None:                 # release worker memory before final phase
            pool.close()
            pool.join()
            pool = None
        # Make sure a canonical checkpoint exists before announcing / starting final.
        if not checkpoint():
            raise RuntimeError("no computed state available for the final phase")
        est_ram = estimate_ram_bytes(target)
        if mem_limit_bytes and est_ram and est_ram > mem_limit_bytes:
            clock.stop()
            terminate = True
            evt_q.put(("error", f"سقف حافظه ({mem_limit_bytes / 2**30:.1f} GB) برای مرحله‌ی "
                                "نهایی کافی نیست؛ پیشرفت ذخیره شد."))
            return
        evt_q.put(("phase", "finalizing", eta.final_remaining(clock.now())))
        entries.clear()                      # the checkpoint owns the data from here on

        res_r, res_w = mp.Pipe(duplex=False)
        final_proc = mp.Process(
            target=_final_worker,
            args=(ckpt, target, out_path, meta, k, res_w))
        final_proc.start()
        res_w.close()
        final_result = final_error = None

        def read_final_messages():
            nonlocal final_result, final_error
            while True:
                try:
                    if not res_r.poll():
                        break
                    msg = res_r.recv()
                except (EOFError, OSError):
                    break
                kind = msg[0]
                if kind == "stage":
                    evt_q.put(("stage", msg[1], eta.final_remaining(clock.now())))
                elif kind == "result":
                    final_result = msg[1]
                elif kind == "error":
                    final_error = msg[1]

        while final_result is None and final_error is None:
            read_final_messages()
            if final_result is not None or final_error is not None:
                break
            if not final_proc.is_alive():
                read_final_messages()        # drain anything sent just before exit
                break
            pull()
            while inbox:
                op, *arg = inbox.pop(0)
                if op == "stop":
                    _abort_final_process(final_proc, out_path)
                    terminate = True
                    evt_q.put(("stopped", pm.safe_digits(k)))
                    return
                elif op == "pause":
                    evt_q.put(("warning", "توقف موقت در مرحله‌ی نهایی ممکن نیست؛ "
                                          "برای توقف از دکمه‌ی توقف استفاده کنید."))
                elif op == "save":
                    evt_q.put(("warning", "خروجی نهایی در حال نوشتن است؛ ذخیره‌ی موقت "
                                          "در این مرحله انجام نشد."))
            if not _parent_alive():
                _abort_final_process(final_proc, out_path)
                terminate = True
                try:
                    evt_q.put(("stopped", pm.safe_digits(k)))
                except Exception:               # noqa: BLE001 - parent already gone
                    pass
                return
            time.sleep(0.02)
        try:
            res_r.close()
        except Exception:
            pass
        final_proc.join(5)
        if final_result is None:
            raise RuntimeError(final_error or "final phase process ended unexpectedly")
        ckpt_mod.remove_all(ckpt)             # only after the output is safely on disk
        clock.stop()
        evt_q.put(("done", out_path, target, clock.now(),
                   {"compute_s": eta.compute_end,
                    "extract_s": final_result.get("fold_s", 0.0)
                                 + final_result.get("extract_s", 0.0),
                    "write_s": final_result.get("write_s", 0.0)}))
    except Exception as e:  # report to the GUI instead of crashing silently
        terminate = True
        evt_q.put(("error", repr(e)))
    finally:
        if final_proc is not None and final_proc.is_alive():
            try:
                _abort_final_process(final_proc, out_path)
            except Exception:
                pass
        if pool is not None:
            if terminate:
                pool.terminate()
            else:
                pool.close()
            pool.join()
