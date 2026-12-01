"""موتور محاسبه‌ی π: الگوریتم Chudnovsky با binary splitting.
- محاسبه به‌صورت بلوک‌های قابل توقف انجام می‌شود.
- هر بلوک بین چند هسته (فرایند) موازی می‌شود.
- وضعیت میانی روی دیسک ذخیره (checkpoint) و از همان‌جا ادامه داده می‌شود.
"""
import json
import os
import pickle
import queue
import time
import multiprocessing as mp

import importlib.metadata as _md

# gmpy2 نسخه‌اش را از متادیتای نصب می‌خواند؛ در فایل exe این متادیتا نیست.
# این patch باید پیش از import gmpy2 اعمال شود.
_orig_version = _md.version


def _patched_version(name, *args, **kwargs):
    if name == "gmpy2":
        return "2.3.2"
    return _orig_version(name, *args, **kwargs)


_md.version = _patched_version

from gmpy2 import mpz, isqrt, to_binary, from_binary

C3_24 = 10939058860032000
TERM_DIGITS = 14          # عدد محافظه‌کارانه‌ی ارقام هر جمله (واقعی ≈ 14.18)
CKPT_INTERVAL = 60.0      # ثانیه بین دو checkpoint خودکار


def bs(a, b):
    """binary splitting برای بازه‌ی [a, b) از سری Chudnovsky."""
    if b - a == 1:
        if a == 0:
            P = Q = mpz(1)
        else:
            P = mpz((6 * a - 5) * (2 * a - 1) * (6 * a - 1))
            Q = mpz(a) * a * a * C3_24
        T = P * (13591409 + 545140134 * a)
        return P, Q, (-T if a & 1 else T)
    m = (a + b) // 2
    P1, Q1, T1 = bs(a, m)
    P2, Q2, T2 = bs(m, b)
    return P1 * P2, Q1 * Q2, T1 * Q2 + P1 * T2


def merge(x, y):
    P1, Q1, T1 = x
    P2, Q2, T2 = y
    return P1 * P2, Q1 * Q2, T1 * Q2 + P1 * T2


def _bs_task(rng):
    return bs(rng[0], rng[1])


def parallel_bs(a, b, pool, workers):
    """بازه را بین workers تکه می‌کند، موازی حساب و به ترتیب ادغام می‌کند."""
    n = b - a
    if pool is None or workers < 2 or n < 20000:
        return bs(a, b)
    cuts = [a + n * i // workers for i in range(workers + 1)]
    parts = pool.map(_bs_task, [(cuts[i], cuts[i + 1]) for i in range(workers)])
    acc = parts[0]
    for p in parts[1:]:
        acc = merge(acc, p)
    return acc


def pi_string(Q, T, n):
    """رشته‌ی '3' + n رقم اعشار از روی حالت (Q, T) تولید می‌کند."""
    m = n + 12  # ارقام محافظ
    prec = int(m * 3.3219280948873626) + 64
    sq = isqrt(mpz(10005) << (2 * prec))           # sqrt(10005) * 2^prec
    pif = (426880 * sq * Q) // T                    # pi * 2^prec
    return str((pif * mpz(10) ** m) >> prec)[: n + 1]


def write_output(path, st, n, meta):
    s = pi_string(st[1], st[2], n)
    with open(path, "w", encoding="ascii", newline="\n", buffering=1 << 20) as f:
        f.write(s[0] + "." + s[1:])
    meta = dict(meta, digits_saved=n, saved_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def save_ckpt(path, target, k, st):
    data = {"target": target, "k": k,
            "P": to_binary(st[0]), "Q": to_binary(st[1]), "T": to_binary(st[2])}
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=4)
    os.replace(tmp, path)


def load_ckpt(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        d = pickle.load(f)
    st = (from_binary(d["P"]), from_binary(d["Q"]), from_binary(d["T"]))
    return d["target"], d["k"], st


def _drain(cmd_q, block):
    cmds = []
    try:
        if block:
            cmds.append(cmd_q.get(timeout=0.5))
        while True:
            cmds.append(cmd_q.get_nowait())
    except queue.Empty:
        pass
    return cmds


def worker(target, ckpt, out_path, cmd_q, evt_q, workers, save_only, meta):
    """اجرا در فرایند جدا تا رابط گرافیکی هیچ‌وقت قفل نشود."""
    pool = None
    try:
        loaded = load_ckpt(ckpt)
        if loaded and loaded[0] != target:
            loaded = None
        k, st = (loaded[1], loaded[2]) if loaded else (0, None)

        if save_only:
            if st is None:
                evt_q.put(("error", "هیچ داده‌ی ذخیره‌شده‌ای برای این هدف پیدا نشد."))
                return
            n = max(0, TERM_DIGITS * k - 20)
            write_output(out_path, st, n, meta)
            evt_q.put(("saved", out_path, n))
            return

        if workers > 1:
            pool = mp.Pool(workers)
        need = None if target is None else target // TERM_DIGITS + 2
        paused, stop, last_ck = False, False, time.time()
        active = 0.0
        evt_q.put(("progress", TERM_DIGITS * k, active, "running"))

        while True:
            for op, *arg in _drain(cmd_q, block=paused):
                if op == "pause":
                    paused = True
                elif op == "resume":
                    paused = False
                elif op == "stop":
                    stop = True
                elif op == "save" and st is not None:
                    n = max(0, TERM_DIGITS * k - 20)
                    write_output(arg[0], st, n, meta)
                    evt_q.put(("saved", arg[0], n))
            if stop:
                if st is not None:
                    save_ckpt(ckpt, target, k, st)
                evt_q.put(("stopped", TERM_DIGITS * k))
                return
            if paused:
                if st is not None:
                    save_ckpt(ckpt, target, k, st)
                evt_q.put(("progress", TERM_DIGITS * k, active, "paused"))
                continue
            if need is not None and k >= need:
                break

            size = max((workers or 1) * 4000, k // 3)
            if need is not None:
                size = min(size, need - k)
            t0 = time.time()
            blk = parallel_bs(k, k + size, pool, workers)
            st = blk if st is None else merge(st, blk)
            k += size
            active += time.time() - t0
            evt_q.put(("progress", TERM_DIGITS * k, active, "running"))
            if time.time() - last_ck > CKPT_INTERVAL:
                save_ckpt(ckpt, target, k, st)
                last_ck = time.time()

        write_output(out_path, st, target, meta)
        if ckpt and os.path.exists(ckpt):
            os.remove(ckpt)
        evt_q.put(("done", out_path, target, active))
    except Exception as e:  # گزارش خطا به رابط، بدون کرش
        evt_q.put(("error", repr(e)))
    finally:
        if pool is not None:
            pool.close()
            pool.join()
