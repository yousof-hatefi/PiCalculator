"""GPU backend for the pi calculator (Chudnovsky binary splitting on CUDA via CuPy).

Design
------
All large integer arithmetic runs on the GPU in base 256 (one byte per limb):

* multiplication: float64 real FFT convolution (cuFFT) + exact carry propagation
  in int64.  Convolution coefficients stay below 2^45 (the float64 rounding error
  is orders of magnitude below 0.5), so the result is exact.  Products that do not
  fit in one FFT are split into chunks and combined with overlap-add to cap device
  memory.
* carry normalisation, addition, subtraction and shifts are vectorised limb
  operations on the GPU (base-256 carry passes in int64), so results stay exact.
* small products (below GPU_MIN_BYTES or with a tiny factor) are delegated to
  gmpy2 on the CPU, which is faster than launching an FFT there.
* Chudnovsky binary splitting: leaf blocks are evaluated on the CPU with gmpy2;
  upper levels of the balanced splitting tree are merged with GPU big-integer
  arithmetic.
* final phase: sqrt(10005), the division by T and the multiplication by 5^D all
  use Newton iterations / binary exponentiation built from GPU multiplications;
  only the final decimal string conversion is delegated to gmpy2.

Every step keeps generous guard bits (128+ extra binary bits and 20 extra decimal
digits), so the returned decimal string is the exact truncated value of pi.

CuPy needs CUDA runtime/NVRTC/cuFFT libraries; `availability()` reports what is
missing instead of failing at import time.  The rest of the application imports
this module lazily.
"""
import math
import os
import threading
import time

import gmpy2

LOG2_10 = 3.3219280948873626
GUARD_DEC_DIGITS = 20
GUARD_BITS = 128
SQRT_EXTRA_BITS = 128
RECIP_EXTRA_BITS = 64
RECIP_TOP_EXTRA = 96
RECIP_GUARD_BITS = 32

GPU_MIN_BYTES = 512 * 1024     # balanced operands below this use gmpy2 (CPU)
UNBALANCED_MIN = 128 * 1024    # smaller factor -> gmpy2 handles the product
DEFAULT_LEAF_TERMS = 4096      # Chudnovsky terms per CPU leaf block
MAX_TARGET = 10**12 - 1        # same digit limit as app_controller.MAX_TARGET
FFT_COEFF_LIMIT = 1 << 45      # exactness bound for float64 convolution coefficients
DEFAULT_MAX_FFT_LOG2 = 26      # 2^26-point FFT (~2 GB peak per convolution)
MAX_FFT_LOG2_HARD = 26         # larger FFTs become pathologically slow on 8 GB cards

_cp = None
_import_error = None
_lock = threading.Lock()
_max_fft_log2 = None


def _load_cupy():
    """Import CuPy and create the CUDA context on first success.

    Import/driver errors are recorded in ``_import_error`` but not cached as a
    permanent failure: a transient condition (driver still starting, CUDA context
    not ready yet) must be retryable on the next call.
    """
    global _cp, _import_error
    if _cp is not None:
        return _cp
    with _lock:
        if _cp is None:
            try:
                import cupy as cp  # noqa: PLC0415
                cp.cuda.runtime.getDeviceCount()
                cp.zeros(1)                     # force context creation early
            except Exception as exc:            # noqa: BLE001
                _import_error = exc
                return None
            _cp = cp
            _import_error = None
    return _cp


def availability():
    """Return (ok, info) where info describes the CUDA device or the error."""
    cp = _load_cupy()
    if cp is None:
        return False, {"error": str(_import_error) or "CuPy is not installed"}
    try:
        props = cp.cuda.runtime.getDeviceProperties(0)
        free, total = cp.cuda.Device(0).mem_info
        name = props["name"]
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        return True, {
            "name": name,
            "total_gb": round(total / 2**30, 2),
            "free_gb": round(free / 2**30, 2),
            "cc": f"{props['major']}.{props['minor']}",
            "cupy": cp.__version__,
        }
    except Exception as exc:                    # noqa: BLE001
        return False, {"error": str(exc)}


def _physical_free_bytes():
    """Best-effort free VRAM in bytes (nvidia-smi knows about other processes)."""
    try:
        import subprocess  # noqa: PLC0415
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3)
        if out.returncode == 0:
            line = out.stdout.strip().splitlines()[0].strip()
            mib = int(float(line))
            if mib > 0:
                return mib * 1024 * 1024
    except Exception:                           # noqa: BLE001
        pass
    return None


def _max_fft():
    """Largest allowed power-of-two FFT length (free-VRAM aware).

    A valid ``PI_GPU_MAX_FFT_LOG2`` override is re-read on every call instead of
    being cached, so changing it between runs takes effect immediately.  The
    free-VRAM based value is computed once lazily and cached.
    """
    global _max_fft_log2
    env = (os.environ.get("PI_GPU_MAX_FFT_LOG2") or "").strip()
    if env.isdigit():
        return max(18, min(MAX_FFT_LOG2_HARD, int(env)))
    if _max_fft_log2 is None:
        cp = _cp
        log2 = DEFAULT_MAX_FFT_LOG2
        free = _physical_free_bytes()
        if free is None:
            try:
                free, _total = cp.cuda.Device(0).mem_info
                free = int(free * 0.55)       # WDDM may also expose shared RAM
            except Exception:                 # noqa: BLE001
                free = 2 * 1024 ** 3
        # A direct FFT convolution peaks around 20 bytes per FFT point plus
        # ~100 MB overhead; leave the rest of the card to other processes.
        budget = int(0.70 * free) - 100 * 1024 * 1024
        for cand in range(MAX_FFT_LOG2_HARD, 17, -1):
            if 20 * (1 << cand) <= budget:
                log2 = cand
                break
        else:
            log2 = 18
        _max_fft_log2 = log2
    return _max_fft_log2


def _release_pool():
    """Drop cached device blocks (keeps live arrays) to lower peak memory."""
    if _cp is None:
        return
    try:
        _cp.get_default_memory_pool().free_all_blocks()
    except Exception:                           # noqa: BLE001
        pass


# --------------------------------------------------------------------------- bigint
def _is_arr(x):
    return isinstance(x, _cp.ndarray)


def _is_cpu(x):
    return isinstance(x, (int, gmpy2.mpz))


def _mpz(x):
    if isinstance(x, gmpy2.mpz):
        return x
    if isinstance(x, int):
        return gmpy2.mpz(x)
    if x.size == 0:
        return gmpy2.mpz(0)
    return gmpy2.mpz(int.from_bytes(_cp.asnumpy(x).tobytes(), "little"))


def _bytes_len(x):
    if _is_cpu(x):
        return (x.bit_length() + 7) // 8 if x > 0 else 0
    return int(x.size)


def _blen(x):
    if _is_cpu(x):
        return x.bit_length()
    n = int(x.size)
    if n == 0:
        return 0
    return (n - 1) * 8 + int(x[-1]).bit_length()


def _togpu(x):
    cp = _cp
    if isinstance(x, cp.ndarray):
        return x
    nb = _bytes_len(x)
    if nb == 0:
        return cp.empty(0, dtype=cp.uint8)
    if isinstance(x, gmpy2.mpz):
        raw = x.to_bytes(nb, "little")
    else:
        raw = int(x).to_bytes(nb, "little")
    return cp.frombuffer(raw, dtype=cp.uint8).copy()


def _toint(x):
    """Exact Python int value (test/debug helper)."""
    return int(_mpz(x))


def _top_int(x, k=64):
    """Top up to k bits of a non-negative bigint as a Python int."""
    L = _blen(x)
    if L <= k:
        return int(_mpz(x))
    shift = L - k
    if _is_cpu(x):
        return int(x >> shift)
    nb = (L + 7) // 8
    take = (k + 7) // 8 + 1
    raw = _cp.asnumpy(x[max(0, nb - take):nb]).tobytes()
    skip_bits = (nb - len(raw)) * 8
    return int.from_bytes(raw, "little") >> (L - k - skip_bits)


NORM_MAX_PASSES = 32
NORM_PAD = 12          # extra zero limbs for carry/borrow propagation
NORM_CHUNK = 1 << 20   # limbs per chunk in the in-place carry pass


def _normalize(c):
    """Normalise an int64 coefficient array (possibly negative/large) to base-256 bytes."""
    cp = _cp
    c = cp.ascontiguousarray(c, dtype=cp.int64)
    n = int(c.size)
    buf = cp.zeros(n + NORM_PAD, dtype=cp.int64)
    if n:
        buf[:n] = c
    return _normalize_buf(buf)


def _normalize_buf(buf):
    """Normalise a padded int64 base-256 limb buffer in place and return bytes.

    One pass carries 8 bits while walking the buffer in chunks from high limbs
    to low limbs, so only one full-size array plus a small scratch chunk stay
    live: ``buf[i] = (buf[i] & 255) + (buf[i-1] >> 8)``.  Ordinary convolution
    coefficients (< 2^45) finish in 6-7 passes.  If the carry/borrow chain is
    adversarial (e.g. a huge run of 0xFF bytes that only advances one limb per
    pass), an exact CPU fallback finishes the job.
    """
    cp = _cp
    n = int(buf.size)
    if n == 0:
        return cp.empty(0, dtype=cp.uint8)
    for _ in range(NORM_MAX_PASSES):
        if int(buf[-1]) < 0:
            raise ArithmeticError("negative bigint in normalisation")
        if int(buf.max()) <= 255 and int(buf.min()) >= 0:
            last = n
            while last > 0 and int(buf[last - 1]) == 0:
                last -= 1
            if last == 0:
                return cp.empty(0, dtype=cp.uint8)
            return buf[:last].astype(cp.uint8)
        e = n
        while e > 1:
            s = max(1, e - NORM_CHUNK)
            lo = cp.bitwise_and(buf[s:e], 255)
            lo += cp.right_shift(buf[s - 1:e - 1], 8)
            buf[s:e] = lo
            e = s
        buf[:1] = cp.bitwise_and(buf[:1], 255)
    return _normalize_cpu_fallback(buf)


def _normalize_cpu_fallback(c):
    """Exact CPU finish for pathological carry chains (rare; small values left)."""
    import numpy as np

    arr = _cp.asnumpy(c)

    def planes_to_int(a):
        acc = gmpy2.mpz(0)
        for k in range(8):
            part = a >> (8 * k)
            if not part.any():
                break
            plane = (part & 255).astype(np.uint8)
            acc += gmpy2.mpz(int.from_bytes(plane.tobytes(), "little")) << (8 * k)
        return acc

    pos = np.maximum(arr, 0)
    neg = np.maximum(-arr, 0)
    val = planes_to_int(pos) - planes_to_int(neg)
    if val < 0:
        raise ArithmeticError("negative bigint in normalisation")
    if val == 0:
        return _cp.empty(0, dtype=_cp.uint8)
    raw = val.to_bytes((val.bit_length() + 7) // 8, "little")
    return _cp.frombuffer(raw, dtype=_cp.uint8).copy()


def _gpu_mul_small(arr, k):
    cp = _cp
    k = int(k)
    if k == 0 or arr.size == 0:
        return gmpy2.mpz(0)
    n = int(arr.size)
    c = cp.zeros(n + NORM_PAD, dtype=cp.int64)
    c[:n] = arr
    c[:n] *= k
    return _normalize_buf(c)


def _conv_direct(a, b, nfft):
    cp = _cp
    fa = cp.fft.rfft(a.astype(cp.float64), n=nfft)
    fb = cp.fft.rfft(b.astype(cp.float64), n=nfft)
    fa *= fb
    del fb
    c = cp.fft.irfft(fa, n=nfft)
    del fa
    return c


def _gpu_mul(a, b):
    """FFT multiplication of two uint8 limb arrays (little-endian base 256)."""
    cp = _cp
    la, lb = int(a.size), int(b.size)
    if la == 0 or lb == 0:
        return gmpy2.mpz(0)
    need = la + lb - 1
    max_nfft = 1 << _max_fft()
    nfft = 1 << (need - 1).bit_length()
    if nfft <= max_nfft and min(la, lb) * 255 * 255 < FFT_COEFF_LIMIT:
        c = _conv_direct(a, b, nfft)
        ci = cp.zeros(need + NORM_PAD, dtype=cp.int64)
        cp.rint(c[:need], out=c[:need])
        ci[:need] = c[:need]
        del c
    else:
        # Chunked overlap-add: each chunk pair is convolved separately.  With
        # C <= max_nfft / 2 the coefficient bound is C * 255^2 (< 2^45 for any
        # supported FFT size), so the chunked path is always exact.
        C = max_nfft >> 1
        if C * 255 * 255 >= FFT_COEFF_LIMIT:
            raise OverflowError("FFT size too large for exact float64 convolution")
        na = (la + C - 1) // C
        nb = (lb + C - 1) // C
        acc = cp.zeros(need + NORM_PAD, dtype=cp.int64)
        for i in range(na):
            ai = a[i * C:(i + 1) * C]
            for j in range(nb):
                bj = b[j * C:(j + 1) * C]
                ln = int(ai.size + bj.size) - 1
                nf = 1 << (ln - 1).bit_length()
                cc = _conv_direct(ai, bj, nf)
                cp.rint(cc[:ln], out=cc[:ln])
                cci = cc[:ln].astype(cp.int64)
                del cc
                off = (i + j) * C
                acc[off:off + ln] += cci
                del cci
        ci = acc
    return _normalize_buf(ci)


def bmul(a, b):
    """Multiply two non-negative bigints (mpz/int or uint8 CUDA array)."""
    if (_is_cpu(a) and a < 0) or (_is_cpu(b) and b < 0):
        raise ValueError("bmul expects non-negative operands")
    sa, sb = _bytes_len(a), _bytes_len(b)
    if sa == 0 or sb == 0:
        return gmpy2.mpz(0)
    if max(sa, sb) < GPU_MIN_BYTES or min(sa, sb) < UNBALANCED_MIN:
        return _mpz(a) * _mpz(b)
    return _gpu_mul(_togpu(a), _togpu(b))


def bmul_small(a, k):
    k = int(k)
    if k < 0:
        raise ValueError("bmul_small expects a non-negative factor")
    if _is_cpu(a) and a < 0:
        raise ValueError("bmul_small expects a non-negative operand")
    if k == 0 or _bytes_len(a) == 0:
        return gmpy2.mpz(0)
    if _is_cpu(a) or k.bit_length() > 30:
        return _mpz(a) * gmpy2.mpz(k)
    return _gpu_mul_small(a, k)


def _gpu_add(a, b):
    cp = _cp
    n = max(int(a.size), int(b.size))
    c = cp.zeros(n + NORM_PAD, dtype=cp.int64)
    c[:a.size] = a
    c[:b.size] += b
    return _normalize_buf(c)


def _gpu_sub(a, b):
    """a - b (a >= b) using two's-complement byte addition mod 2^(8n).

    Computing limb differences directly would create borrow chains that advance
    one byte per carry pass (O(n) passes for numbers with long 0xFF runs).
    Instead a + (255 - b) + 1 is normalised as a positive sum and the final
    overflow byte (the +2^(8n)) is dropped; carries then resolve in a few passes.
    """
    cp = _cp
    na, nb = int(a.size), int(b.size)
    n = max(na, nb)
    if n == 0:
        return cp.empty(0, dtype=cp.uint8)
    c = cp.zeros(n + NORM_PAD, dtype=cp.int64)
    if na:
        c[:na] = a
    if nb:
        c[:nb] += 255
        c[:nb] -= b
    if nb < n:
        c[nb:n] += 255
    c[0] += 1
    r = _normalize_buf(c)
    if int(r.size) > n:
        return _trim_bytes(r[:n])
    return r


def badd(a, b):
    if _is_cpu(a) and _is_cpu(b):
        return _mpz(a) + _mpz(b)
    return _gpu_add(_togpu(a), _togpu(b))


def bsub(a, b):
    """a - b for a >= b."""
    if _is_cpu(a) and _is_cpu(b):
        return _mpz(a) - _mpz(b)
    return _gpu_sub(_togpu(a), _togpu(b))


def bshl(a, bits):
    bits = int(bits)
    if bits <= 0 or _bytes_len(a) == 0:
        return a
    if _is_cpu(a):
        return _mpz(a) << bits
    cp = _cp
    q, r = divmod(bits, 8)
    if r == 0:
        out = cp.zeros(q + int(a.size), dtype=cp.uint8)
        out[q:] = a
        return out
    arr = a.astype(cp.uint16)
    lo = (arr << r) & 255
    hi = arr >> (8 - r)
    out = cp.zeros(q + int(a.size) + 1, dtype=cp.uint8)
    out[q:q + a.size] |= lo.astype(cp.uint8)
    out[q + 1:q + 1 + a.size] |= hi.astype(cp.uint8)
    return _trim_bytes(out)


def bshr(a, bits):
    bits = int(bits)
    if bits <= 0:
        return a
    if _is_cpu(a):
        return _mpz(a) >> bits
    cp = _cp
    q, r = divmod(bits, 8)
    n = int(a.size)
    if q >= n:
        return gmpy2.mpz(0)
    b = a[q:]
    if r == 0:
        return _trim_bytes(b.copy())
    arr = b.astype(cp.uint16)
    out = arr >> r
    if b.size > 1:
        out[:-1] |= (arr[1:] & ((1 << r) - 1)) << (8 - r)
    return _trim_bytes(out.astype(cp.uint8))


def _trim_bytes(a):
    cp = _cp
    n = int(a.size)
    if n == 0:
        return a
    if int(a[-1]) != 0:
        return a
    idx = cp.flatnonzero(a)
    if int(idx.size) == 0:
        return cp.empty(0, dtype=cp.uint8)
    return a[:int(idx[-1]) + 1].copy()


def bpow_small(base, exp):
    """base**exp for a small int base using bmul (CPU for small, GPU for big)."""
    result = gmpy2.mpz(1)
    b = gmpy2.mpz(int(base))
    e = int(exp)
    while e:
        if e & 1:
            result = bmul(result, b)
        e >>= 1
        if e:
            b = bmul(b, b)
    return result


# --------------------------------------------------------------------------- binary splitting
def _validate_positive_int(name, value, high=None):
    """Strict positive-int validation (bools and floats are rejected)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    if high is not None and value > high:
        raise ValueError(f"{name} must be <= {high}")
    return value


def _leaf_block(a, b):
    import pi_math  # noqa: PLC0415
    return pi_math.bs(a, b)


def _bs_chunk(args):
    return _leaf_block(*args)


def _binary_split(terms, leaf_terms=DEFAULT_LEAF_TERMS, progress=None, cancel=None, pool=None):
    """Balanced binary splitting of terms [0, terms); returns (Q, T).

    Leaf blocks are evaluated on the CPU with gmpy2; upper merges use GPU bigints
    once operands grow past GPU_MIN_BYTES.  An odd leaf size is rounded up to an
    even one so every leaf starts at an even term index: each leaf's T is then the
    partial sum of an alternating decreasing series starting with a positive term
    and stays non-negative, which the unsigned GPU bigint representation requires.
    """
    _validate_positive_int("terms", terms)
    _validate_positive_int("leaf_terms", leaf_terms)
    leaf_terms += leaf_terms & 1              # even leaf size -> even leaf starts
    ranges = [(i, min(i + leaf_terms, terms)) for i in range(0, terms, leaf_terms)]
    n = len(ranges)
    if progress:
        progress("split", 0.0)
    vals = []
    if pool is not None and n > 2:
        step = max(1, n // 64)
        it = pool.imap(_bs_chunk, ranges, chunksize=step)
        for idx, v in enumerate(it):
            vals.append(v)
            if cancel and cancel():
                raise Cancelled()
            if progress and (idx % 4 == 0 or idx + 1 == n):
                progress("split", 0.32 * (idx + 1) / n)
    else:
        for idx, (a, b) in enumerate(ranges):
            if cancel and cancel():
                raise Cancelled()
            vals.append(_leaf_block(a, b))
            if progress and (idx % 4 == 0 or idx + 1 == n):
                progress("split", 0.32 * (idx + 1) / n)
    level = 0
    while len(vals) > 1:
        level += 1
        nxt = []
        last = len(vals)
        i = 0
        while i + 1 < last:
            P1, Q1, T1 = vals[i]
            P2, Q2, T2 = vals[i + 1]
            if last == 2:
                T = badd(bmul(T1, Q2), bmul(P1, T2))
                Q = bmul(Q1, Q2)
                nxt.append((None, Q, T))
            else:
                T = badd(bmul(T1, Q2), bmul(P1, T2))
                Q = bmul(Q1, Q2)
                P = bmul(P1, P2)
                nxt.append((P, Q, T))
            vals[i] = vals[i + 1] = None
            i += 2
        if i < last:
            nxt.append(vals[i])
        vals = nxt
        if cancel and cancel():
            raise Cancelled()
        _release_pool()
        if progress:
            progress("split", 0.32 + 0.23 * (1.0 - 1.0 / (1 << level)))
    _, Q, T = vals[0]
    if progress:
        progress("split", 0.55)
    return Q, T


# --------------------------------------------------------------------------- final phase
class Cancelled(Exception):
    pass


def _sqrt10005(prec_bits, progress=None, cancel=None):
    """Return (S, p) with S ~= sqrt(10005) * 2^p and p >= prec_bits."""
    p = 64
    S0 = math.isqrt(10005 << (2 * p))
    Y = gmpy2.mpz((1 << (2 * p)) // S0)          # ~ 2^p / sqrt(10005)
    while p < prec_bits:
        if cancel and cancel():
            raise Cancelled()
        t = min(2 * p, prec_bits)
        Ye = bshl(Y, t - p)                      # scale 2^t
        sq = bmul(Ye, Ye)                        # scale 2^(2t)
        bracket = bsub(bshl(3, 2 * t), bmul_small(sq, 10005))
        del sq
        prod = bmul(Ye, bracket)
        del bracket
        Y = bshr(prod, 2 * t + 1)                # scale 2^t
        del prod, Ye
        _release_pool()
        p = t
        if progress:
            progress("sqrt", p / max(1, prec_bits))
    S = bmul_small(Y, 10005)
    return S, p


def _reciprocal(Ttop, t_bits, progress=None, cancel=None):
    """Return (X, q) with X ~= 2^(L + q) / Ttop for L = bitlen(Ttop).

    X is computed to ``q = t_bits + RECIP_GUARD_BITS`` fractional bits using the
    error form of Newton's iteration:
        e = 2^(L+q) - T*X             (0 <= e < T, only L bits)
        X' = (X << d) + (X*e) >> (L + q - d),   d = p2 - p
    where the nominal precision p doubles per step while X keeps
    q = p + RECIP_GUARD_BITS bits, so rounding (1 ulp) never accumulates.
    """
    L = _blen(Ttop)
    G = RECIP_GUARD_BITS
    p = 64
    q = p + G
    k = min(128, L)
    top = _top_int(Ttop, k)
    # (top + 1) in the denominator guarantees a strict underestimate of 2^(L+q)/Ttop.
    X = gmpy2.mpz((1 << (q + k)) // (top + 1))
    while p < t_bits:
        if cancel and cancel():
            raise Cancelled()
        p2 = min(2 * p, t_bits)
        delta = p2 - p
        # Truncating Ttop to Kcut bits (Kcut > p2 with guard) is enough for
        # this iteration's precision: the truncation error contributes only
        # ~X/2^Kcut to e, far below the correction's target resolution.  This
        # keeps early iterations tiny instead of multiplying by the full Ttop.
        Kcut = min(L, p2 + RECIP_TOP_EXTRA)
        Tcut = Ttop if Kcut >= L else bshr(Ttop, L - Kcut)
        tx = bmul(Tcut, X)                       # ~= 2^(Kcut+q)
        e = bsub(bshl(1, Kcut + q), tx)          # 0 <= e < Tcut, Kcut bits
        del tx, Tcut
        corr = bshr(bmul(X, e), Kcut + q - delta)
        del e
        X = badd(bshl(X, delta), corr)
        del corr
        _release_pool()
        p = p2
        q = p + G
        if progress:
            progress("div", p / max(1, t_bits))
    return X, q


def bits_for_digits(digits):
    return int(math.ceil((digits + GUARD_DEC_DIGITS) * LOG2_10)) + GUARD_BITS


def big_to_decimal(x):
    """Convert a big integer (mpz/int or uint8 CUDA array) to its decimal string."""
    z = _mpz(x)
    if z == 0:
        return "0"
    return gmpy2.digits(z, 10)


def decimal_digits(x):
    return big_to_decimal(x)


def estimate_resources(target, existing_bytes=0):
    """Rough peak resource estimates (GiB) for a GPU run of `target` decimals.

    ``existing_bytes`` accounts for an output (and its metadata) already present at
    the destination: an atomic overwrite keeps the old files until the new ones are
    ready, so both generations coexist at peak disk usage.
    """
    t = max(0, int(target or 0))
    old = max(0, int(existing_bytes or 0))
    return {
        # Calibrated on the benchmark worker: CPU leaves, merge temporaries and
        # the single-process gmpy2 decimal conversion dominate (RSS ~0.86 GB at
        # 10M, ~2.3 GB at 50M, ~4.2 GB at 100M digits).
        "ram_gb": 0.5 + t * 40.0 / 2**30,
        # cuFFT buffers + staging; FFT size is capped (2^26) and memory-heavy
        # products fall back to chunked overlap-add.  Observed peaks under
        # concurrent GPU load reached ~1.0 GB (10M), ~4.5 GB (50M), ~5.0 GB (100M).
        "vram_gb": 0.5 + min(4.5, t * 4.5e-8),
        # only the final output file and its metadata (no checkpoint in GPU mode),
        # plus any existing destination files that stay intact until commit
        "disk_gb": t * 1.2 / 2**30 + 2.0 / 2**10 + old / 2**30,
    }


def compute_pi_digits(digits, progress=None, cancel=None, leaf_terms=DEFAULT_LEAF_TERMS,
                      leaf_pool=None):
    """Compute floor(pi * 10**digits) and return its decimal string (digits+1 chars).

    ``progress(stage, fraction)`` is called at coarse checkpoints; ``cancel()`` is
    polled between steps and raises Cancelled when it returns True.  Arguments are
    validated before CUDA/CuPy is imported or touched.
    """
    _validate_positive_int("digits", digits, MAX_TARGET)
    _validate_positive_int("leaf_terms", leaf_terms)
    cp = _load_cupy()
    if cp is None:
        raise RuntimeError(f"CUDA/CuPy is unavailable: {_import_error}")
    import pi_math  # noqa: PLC0415
    terms = pi_math.terms_needed(digits)

    def report(stage, frac):
        if progress:
            progress(stage, max(0.0, min(1.0, float(frac))))

    report("split", 0.0)
    Q, T = _binary_split(terms, leaf_terms=leaf_terms,
                         progress=lambda s, f: report(s, f), cancel=cancel, pool=leaf_pool)
    report("split", 0.55)
    _release_pool()

    P2 = bits_for_digits(digits)
    P_S = P2 + SQRT_EXTRA_BITS
    report("sqrt", 0.56)
    S, p_s = _sqrt10005(P_S, progress=lambda s, f: report(s, 0.56 + 0.12 * f), cancel=cancel)
    report("sqrt", 0.68)
    _release_pool()

    # N = 426880 * sqrt(10005) * Q   (scaled by 2^p_s through S)
    N = bmul(Q, S)
    del Q, S
    N = bmul_small(N, 426880)
    _release_pool()

    # Only the top ~P_S bits of N = 426880*sqrt(10005)*Q are needed: dropping its
    # low (L0 - 64) bits changes W by < 2^-63, far below the working precision.
    L0 = _blen(T)
    a = max(0, L0 - 64)
    Ntop = bshr(N, a)
    del N

    # Truncated reciprocal: only the top K bits of T matter for t_bits of precision.
    report("div", 0.70)
    t_bits = P2 + RECIP_EXTRA_BITS
    K = min(L0, t_bits + RECIP_TOP_EXTRA)
    Ttop = T if K >= L0 else bshr(T, L0 - K)
    del T
    X, q_bits = _reciprocal(Ttop, t_bits,
                            progress=lambda s, f: report(s, 0.70 + 0.16 * f), cancel=cancel)
    del Ttop
    _release_pool()
    # X ~= 2^(L0 + q_bits) / T (relative error <= 2^-(t_bits+guard) + 2^-(t_bits+95))
    W = bshr(bmul(Ntop, X), L0 + q_bits - a)
    del Ntop, X
    W2 = bshr(W, p_s - P2)                      # pi * 2^P2 (with tiny error)
    del W
    _release_pool()

    report("decimal", 0.86)
    # floor(pi * 10^D) = floor(W2 * 5^D / 2^(P2 - D)); 10^D = 2^D * 5^D
    five_d = bpow_small(5, digits)
    Z = bshr(bmul(W2, five_d), P2 - digits)
    del W2, five_d
    _release_pool()
    report("decimal", 0.95)
    text = big_to_decimal(Z)
    del Z
    report("decimal", 1.0)
    if len(text) < digits + 1:
        text = text.zfill(digits + 1)
    if len(text) != digits + 1 or not text.startswith("3"):
        raise ArithmeticError(f"unexpected decimal result for {digits} digits: len={len(text)}")
    return text


def compute_pi_string(digits, progress=None, cancel=None, leaf_terms=DEFAULT_LEAF_TERMS,
                      leaf_pool=None):
    """Return the classic '3.' + digits string (matching pi_math.pi_digits)."""
    text = compute_pi_digits(digits, progress=progress, cancel=cancel,
                             leaf_terms=leaf_terms, leaf_pool=leaf_pool)
    return text[0] + "." + text[1:]


# --------------------------------------------------------------------------- GUI worker
def worker(target, ckpt, out_path, cmd_q, evt_q, workers=1, save_only=False, meta=None,
           mem_limit_bytes=None, block_terms=0, legacy_ckpt=None):
    """GPU worker process with the same queue/event protocol as pi_engine.worker.

    Stateless: there is no checkpoint, pause/resume or intermediate save; the big
    integers never leave the worker process.  Supported commands: ('stop',).
    Events: init, stage, progress, eta, warning, stopped, done, error.
    """
    import multiprocessing as mp

    stop = {"flag": False}
    t0 = time.perf_counter()
    harness = {"cmd_q": cmd_q, "evt_q": evt_q, "stop": stop, "t0": t0}

    def emit(evt):
        try:
            evt_q.put(evt)
        except Exception:                       # noqa: BLE001
            pass

    def poll_commands():
        q = cmd_q
        if q is None:
            return
        while True:
            try:
                cmd = q.get_nowait()
            except Exception:                   # queue.Empty / closed pipe  # noqa: BLE001
                break
            if not cmd:
                continue
            op = cmd[0]
            if op == "stop":
                stop["flag"] = True
            elif op == "pause":
                emit(("warning", "توقف موقت در حالت GPU پشتیبانی نمی‌شود؛ از «توقف» استفاده کنید."))
            elif op == "save":
                emit(("warning", "ذخیره‌ی خروجی میانی در حالت GPU پشتیبانی نمی‌شود؛ "
                                 "نتیجه فقط در پایان محاسبه ذخیره می‌شود."))
            elif op == "resume":
                pass

    def cancelled():
        poll_commands()
        if stop["flag"]:
            return True
        try:
            parent = mp.parent_process()
            if parent is not None and not parent.is_alive():
                stop["flag"] = True
                return True
        except Exception:                       # noqa: BLE001
            pass
        return False

    try:
        if save_only:
            emit(("error", "ذخیره‌ی خروجی میانی در حالت GPU پشتیبانی نمی‌شود "
                           "(حالت GPU checkpoint ندارد)."))
            return
        if target is None:
            emit(("error", "حالت نامحدود در بک‌اند GPU پشتیبانی نمی‌شود؛ تعداد ارقام را مشخص کنید."))
            return
        if isinstance(target, bool) or not isinstance(target, int):
            emit(("error", "تعداد ارقام نامعتبر است؛ یک عدد صحیح مثبت وارد کنید."))
            return
        if target < 1:
            emit(("error", "تعداد ارقام باید حداقل ۱ باشد."))
            return
        if target > MAX_TARGET:
            emit(("error", "تعداد ارقام از حداکثر پشتیبانی‌شده (۹۹۹٬۹۹۹٬۹۹۹٬۹۹۹) بیشتر است."))
            return
        if block_terms is None:
            block_terms = 0
        if isinstance(block_terms, bool) or not isinstance(block_terms, int) or block_terms < 0:
            emit(("error", "تعداد ترم هر برگ محاسبه (block_terms) نامعتبر است."))
            return
        ok, info = availability()
        if not ok:
            emit(("error", "موتور GPU در دسترس نیست: "
                           + str(info.get("error") or "CUDA/CuPy یافت نشد")))
            return
        if not isinstance(meta, dict):
            meta = {}
        emit(("init", {"workers": 1, "block_size": 0, "k": 0, "resumed": False,
                       "backend": "gpu", "device": info.get("name"),
                       "max_fft_log2": _max_fft()}))
        state = {"stage": None, "frac": 0.0, "last_emit": 0.0}

        def progress(stage, frac):
            frac = max(0.0, min(1.0, float(frac)))
            now = time.perf_counter()
            active = now - t0
            new_stage = stage != state["stage"]
            if not new_stage and now - state["last_emit"] < 0.35 and frac - state["frac"] < 0.01:
                return
            if new_stage:
                state["stage"] = stage
                emit(("stage", stage))
            state["frac"] = frac
            state["last_emit"] = now
            rem = active * (1.0 - frac) / frac if frac > 0.02 else None
            emit(("eta", rem, frac, "compute"))
            emit(("progress", 0, active, "running", frac))

        import pi_math  # noqa: PLC0415
        terms = pi_math.terms_needed(target)
        leaf_terms = block_terms if block_terms and block_terms > 0 else DEFAULT_LEAF_TERMS
        pool = None
        if block_terms <= 0 and terms >= 300_000:
            # Parallel CPU leaf evaluation (spawn) for large targets: the balanced
            # tree's leaves are independent and gmpy2 work is CPU-bound.
            try:
                import psutil  # noqa: PLC0415
                phys = psutil.cpu_count(logical=False) or 0
                procs = min(6, max(1, phys or (os.cpu_count() or 1)))
                if procs >= 2:
                    ctx = mp.get_context("spawn")
                    pool = ctx.Pool(processes=procs)
                    leaf_terms = 8192
            except Exception:               # noqa: BLE001 - fall back to serial leaves
                pool = None
                leaf_terms = DEFAULT_LEAF_TERMS
        try:
            text = compute_pi_digits(target, progress=progress, cancel=cancelled,
                                     leaf_terms=leaf_terms, leaf_pool=pool)
        finally:
            if pool is not None:
                try:
                    pool.terminate()
                    pool.join()
                except Exception:               # noqa: BLE001
                    pass
        if cancelled():
            emit(("stopped", 0))
            return
        import pi_io  # noqa: PLC0415
        t_write = time.perf_counter()
        emit(("stage", "write"))
        emit(("progress", 0, t_write - t0, "running", 0.99))
        out_meta = dict(meta, terms=pi_math.terms_needed(target), certified=True,
                        backend="gpu", gpu=info.get("name"))
        try:
            pi_io.write_pi_output(out_path, text, out_meta, cancel=cancelled)
        except pi_io.OutputCancelled:
            emit(("stopped", 0))
            return
        del text
        t_end = time.perf_counter()
        emit(("done", out_path, target, t_end - t0,
              {"compute_s": t_write - t0, "extract_s": 0.0,
               "write_s": t_end - t_write, "backend": "gpu",
               "device": info.get("name")}))
    except Cancelled:
        emit(("stopped", 0))
    except BaseException as exc:                # noqa: BLE001 - report instead of dying silently
        emit(("error", repr(exc)))


def _cli(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Compute pi on the GPU (CUDA/CuPy).")
    ap.add_argument("digits", type=int, help="number of decimal digits")
    ap.add_argument("--out", help="write '3.xxxx' + meta.json atomically to this path")
    ap.add_argument("--leaf-terms", type=int, default=DEFAULT_LEAF_TERMS)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    try:
        _validate_positive_int("digits", args.digits, MAX_TARGET)
        _validate_positive_int("leaf_terms", args.leaf_terms)
    except ValueError as exc:
        ap.error(str(exc))
    t0 = time.monotonic()
    last = [None]

    def progress(stage, frac):
        if args.quiet:
            return
        key = (stage, round(frac, 2))
        if key != last[0]:
            last[0] = key
            print(f"[{time.monotonic() - t0:6.2f}s] {stage:8s} {frac * 100:5.1f}%", flush=True)

    text = compute_pi_digits(args.digits, progress=progress, leaf_terms=args.leaf_terms)
    dt = time.monotonic() - t0
    if args.out:
        import pi_io
        import pi_math
        pi_io.write_pi_output(args.out, text, {
            "target_digits": args.digits, "terms": pi_math.terms_needed(args.digits),
            "certified": True, "backend": "gpu",
            "algorithm": "Chudnovsky + GPU FFT bigints (CuPy/CUDA)"})
    print(f"pi to {args.digits} digits computed on GPU in {dt:.2f}s: "
          f"{text[:1]}.{text[1:11]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
