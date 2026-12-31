"""Mathematics of the Chudnovsky series: binary splitting, rigorous truncation bound,
and rigorous digit extraction.

Series:   1/pi = 12 * sum_{j>=0} (-1)^j (6j)! (A + B j) / ((3j)! (j!)^3 C^(3j+3/2))
          pi   = 426880 * sqrt(10005) / S,   S = sum_j (-1)^j t_j,   t_j > 0

Error bound (used for term count and for the number of trustworthy digits):
  * |t_j| is strictly decreasing for all j >= 0 (the ratio t_{j+1}/t_j is at most
    ~41 * 1728 / C^3 ~ 2.7e-13 < 1, see ratio check in tests).
  * So S is an alternating series with decreasing terms (Leibniz): after using terms
    0..k-1 the omitted tail has |S - S_k| <= t_k.
  * S >= t_0 - t_1 > 1.359e7, hence the relative error of pi is below t_k / 1.359e7.
  * t_k is evaluated with lgamma in float64. For k <= 1e9 the absolute error of
    log10(t_k) is far below 1e-3, which is covered by the SAFETY_DIGITS margin.
"""
import math

from gmpy2 import mpz, isqrt

A = 13591409
B = 545140134
C = 640320
C3_24 = 10939058860032000          # C^3 / 24
LOG2_10 = 3.3219280948873626
LN10 = math.log(10)
LOG10_S_MIN = math.log10(13591409 - 1)   # lower bound of S (t_0 minus a tiny t_1)
SAFETY_DIGITS = 60                  # margin on top of the analytic bound (see pi_digits)
GUARD_BITS = 96                     # working precision above n*log2(10)
DEFAULT_MAX_BLOCK_TERMS = 16384     # keeps PAUSE/STOP latency around 0.1-0.3 s


# ----------------------------------------------------------------- binary splitting
def bs(a, b, need_p=True):
    """Binary splitting on [a, b). Returns (P, Q, T); P is None when need_p is False.

    need_p=False is valid when this range ends at the LAST term: nothing to its right
    will ever multiply by P, so the final product P1*P2 is skipped.
    """
    if b - a == 1:
        if a == 0:
            P = Q = mpz(1)
        else:
            P = mpz((6 * a - 5) * (2 * a - 1) * (6 * a - 1))
            Q = mpz(a) * a * a * C3_24
        T = P * (A + B * a)
        return (P if need_p else None), Q, (-T if a & 1 else T)
    m = (a + b) // 2
    P1, Q1, T1 = bs(a, m, True)
    P2, Q2, T2 = bs(m, b, need_p)
    return (P1 * P2 if need_p else None), Q1 * Q2, T1 * Q2 + P1 * T2


def merge(x, y, need_p=True):
    """Merge adjacent partial results x (left) and y (right)."""
    P1, Q1, T1 = x
    P2, Q2, T2 = y
    return (P1 * P2 if need_p else None), Q1 * Q2, T1 * Q2 + P1 * T2


# ----------------------------------------------------------------- block planning
def plan_block_size(terms, max_block_terms=DEFAULT_MAX_BLOCK_TERMS):
    """Choose a block size (1..max_block_terms) for ``terms`` total terms.

    The block size is ceil(terms / 2^ceil(log2(ceil(terms / max_block_terms)))).
    Starting from the next power-of-two block count keeps the blocks equal-sized
    (lengths differ by at most one) and close to the cap.  The actual block count
    is at most that power of two but is NOT guaranteed to be a power of two itself
    (e.g. a 5-billion-digit target plans 32767 blocks), so the stack reduction is
    only approximately balanced.  Uniform short blocks still bound PAUSE/STOP
    latency to one block and avoid a tiny unbalanced remainder block.
    """
    if (isinstance(max_block_terms, bool) or not isinstance(max_block_terms, int)
            or not (1 <= max_block_terms <= DEFAULT_MAX_BLOCK_TERMS)):
        raise ValueError(
            f"max_block_terms must be an integer in 1..{DEFAULT_MAX_BLOCK_TERMS}")
    terms = int(terms)
    if terms <= 0:
        return max_block_terms
    nblocks = (terms + max_block_terms - 1) // max_block_terms
    pow2 = 1 << (nblocks - 1).bit_length()
    return max(1, (terms + pow2 - 1) // pow2)


# ----------------------------------------------------------------- error bound
def log10_term(k):
    """log10 of t_k = (6k)! (A+Bk) / ((3k)! (k!)^3 C^(3k))."""
    if k == 0:
        return math.log10(A)
    lg = math.lgamma
    ln = lg(6 * k + 1) - lg(3 * k + 1) - 3 * lg(k + 1) + math.log(A + B * k) \
        - 3 * k * math.log(C)
    return ln / LN10


def log10_rel_error_bound(k):
    """log10 of an upper bound of |pi_k - pi| / pi after using k terms (k >= 1)."""
    return log10_term(k) - LOG10_S_MIN


def safe_digits(k):
    """Number of decimals of pi that are guaranteed correct (truncated) after k terms,
    including SAFETY_DIGITS of margin. 0 if k is too small."""
    if k < 1:
        return 0
    d = math.floor(-log10_rel_error_bound(k)) - SAFETY_DIGITS
    return max(0, d)


def terms_needed(n):
    """Smallest k with safe_digits(k) >= n."""
    if n < 1:
        raise ValueError("n must be >= 1")
    lo, hi = 1, n // 14 + 16          # 14.18 digits/term, so hi is certainly enough
    while safe_digits(hi) < n:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if safe_digits(mid) >= n:
            hi = mid
        else:
            lo = mid + 1
    return lo


# ----------------------------------------------------------------- digit extraction
def pi_digits(Q, T, n, k, stage_cb=None):
    """Return the string '3' + n decimals of pi (truncated, not rounded), computed from
    the final state (Q, T) after k terms, or raise if correctness cannot be certified.

    Certification (all steps exact integer arithmetic):
      sq     = floor(sqrt(10005 * 2^(2 prec)))                 sq <= sqrt(..) < sq+1
      pif    = floor(426880 * sq * Q / T)                      since 426880*Q/T < 0.04
        =>  pi_k * 2^prec  in  [pif, pif + 1.04)
      series truncation moves pi by < pi * 2^prec * delta, delta = bound(k); this is
      required to be < 1 (checked below with the analytic bound), so
        pi * 2^prec  in  (pif - 1, pif + 2.04)  subset of  [pif - ERR, pif + ERR], ERR=4.
      The truncated digits are certified iff floor((pif-ERR)*10^n/2^prec) equals
      floor((pif+ERR)*10^n/2^prec); otherwise precision is raised (max 2 times).

    ``stage_cb`` (optional) is called with 'sqrt', 'div' and 'decimal' as the work
    proceeds, so a GUI can show what the long final phase is doing.  Callers that can
    hand over ownership of Q and T should use pi_digits_owned() instead: it releases
    them before the huge decimal string is allocated, lowering peak memory.
    """
    return pi_digits_owned([Q, T], n, k, stage_cb=stage_cb)


def pi_digits_owned(holder, n, k, stage_cb=None):
    """Like pi_digits(), but takes ``holder = [Q, T]`` and clears it immediately.

    This lets the engine drop its own references to the huge integers before the
    decimal conversion; inside this function Q and T are released as soon as the
    certified fixed-point value has been obtained.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if n > safe_digits(k):
        raise ValueError(f"only {safe_digits(k)} digits are certified after {k} terms; "
                         f"{n} requested")
    Q, T = holder[0], holder[1]
    holder.clear()
    ERR = 4
    prec = int(n * LOG2_10) + GUARD_BITS
    ten_n = None
    for _ in range(3):
        # truncation error of the series, in units of 2^-prec, must be < 1:
        #   pi * 2^prec * 10^(log10_rel_error_bound(k)) < 1
        if prec + math.log2(3.1416) + log10_rel_error_bound(k) * LOG2_10 >= -1:
            raise ArithmeticError("series truncation error not below 2^-prec")
        if ten_n is None:
            ten_n = mpz(10) ** n
        if stage_cb:
            stage_cb("sqrt")
        sq = isqrt(mpz(10005) << (2 * prec))
        if stage_cb:
            stage_cb("div")
        pif = (426880 * sq * Q) // T
        del sq
        X = pif * ten_n
        del pif
        lo = (X - ERR * ten_n) >> prec
        hi = (X + ERR * ten_n) >> prec
        del X
        if lo == hi:
            # Release every large temporary before allocating the decimal string.
            Q = T = None
            ten_n = None
            hi = None
            if stage_cb:
                stage_cb("decimal")
            return str(lo)
        del lo, hi
        prec += 32
    raise ArithmeticError("digits not certifiable at this boundary; increase terms")
