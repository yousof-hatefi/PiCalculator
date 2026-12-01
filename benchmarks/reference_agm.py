"""Independent pi reference: Gauss-Legendre (AGM) in integer fixed-point arithmetic.

Shares NO algorithmic code with the Chudnovsky engine (different series, different
sqrt usage), so agreement of the two is a strong cross-check. It is still a numerical
comparison, not a mathematical proof.
"""
from gmpy2 import mpz, isqrt

# First 100 decimals of pi (well-known constant) used as a sanity anchor.
PI_100 = ("3.14159265358979323846264338327950288419716939937510"
          "58209749445923078164062862089986280348253421170679")


def pi_digits_agm(n, guard_bits=256):
    """Return '3.' + n decimals (truncated) using Gauss-Legendre."""
    prec = int(n * 3.3219280948873626) + guard_bits
    one = mpz(1) << prec
    a = one
    b = isqrt(one * one >> 1)           # 1/sqrt(2), scale one
    t = one >> 2
    p = 1
    while True:
        an = (a + b) >> 1
        if abs(a - b) < 4:              # converged to working precision
            break
        b = isqrt(a * b)
        d = a - an
        t -= (p * d * d) >> prec
        a = an
        p <<= 1
    pi_fixed = ((a + b) * (a + b)) // (4 * t)   # (scale one^2)/(scale one) = scale one
    s = str((pi_fixed * mpz(10) ** (n + 5)) >> prec)[: n + 1]
    return s[0] + "." + s[1:]


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    r = pi_digits_agm(n)
    print(r[:60], "...", r[-20:])
    k = min(len(r), len(PI_100))
    print("matches known decimals:", r[:k] == PI_100[:k])
