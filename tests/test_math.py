"""Mathematical correctness: exact comparison with the 1,000,000-digit reference file,
rigorous-bound consistency and refusal to over-claim digits."""
import math

import pytest

from conftest import REF_PATH
from pi_math import (bs, log10_term, merge, pi_digits, safe_digits, terms_needed)


@pytest.fixture(scope="module")
def ref():
    with open(REF_PATH, encoding="ascii") as f:
        s = f.read().strip()
    assert len(s) == 1_000_002 and s.startswith("3.1415926535")
    return "3" + s[2:]               # '3' + decimals, same shape as pi_digits()


def compute(n):
    k = terms_needed(n)
    P, Q, T = bs(0, k, need_p=False)
    return pi_digits(Q, T, n, k), k


def test_one_million_digits_exact(ref):
    got, k = compute(1_000_000)
    assert len(got) == 1_000_001
    assert got == ref


@pytest.mark.parametrize("n", [1, 2, 9, 10, 14, 15, 28, 100, 999, 12_345, 100_000])
def test_prefixes_exact(ref, n):
    got, _ = compute(n)
    assert got == ref[: n + 1]


def test_rejects_more_digits_than_certified():
    k = terms_needed(1000)
    P, Q, T = bs(0, k, need_p=False)
    with pytest.raises(ValueError):
        pi_digits(Q, T, safe_digits(k) + 1, k)


def test_terms_needed_is_minimal_and_sufficient():
    for n in (1, 13, 14, 1000, 10**6, 10**9):
        k = terms_needed(n)
        assert safe_digits(k) >= n
        assert k == 1 or safe_digits(k - 1) < n


def test_term_ratio_strictly_below_one():
    """Leibniz requires |t_{j+1}| < |t_j|. Checked on a dense + very sparse sample;
    the analytic bound (<= 1728*41/C^3 ~ 2.7e-13) covers all j."""
    for j in list(range(0, 3000)) + [10**4, 10**5, 10**6, 10**7, 10**8, 10**9]:
        assert log10_term(j + 1) < log10_term(j) - 10


def test_digits_per_term_close_to_theory():
    assert abs(10**9 / terms_needed(10**9) - 14.1816) < 0.01


def test_need_p_false_gives_same_q_t():
    a = bs(0, 500)
    b = bs(0, 500, need_p=False)
    assert b[0] is None and a[1] == b[1] and a[2] == b[2]


def test_merge_equals_direct_split():
    left, right = bs(0, 300), bs(300, 777)
    m = merge(left, right)
    d = bs(0, 777)
    assert m[0] == d[0] and m[1] == d[1] and m[2] == d[2]


def test_independent_agm_matches_reference(ref):
    from reference_agm import pi_digits_agm
    assert pi_digits_agm(50_000) == "3." + ref[1:50_001]
