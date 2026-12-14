"""The two dynamic programs behind kstied.ks_2samp.

Both work on the blocks of the sorted pooled sample (a block = all pooled observations with one value) and on the
integer form of the statistic. With i values of x and j = c - i values of y among the first c pooled values,

    F_x - F_y = i/m - j/n = (i*N - c*m) / (m*n),    N = m + n,

so the observed statistic is an integer S (two-sided: max |i*N - c*m|; "greater": max (i*N - c*m); "less":
max (c*m - i*N); the maximum is taken over the block ends only). A split of the pooled sample into x and y is
counted when its statistic, taken the same way, is >= S. The p-value is the fraction of the C(N, m) splits that
are counted. Both programs walk through the pooled sample, keep the splits whose statistic has not yet reached S
(grouped by i), and remove a group at the first block end where it reaches S. The p-value is the total that was
removed.

removed_mass_float: probabilities in float64. Position by position, the next pooled value belongs to x with
probability (m - i) / (N - c); this is the uniform distribution over all splits. Removal only at block ends.
removed_count_exact: Python integers. A block of t tied values moves i to i + a in C(t, a) ways; a group removed
after c values with i of them in x stands for its count times C(N - c, m - i) complete splits. The counts are
exact and the p-value is Fraction(removed, C(N, m)).
"""
import math
from fractions import Fraction

import numpy as np

UNIT_ROUNDOFF = 2.0 ** -53
ABSOLUTE_FLOOR = 1e-300
MODES = ("two-sided", "greater", "less")
_MIRROR = {"two-sided": "two-sided", "greater": "less", "less": "greater"}


def relative_error_bound(N):
    """Bound on |p_float - p| / p for a pooled size N (valid while the absolute term 1e-300 is negligible).

    Each of the N steps makes a rounding error in a transition probability (one division of exact integers), in a
    product and, for entries with two predecessors, in one sum: at most 3 roundings per step on every path; the
    final math.fsum adds one more. All terms are positive, so the computed p-value is the exact one with every path term multiplied by
    at most 3N + 1 factors (1 + d), |d| <= u = 2**-53. That gives the classical bound gamma_k = k u / (1 - k u)
    with k = 3N + 1. Values below the normal range (2**-1022) can lose their relative accuracy; together they
    move the result by less than ABSOLUTE_FLOOR = 1e-300 (at most 3 N (min(m, n) + 1) operations, each off by at
    most 2**-1075 in absolute terms, and the transition weights sum to 1).
    """
    k = 3 * N + 1
    return k * UNIT_ROUNDOFF / (1.0 - k * UNIT_ROUNDOFF)


def _hit(i, c, N, m, S, mode):
    v = i * N - c * m
    if mode == "two-sided":
        return np.abs(v) >= S
    if mode == "greater":
        return v >= S
    return -v >= S


def removed_mass_float(blocks, m, n, S, mode):
    """p-value in float64 (see relative_error_bound). blocks: tie-block sizes in pooled sorted order."""
    if m > n:                     # keep the state vector short: count y instead of x, mirror the direction
        return removed_mass_float(blocks, n, m, S, _MIRROR[mode])
    N = m + n
    i = np.arange(m + 1, dtype=np.int64)
    fi = i.astype(np.float64)
    m_minus_i = float(m) - fi                      # exact small integers
    v = np.zeros(m + 1, dtype=np.float64)
    v[0] = 1.0
    lo = hi = 0                                    # v is zero outside lo..hi (skipping zeros changes no rounding)
    removed = []
    c = 0
    for t in blocks:
        for _ in range(t):
            r = float(N - c)
            top = min(hi + 1, m)
            w = v[lo:top + 1]
            px = m_minus_i[lo:top + 1] / r         # next pooled value is in x
            py = (float(n - c) + fi[lo:top + 1]) / r   # next pooled value is in y: (n - (c - i)) / (N - c)
            new = w * py
            new[1:] += w[:-1] * px[:-1]
            v[lo:top + 1] = new
            hi = top
            c += 1
        w = v[lo:hi + 1]                           # a view: zeroing w zeroes v
        hit = _hit(i[lo:hi + 1], c, N, m, S, mode)
        if hit.any():
            vals = w[hit]
            removed.extend(vals[vals != 0.0].tolist())
            w[hit] = 0.0
        nz = np.flatnonzero(w)
        if nz.size == 0:                           # everything removed
            break
        lo, hi = lo + int(nz[0]), lo + int(nz[-1])
    p = math.fsum(removed)
    return min(max(p, 0.0), 1.0)


def removed_count_exact(blocks, m, n, S, mode):
    """Number of splits (of C(m + n, m)) whose statistic is >= S, with Python integers."""
    N = m + n
    v = [0] * (m + 1)
    v[0] = 1
    removed = 0
    c = 0
    for t in blocks:
        binom = [math.comb(t, a) for a in range(t + 1)]
        new = [0] * (m + 1)
        for i in range(max(0, c - n), min(c, m) + 1):
            vi = v[i]
            if not vi:
                continue
            a_lo = max(0, c + t - n - i)           # y can take at most n values in all
            a_hi = min(t, m - i)
            for a in range(a_lo, a_hi + 1):
                new[i + a] += vi * binom[a]
        c += t
        v = new
        for i in range(max(0, c - n), min(c, m) + 1):
            if v[i]:
                d = i * N - c * m
                reached = abs(d) >= S if mode == "two-sided" else (d >= S if mode == "greater" else -d >= S)
                if reached:                        # every completion of these prefixes is a counted split
                    removed += v[i] * math.comb(N - c, m - i)
                    v[i] = 0
    total = math.comb(N, m)
    if removed + sum(v) != total:                  # every split is either removed or still kept
        raise AssertionError("internal count mismatch")
    return removed


def pvalue_fraction(blocks, m, n, S, mode):
    return Fraction(removed_count_exact(blocks, m, n, S, mode), math.comb(m + n, m))
