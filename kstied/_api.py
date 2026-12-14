"""Public functions: ks_2samp (exact permutation p-value, ties allowed) and permutation_pvalue_bruteforce."""
import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Union

import numpy as np

from ._core import ABSOLUTE_FLOOR, MODES, pvalue_fraction, relative_error_bound, removed_mass_float

EXACT_MODES = ("float", "fraction")


@dataclass(frozen=True)
class KSResult:
    """Result of kstied.ks_2samp. Unpacks like scipy's result: ``statistic, pvalue = ks_2samp(x, y)``.

    statistic           D (two-sided), D+ ("greater") or D- ("less"): the exact value, rounded once to float64.
                        scipy.stats.ks_2samp subtracts two rounded fractions, so its statistic can differ from
                        this one in the last digits (see README, Use)
    pvalue              exact permutation p-value: float, or fractions.Fraction with exact="fraction"
    statistic_location  the smallest pooled value at which the statistic is attained
    statistic_sign      +1 if the statistic is F_x - F_y there, -1 if it is F_y - F_x (scipy's convention);
                        +1 for "two-sided" when D+ and D- are exactly equal
    alternative         "two-sided", "less" or "greater"
    n_distinct          number of distinct values in the pooled sample (= number of tie blocks)
    n_tied              number of pooled observations whose value occurs more than once (0 = no ties)
    rel_error_bound     bound on |pvalue - exact| / exact for exact="float" (see README); 0.0 for "fraction"
    """
    statistic: float
    pvalue: Union[float, Fraction]
    statistic_location: Any
    statistic_sign: int
    alternative: str
    n_distinct: int
    n_tied: int
    rel_error_bound: float

    def __iter__(self):
        return iter((self.statistic, self.pvalue))


def _sample(a, name):
    if isinstance(a, (str, bytes)):
        raise TypeError(f"{name} must be a 1-D array of real numbers, not a string")
    arr = np.asarray(a)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D; got an array with {arr.ndim} dimension(s)")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if arr.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numbers (int or float); got dtype {arr.dtype}")
    if arr.dtype.kind == "f":
        if np.isnan(arr).any():
            raise ValueError(f"{name} contains NaN; remove or impute missing values first")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains inf; all values must be finite")
    return arr


def _alternative(alternative):
    if alternative not in MODES:
        raise ValueError(f"alternative must be one of {MODES}; got {alternative!r}")
    return alternative


def _pooled(x, y):
    """Distinct pooled values (sorted) and, at the end of each block, how many x and y values are <= it."""
    # ints with ints keep their integer type (exact ties); anything with a float is compared as float64 (or as
    # the common float type when both are floats), which is also how numpy and scipy compare mixed input
    dtype = np.result_type(x.dtype, y.dtype)
    if dtype.kind not in "iuf":                          # e.g. int64 with uint64 gives float64 already
        dtype = np.dtype(np.float64)
    xs = np.sort(x.astype(dtype, copy=False))
    ys = np.sort(y.astype(dtype, copy=False))
    vals = np.unique(np.concatenate([xs, ys]))
    cx = np.searchsorted(xs, vals, side="right").astype(np.int64)
    cy = np.searchsorted(ys, vals, side="right").astype(np.int64)
    return vals, cx, cy


def _observed(vals, cx, cy, m, n, mode):
    """Integer statistic S (in units of 1 / (m n)), the float statistic, its location and its sign.

    With i values of x and j values of y at or below a pooled value, F_x - F_y = (i n - j m) / (m n). The largest
    and the smallest difference are found on these integers, so equal differences are seen as equal, and the float
    statistic is S / (m n) rounded once (Python's integer division is correctly rounded).
    """
    N = m + n
    d_int = [int(a) * N - (int(a) + int(b)) * m for a, b in zip(cx, cy)]      # = i n - j m; 0 at the last value
    order = range(len(d_int))
    k_max = max(order, key=d_int.__getitem__)                                # first pooled value with the largest d
    k_min = min(order, key=d_int.__getitem__)                                # first pooled value with the smallest d
    d_plus, d_minus = d_int[k_max], -d_int[k_min]                            # both >= 0
    if mode == "less" or (mode == "two-sided" and d_minus > d_plus):
        S, loc, sign = d_minus, vals[k_min], -1
    else:
        S, loc, sign = d_plus, vals[k_max], 1
    return S, S / (m * n), loc, sign


def ks_2samp(x, y, alternative="two-sided", exact="float"):
    """Two-sample Kolmogorov-Smirnov test with the exact permutation p-value, correct when the data have ties.

    x, y         1-D arrays of real, finite numbers (sizes m and n). NaN or inf raise ValueError.
    alternative  "two-sided" (default), "less" or "greater", with the meaning of scipy.stats.ks_2samp:
                 "greater": statistic D+ = max(F_x - F_y); "less": D- = max(F_y - F_x); "two-sided": max |F_x - F_y|.
    exact        "float" (default): float64, relative error at most result.rel_error_bound (3N+1 units of
                 2**-53 for N = m + n) whenever the p-value is above about 1e-280; "fraction": exact
                 fractions.Fraction with Python integers (slower: use for checking, up to a few hundred per sample).

    The p-value is the fraction of the C(m + n, m) ways to split the pooled sample into groups of sizes m and n
    whose statistic is at least the observed one; F_x and F_y are compared at the end of each block of tied values
    only. Without ties it equals the exact p-value of the classical test.
    """
    x = _sample(x, "x")
    y = _sample(y, "y")
    mode = _alternative(alternative)
    if exact not in EXACT_MODES:
        raise ValueError(f"exact must be one of {EXACT_MODES}; got {exact!r}")
    m, n = int(x.size), int(y.size)
    vals, cx, cy = _pooled(x, y)
    S, stat, loc, sign = _observed(vals, cx, cy, m, n, mode)
    counts = np.diff(cx + cy, prepend=0)
    blocks = [int(t) for t in counts]
    n_tied = int(counts[counts > 1].sum())
    N = m + n
    if exact == "fraction":
        p = Fraction(1) if S <= 0 else pvalue_fraction(blocks, m, n, S, mode)
        bound = 0.0
    else:
        p = 1.0 if S <= 0 else removed_mass_float(blocks, m, n, S, mode)
        bound = relative_error_bound(N)
    loc = loc.item() if hasattr(loc, "item") else loc
    return KSResult(stat, p, loc, sign, mode, int(vals.size), n_tied, bound)


def _block_ends(x, y):
    vals, cx, cy = _pooled(x, y)
    return cx + cy


def permutation_pvalue_bruteforce(x, y, alternative="two-sided", max_splits=2_000_000):
    """Exact permutation p-value by full enumeration of all C(m + n, m) splits, as a fractions.Fraction.

    Independent of the dynamic program in ks_2samp: every split of the pooled sample is listed, its empirical
    distribution functions are compared at the end of every block of tied values (integers i*n - j*m, never floats),
    and the splits whose statistic is >= the observed one are counted. For tiny samples only (max_splits).
    """
    x = _sample(x, "x")
    y = _sample(y, "y")
    mode = _alternative(alternative)
    m, n = int(x.size), int(y.size)
    N = m + n
    total = math.comb(N, m)
    if total > max_splits:
        raise ValueError(f"C({N}, {m}) = {total} splits is more than max_splits = {max_splits}")
    ends = _block_ends(x, y) - 1                      # last pooled position (0-based) of every block
    c = ends + 1

    def stats_of(member):                              # member: (k, N) 0/1, pooled sorted order
        i = np.cumsum(member, axis=1)[:, ends]
        d = i * n - (c - i) * m
        if mode == "two-sided":
            return np.abs(d).max(axis=1)
        if mode == "greater":
            return d.max(axis=1)
        return (-d).max(axis=1)

    vals, cx, cy = _pooled(x, y)
    observed = np.zeros((1, N), dtype=np.int64)
    # the observed split, in pooled sorted order: within a block the x values come first (any order gives the
    # same statistic, because it is read at block ends only)
    start = 0
    prev_x = 0
    for k in range(vals.size):
        ax = int(cx[k]) - prev_x
        observed[0, start:start + ax] = 1
        start = int(c[k])
        prev_x = int(cx[k])
    s_obs = int(stats_of(observed)[0])
    count = 0
    combos = itertools.combinations(range(N), m)
    chunk = 20000
    while True:
        part = list(itertools.islice(combos, chunk))
        if not part:
            break
        idx = np.array(part, dtype=np.int64).reshape(len(part), m)
        member = np.zeros((len(part), N), dtype=np.int64)
        np.put_along_axis(member, idx, 1, axis=1)
        count += int((stats_of(member) >= s_obs).sum())
    return Fraction(count, total)


__all__ = ["KSResult", "ks_2samp", "permutation_pvalue_bruteforce", "ABSOLUTE_FLOOR"]
