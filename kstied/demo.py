"""python -m kstied.demo : kstied's exact p-values with ties, against full enumeration and (if installed) scipy.

Part 1 (truth by full enumeration): random small tied problems (default 300): m and n each uniform in 3..8,
values integers uniform in 1..4, alternatives two-sided, less, greater in rotation. The true p-value is found by
listing every split of the pooled sample. Counts the problems where scipy.stats.ks_2samp(method='exact') and
kstied differ from it by more than 1e-9, and checks kstied's exact="fraction" for equality.
Part 2 (no ties): random normal problems (default 300), m, n uniform in 3..12, y shifted by 0 or 1: counts
the problems where kstied and scipy's exact p-value differ by more than 1e-12.
Part 3 (in practice): m = n = 50 on five levels 1..5, 2,000 simulated pairs (default). Null: both samples from
probabilities (0.1, 0.2, 0.4, 0.2, 0.1). Shift: y from (0.05, 0.1, 0.3, 0.3, 0.25). Rejection rates at the 5%
level (p <= 0.05) for scipy.stats.ks_2samp as a user calls it (default method) and for kstied.
Part 4 (size): m = n = 2000 on ten levels 1..10 (x uniform, y with probabilities proportional to 0.9 + 0.02 k):
kstied's time (fastest of 3 runs) and p-value, scipy's p-value and time (1 run); then exact="fraction" against
the float mode on an m = n = 200 problem drawn the same way.

Exit code 1 if kstied differs from enumeration in Part 1, from scipy in Part 2, if its null rejection rate in
Part 3 is above 5% by more than three binomial standard errors, or if the Part 4 relative difference exceeds the
stated bound; 2 for bad arguments; 0 otherwise. The exit code does not depend on scipy's p-values on tied data.

Options:
  --seed S       seed of every random draw; default 0
  --cases C      problems in Parts 1 and 2; default 300
  --sims K       simulated pairs per setting in Part 3; default 2000
  --skip-power   skip Part 3        --skip-size   skip Part 4
"""
import argparse
import math
import platform
import sys
import time
import warnings
from fractions import Fraction

import numpy as np

from . import __version__
from ._api import ks_2samp, permutation_pvalue_bruteforce
from ._core import relative_error_bound

try:
    import scipy
    from scipy import stats
except ImportError:                       # scipy is optional: comparisons are skipped
    scipy = None
    stats = None

ALTERNATIVES = ("two-sided", "less", "greater")
P_NULL = (0.1, 0.2, 0.4, 0.2, 0.1)
P_SHIFT = (0.05, 0.1, 0.3, 0.3, 0.25)
LEVELS5 = np.arange(1, 6)
LEVELS10 = np.arange(1, 11)
P10_Y = tuple((0.9 + 0.02 * k) / sum(0.9 + 0.02 * j for j in range(1, 11)) for k in range(1, 11))
SIZE_N = 2000
FRACTION_N = 200
POWER_N = 50
ALPHA = 0.05
TOL_TIES = 1e-9
TOL_NO_TIES = 1e-12


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="python -m kstied.demo", description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--skip-power", action="store_true")
    ap.add_argument("--skip-size", action="store_true")
    a = ap.parse_args(argv)
    if a.cases < 1 or a.sims < 1 or a.seed < 0:
        ap.error("--cases and --sims must be at least 1, --seed at least 0")
    return a


def _scipy_p(x, y, alternative, method="auto"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stats.ks_2samp(x, y, alternative=alternative, method=method).pvalue)


def part1(cases, seed):
    rng = np.random.default_rng([seed, 1])
    scipy_bad = ours_bad = frac_ok = 0
    worst = None
    for k in range(cases):
        m, n = int(rng.integers(3, 9)), int(rng.integers(3, 9))
        x = rng.integers(1, 5, size=m)
        y = rng.integers(1, 5, size=n)
        alt = ALTERNATIVES[k % 3]
        truth = permutation_pvalue_bruteforce(x, y, alt)
        ours = ks_2samp(x, y, alt).pvalue
        ours_bad += abs(ours - float(truth)) > TOL_TIES
        frac_ok += ks_2samp(x, y, alt, exact="fraction").pvalue == truth
        if stats is not None:
            sp = _scipy_p(x, y, alt, method="exact")
            diff = abs(sp - float(truth))
            scipy_bad += diff > TOL_TIES
            if worst is None or diff > worst[0]:
                worst = (diff, sp, truth, x.tolist(), y.tolist(), alt)
    print(f"Part 1: {cases} small tied problems (m, n = 3..8, values 1..4, seed {seed}); "
          "truth = full enumeration of all splits")
    if stats is not None:
        print(f"  scipy {scipy.__version__} ks_2samp(method='exact'): differs from the enumerated p-value by more "
              f"than 1e-9 in {scipy_bad} of {cases}")
    print(f"  kstied: differs by more than 1e-9 in {ours_bad} of {cases}; exact='fraction' equal to it in "
          f"{frac_ok} of {cases}")
    if stats is not None:
        if scipy_bad:
            d, sp, truth, x, y, alt = worst
            print(f"  largest scipy difference {d:.4f}: scipy {sp:.4f}, exact {float(truth):.4f} = {truth} "
                  f"(x = {x}, y = {y}, {alt})")
        else:
            print(f"  scipy agreed with enumeration on all {cases} problems in this run")
    else:
        print("  scipy is not installed: scipy comparison skipped")
    return scipy_bad, ours_bad, frac_ok


def part2(cases, seed):
    if stats is None:
        print("Part 2: skipped (scipy is not installed)")
        return 0, 0.0
    rng = np.random.default_rng([seed, 2])
    bad, largest = 0, 0.0
    for k in range(cases):
        m, n = int(rng.integers(3, 13)), int(rng.integers(3, 13))
        x = rng.normal(size=m)
        y = rng.normal(size=n) + float(rng.integers(0, 2))
        alt = ALTERNATIVES[k % 3]
        d = abs(ks_2samp(x, y, alt).pvalue - _scipy_p(x, y, alt, method="exact"))
        bad += d > TOL_NO_TIES
        largest = max(largest, d)
    print(f"Part 2: {cases} problems without ties (normal data, m, n = 3..12, seed {seed})")
    print(f"  kstied and scipy ks_2samp(method='exact') differ by more than 1e-12 in {bad} of {cases} "
          f"(largest difference {largest:.1e})")
    return bad, largest


def _rate(k, total):
    return f"{k} of {total} ({100.0 * k / total:.2f}%)"


def part3(sims, seed):
    out = {}
    for name, py, s in (("null", P_NULL, 3), ("shift", P_SHIFT, 4)):
        rng = np.random.default_rng([seed, s])
        ours = theirs = 0
        for _ in range(sims):
            x = rng.choice(LEVELS5, size=POWER_N, p=P_NULL)
            y = rng.choice(LEVELS5, size=POWER_N, p=py)
            ours += ks_2samp(x, y).pvalue <= ALPHA
            if stats is not None:
                theirs += _scipy_p(x, y, "two-sided") <= ALPHA
        out[name] = (theirs, ours)
    print(f"Part 3: m = n = {POWER_N}, five levels, {sims} simulated pairs per setting, seed {seed}, "
          f"reject when p <= {ALPHA}")
    for name, label, verb in (("null", "null  (both from 0.1/0.2/0.4/0.2/0.1)", "rejects"),
                              ("shift", "shift (y from 0.05/0.1/0.3/0.3/0.25)", "detects")):
        theirs, ours = out[name]
        sp = f"scipy ks_2samp (default method) {verb} {_rate(theirs, sims)}; " if stats is not None else ""
        print(f"  {label}: {sp}kstied {verb} {_rate(ours, sims)}")
    if stats is None:
        print("  scipy is not installed: scipy rates skipped")
    return out


def part4(seed):
    rng = np.random.default_rng([seed, 5])
    x = rng.choice(LEVELS10, size=SIZE_N)
    y = rng.choice(LEVELS10, size=SIZE_N, p=P10_Y)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        p = ks_2samp(x, y).pvalue
        times.append(time.perf_counter() - t0)
    line = (f"Part 4: m = n = {SIZE_N}, ten levels, seed {seed}: kstied p = {p:.6g} in {min(times):.3f} s "
            f"(fastest of 3 runs)")
    if stats is not None:
        t0 = time.perf_counter()
        sp = _scipy_p(x, y, "two-sided")
        line += f"; scipy p = {sp:.6g} in {time.perf_counter() - t0:.3f} s (1 run)"
    print(line)
    rng = np.random.default_rng([seed, 6])
    x = rng.choice(LEVELS10, size=FRACTION_N)
    y = rng.choice(LEVELS10, size=FRACTION_N, p=P10_Y)
    pf = ks_2samp(x, y).pvalue
    pq = ks_2samp(x, y, exact="fraction").pvalue
    rel = float(abs(Fraction(pf) - pq) / pq)
    bound = relative_error_bound(2 * FRACTION_N)
    print(f"  m = n = {FRACTION_N}: exact='fraction' p = {float(pq):.6g}; float mode relative difference "
          f"{rel:.1e} (stated bound {bound:.1e})")
    return rel <= bound


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv)
    t_start = time.perf_counter()
    sv = scipy.__version__ if scipy is not None else "not installed"
    print(f"kstied {__version__} | Python {platform.python_version()} | numpy {np.__version__} | scipy {sv} | "
          f"{platform.system()} {platform.machine()}")
    fails = []
    _, ours_bad, frac_ok = part1(a.cases, a.seed)
    if ours_bad or frac_ok != a.cases:
        fails.append(f"kstied differs from enumeration in Part 1 ({ours_bad} float, {a.cases - frac_ok} fraction)")
    bad2, _ = part2(a.cases, a.seed)
    if bad2:
        fails.append(f"kstied differs from scipy without ties in {bad2} problem(s)")
    if not a.skip_power:
        rates = part3(a.sims, a.seed)
        limit = ALPHA + 3 * math.sqrt(ALPHA * (1 - ALPHA) / a.sims)
        if rates["null"][1] / a.sims > limit:
            fails.append(f"kstied null rejection rate {rates['null'][1] / a.sims:.4f} above {limit:.4f}")
    if not a.skip_size and not part4(a.seed):
        fails.append("float mode differs from exact='fraction' by more than the stated bound")
    print(f"total wall time {time.perf_counter() - t_start:.1f} s")
    if fails:
        print("RESULT: FAIL: " + "; ".join(fails))
        return 1
    print("RESULT: OK: kstied matched full enumeration and, without ties, scipy's exact p-value")
    return 0


if __name__ == "__main__":
    sys.exit(main())
