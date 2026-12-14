"""A second, deliberately plain reference for tiny samples: pure Python, fractions.Fraction, no numpy.

The statistic of a split is taken from the definition: the empirical distribution functions of the two groups as
exact fractions, compared at every distinct pooled value v (F(v) = share of the group that is <= v).
The p-value is the share of all splits of the pooled sample (itertools.combinations) whose statistic is >= the
observed one. Used to check kstied.permutation_pvalue_bruteforce itself.
"""
import itertools
from fractions import Fraction

ALTERNATIVES = ("two-sided", "less", "greater")
MIRROR = {"two-sided": "two-sided", "less": "greater", "greater": "less"}


def statistic(x, y, alternative):
    points = sorted(set(x) | set(y))
    diffs = [Fraction(sum(1 for a in x if a <= v), len(x)) - Fraction(sum(1 for b in y if b <= v), len(y))
             for v in points]
    if alternative == "two-sided":
        return max(abs(d) for d in diffs)
    if alternative == "greater":
        return max(diffs)
    return max(-d for d in diffs)


def pvalue(x, y, alternative):
    pooled = list(x) + list(y)
    m = len(x)
    observed = statistic(x, y, alternative)
    hits = total = 0
    for idx in itertools.combinations(range(len(pooled)), m):
        chosen = set(idx)
        a = [pooled[k] for k in idx]
        b = [pooled[k] for k in range(len(pooled)) if k not in chosen]
        hits += statistic(a, b, alternative) >= observed
        total += 1
    return Fraction(hits, total)
