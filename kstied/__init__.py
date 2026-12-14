"""kstied: the exact p-value of the two-sample Kolmogorov-Smirnov test when the data have ties.

    from kstied import ks_2samp
    res = ks_2samp(x, y)                  # alternative="two-sided" | "less" | "greater"
    res.statistic, res.pvalue

The p-value is the exact permutation probability: the fraction of all ways to split the pooled sample into groups
of the two sample sizes whose statistic is at least the observed one, with the empirical distribution functions
compared at the end of each block of tied values. Without ties it is the classical exact p-value.
Run `python -m kstied.demo` to compare with full enumeration (and with scipy, if installed) on this machine.
"""
from ._api import KSResult, ks_2samp, permutation_pvalue_bruteforce
from ._core import relative_error_bound

__version__ = "0.1.0"
__all__ = ["KSResult", "ks_2samp", "permutation_pvalue_bruteforce", "relative_error_bound", "__version__"]
