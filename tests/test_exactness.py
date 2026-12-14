"""kstied.ks_2samp against full enumeration of all splits, on small problems of many kinds, all three alternatives.

exact="fraction" must equal the enumerated p-value exactly; exact="float" must be within its stated bound.
The enumeration (permutation_pvalue_bruteforce) is itself checked against the plain reference in reference.py.
"""
import os
import sys
import unittest
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import kstied                                                            # noqa: E402
from kstied import ks_2samp, permutation_pvalue_bruteforce              # noqa: E402
import reference                                                         # noqa: E402

ALTS = reference.ALTERNATIVES


def problems():
    """(kind, x, y) for every small problem of this file; 1,200 problems, each with all three alternatives."""
    rng = np.random.default_rng(20261213)
    out = []
    for _ in range(400):                                 # heavy ties: 1 to 3 levels
        m, n = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        k = int(rng.integers(1, 4))
        out.append(("heavy ties", rng.integers(0, k, m), rng.integers(0, k, n)))
    for _ in range(200):                                 # moderate ties: 4 to 6 levels
        m, n = int(rng.integers(2, 7)), int(rng.integers(2, 7))
        k = int(rng.integers(4, 7))
        out.append(("moderate ties", rng.integers(0, k, m), rng.integers(0, k, n)))
    for m in range(1, 6):                                # all values equal
        for n in range(1, 6):
            out.append(("all equal", np.full(m, 2.5), np.full(n, 2.5)))
    for _ in range(100):                                 # one sample constant
        m, n = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        x = np.full(m, int(rng.integers(0, 4)))
        y = rng.integers(0, 4, n)
        out.append(("one constant", x, y) if rng.random() < 0.5 else ("one constant", y, x))
    for _ in range(100):                                 # disjoint supports, either order
        m, n = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        lo, hi = rng.integers(0, 3, m), rng.integers(5, 8, n)
        out.append(("disjoint", lo, hi) if rng.random() < 0.5 else ("disjoint", hi, lo))
    for _ in range(100):                                 # m = 1 or n = 1
        k = int(rng.integers(1, 10))
        a, b = rng.integers(0, 3, 1), rng.integers(0, 3, k)
        out.append(("size one", a, b) if rng.random() < 0.5 else ("size one", b, a))
    for _ in range(100):                                 # unbalanced sizes
        a, b = rng.integers(0, 4, int(rng.integers(1, 3))), rng.integers(0, 4, int(rng.integers(7, 10)))
        out.append(("unbalanced", a, b) if rng.random() < 0.5 else ("unbalanced", b, a))
    for _ in range(175):                                 # no ties
        m, n = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        out.append(("no ties", rng.normal(size=m), rng.normal(size=n) + float(rng.integers(0, 2))))
    return out


PROBLEMS = problems()


class Enumeration(unittest.TestCase):
    def test_problem_count(self):
        self.assertEqual(len(PROBLEMS), 1200)                 # = 1200 problems x 3 alternatives = 3600 checks
        self.assertEqual(len({k for k, _, _ in PROBLEMS}), 8)

    def test_fraction_equals_enumeration_and_float_within_bound(self):
        checked = 0
        for kind, x, y in PROBLEMS:
            for alt in ALTS:
                truth = permutation_pvalue_bruteforce(x, y, alt)
                q = ks_2samp(x, y, alt, exact="fraction").pvalue
                r = ks_2samp(x, y, alt)
                with self.subTest(kind=kind, x=list(x), y=list(y), alt=alt):
                    self.assertIsInstance(q, Fraction)
                    self.assertEqual(q, truth)
                    self.assertLessEqual(abs(Fraction(r.pvalue) - truth),
                                         Fraction(r.rel_error_bound) * truth + Fraction(1e-300))
                checked += 1
        self.assertEqual(checked, 3600)

    def test_enumeration_matches_the_plain_reference(self):
        """The numpy enumeration against pure-Python Fraction ECDFs, on the problems with N <= 9."""
        checked = 0
        for kind, x, y in PROBLEMS[::3]:
            if len(x) + len(y) > 9:
                continue
            for alt in ALTS:
                with self.subTest(kind=kind, x=list(x), y=list(y), alt=alt):
                    self.assertEqual(permutation_pvalue_bruteforce(x, y, alt),
                                     reference.pvalue([float(v) for v in x], [float(v) for v in y], alt))
                checked += 1
        self.assertGreater(checked, 600)

    def test_all_values_equal_gives_one(self):
        for alt in ALTS:
            self.assertEqual(ks_2samp([3, 3, 3], [3, 3], alt).pvalue, 1.0)
            self.assertEqual(ks_2samp([3, 3, 3], [3, 3], alt, exact="fraction").pvalue, Fraction(1))
            self.assertEqual(ks_2samp([3, 3, 3], [3, 3], alt).statistic, 0.0)

    def test_disjoint_supports_closed_form(self):
        """x all below y: two-sided p = 2 / C(N, m) (x all below or all above y); 'greater' 1 / C(N, m)."""
        from math import comb
        for m, n in ((3, 3), (4, 2), (1, 5), (6, 6)):
            x, y = np.arange(m), np.arange(10, 10 + n)
            two = Fraction(2, comb(m + n, m))
            self.assertEqual(ks_2samp(x, y, exact="fraction").pvalue, two)
            self.assertEqual(ks_2samp(x, y, "greater", exact="fraction").pvalue, Fraction(1, comb(m + n, m)))
            self.assertEqual(ks_2samp(x, y, "less", exact="fraction").pvalue, Fraction(1))

    def test_bruteforce_refuses_large_problems(self):
        with self.assertRaises(ValueError):
            permutation_pvalue_bruteforce(np.arange(15), np.arange(15) + 0.5)
        self.assertEqual(permutation_pvalue_bruteforce([1, 2], [3], max_splits=3), Fraction(2, 3))

    def test_version(self):
        self.assertEqual(kstied.__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
