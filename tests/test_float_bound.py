"""exact="float" against exact="fraction" on medium problems (up to 300 per sample), including p-values far below
1e-30: the relative difference must stay within the stated bound (3N + 1) u / (1 - (3N + 1) u), u = 2**-53."""
import math
import os
import sys
import unittest
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kstied import ks_2samp, relative_error_bound                       # noqa: E402

ALTS = ("two-sided", "less", "greater")


def rel(r, q):
    return abs(Fraction(r.pvalue) - q) / q


class FloatBound(unittest.TestCase):
    def check(self, x, y, alt):
        r = ks_2samp(x, y, alt)
        q = ks_2samp(x, y, alt, exact="fraction").pvalue
        self.assertEqual(r.rel_error_bound, relative_error_bound(len(x) + len(y)))
        self.assertLessEqual(rel(r, q), Fraction(r.rel_error_bound), (float(q), r.pvalue))
        return q

    def test_bound_formula(self):
        u = 2.0 ** -53
        self.assertEqual(relative_error_bound(4000), 12001 * u / (1 - 12001 * u))
        self.assertLess(relative_error_bound(4000), 1.34e-12)

    def test_tied_medium_problems(self):
        rng = np.random.default_rng(7)
        for k in range(18):
            m, n = int(rng.integers(50, 301)), int(rng.integers(50, 301))
            levels = int(rng.integers(3, 12))
            x = rng.integers(0, levels, m)
            y = rng.integers(0, levels, n) + (rng.random(n) < 0.15)
            with self.subTest(m=m, n=n, levels=levels):
                self.check(x, y, ALTS[k % 3])

    def test_untied_medium_problems(self):
        rng = np.random.default_rng(8)
        for k, (m, n) in enumerate(((60, 90), (150, 150), (300, 40))):
            with self.subTest(m=m, n=n):
                self.check(rng.normal(size=m), rng.normal(size=n) + 0.3, ALTS[k % 3])

    def test_tiny_pvalues(self):
        """Shifted ten-level samples and a disjoint pair, exact p-values from about 2e-13 down to about 9e-153:
        still within the bound."""
        rng = np.random.default_rng(9)
        found = []
        cases = []
        for m, shift in ((120, 4), (200, 5), (300, 6), (300, 8)):
            x = rng.integers(0, 10, m)
            y = np.minimum(rng.integers(0, 10, m) + shift, 9)
            cases.append((x, y))
        cases.append((np.zeros(250, int), np.ones(260, int)))                  # disjoint, two blocks
        for x, y in cases:
            for alt in ("two-sided", "greater"):
                with self.subTest(m=len(x), alt=alt):
                    q = self.check(x, y, alt)
                    self.assertLess(q, Fraction(1, 10 ** 12))
                    found.append(float(q))
        self.assertEqual(sum(q < 1e-30 for q in found), 6)
        self.assertLess(min(found), 1e-152)

    def test_below_the_float_range(self):
        """Exact p-value about 1e-360 (disjoint, m = n = 600): float gives at most 1e-300 (absolute part of the bound)."""
        x, y = np.zeros(600, int), np.ones(600, int)
        q = ks_2samp(x, y, exact="fraction").pvalue
        self.assertEqual(q, Fraction(2, math.comb(1200, 600)))
        self.assertLess(q, Fraction(1, 10 ** 359))
        p = ks_2samp(x, y).pvalue
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1e-300)


if __name__ == "__main__":
    unittest.main()
