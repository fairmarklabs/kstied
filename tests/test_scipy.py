"""Comparisons with scipy.stats.ks_2samp (skipped when scipy is not installed). Without ties the p-values agree.
The statistic agrees within a few units of rounding (kstied returns the exact value rounded once; scipy's last
digits depend on its version), and scipy's location and sign are checked against the exact differences. Nothing
here asserts what scipy's p-value is on tied data."""
import os
import sys
import unittest
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kstied import ks_2samp                                              # noqa: E402

try:
    from scipy import stats
except ImportError:                                                      # pragma: no cover
    stats = None

ALTS = ("two-sided", "less", "greater")
ONE_PLACE_AT_LEAST = 700               # 813 of the 840 pairs when written; guards against the check going empty


def scipy_result(x, y, alt, method="auto"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return stats.ks_2samp(x, y, alternative=alt, method=method)


@unittest.skipIf(stats is None, "scipy is not installed")
class Scipy(unittest.TestCase):
    def test_no_ties_pvalue_equals_scipy_exact(self):
        rng = np.random.default_rng(11)
        sizes = [(1, 1), (1, 7), (9, 1), (2, 2)] + [(int(rng.integers(1, 26)), int(rng.integers(1, 26)))
                                                   for _ in range(140)]
        checked = 0
        for k, (m, n) in enumerate(sizes):
            x = rng.normal(size=m)
            y = rng.normal(size=n) + float(rng.choice([0.0, 0.5, 1.5]))
            for alt in ALTS:
                with self.subTest(m=m, n=n, alt=alt):
                    ours = ks_2samp(x, y, alt).pvalue
                    theirs = float(scipy_result(x, y, alt, "exact").pvalue)
                    self.assertLessEqual(abs(ours - theirs), 1e-12)
                checked += 1
        self.assertEqual(checked, 432)

    def test_statistic_location_and_sign_against_scipy(self):
        """kstied's statistic is the exact value rounded once, its location the smallest pooled value that attains
        it. scipy's statistic is a difference of two rounded fractions, so the two agree within a few units of
        rounding, not bit for bit; scipy's location must attain the exact statistic, and is the same place
        whenever only one place attains it."""
        rng = np.random.default_rng(12)
        data = []
        for _ in range(150):                                             # tied integer data
            m, n = int(rng.integers(1, 40)), int(rng.integers(1, 40))
            k = int(rng.integers(1, 6))
            data.append((rng.integers(0, k, m), rng.integers(0, k, n) + int(rng.integers(0, 2))))
        for _ in range(100):                                             # untied float data
            m, n = int(rng.integers(1, 60)), int(rng.integers(1, 60))
            data.append((rng.normal(size=m), rng.normal(size=n) * 1.5))
        for _ in range(30):                                              # rounded floats, float32
            m, n = int(rng.integers(2, 30)), int(rng.integers(2, 30))
            data.append(((np.floor(rng.normal(size=m) * 10) / 10).astype(np.float32),
                         (np.floor(rng.normal(size=n) * 10) / 10).astype(np.float32)))
        one_place = 0
        for x, y in data:
            m, n = len(x), len(y)
            # the definition, on integers: d(t) = m n (F_x(t) - F_y(t)) at every pooled value t
            d = {t.item(): int((x <= t).sum()) * n - int((y <= t).sum()) * m for t in np.unique(np.concatenate([x, y]))}
            d_plus, d_minus = max(d.values()), -min(d.values())
            for alt in ALTS:
                with self.subTest(x=x.tolist(), y=y.tolist(), alt=alt):
                    ours = ks_2samp(x, y, alt)
                    theirs = scipy_result(x, y, alt, "asymp")
                    S = {"two-sided": max(d_plus, d_minus), "greater": d_plus, "less": d_minus}[alt]
                    self.assertEqual(ours.statistic, S / (m * n))                  # exact, rounded once
                    self.assertEqual(ours.statistic_sign * d[ours.statistic_location], S)
                    # scipy: a difference of two rounded fractions, in the float type of its input
                    eps = float(np.finfo(np.asarray(theirs.statistic).dtype).eps)
                    self.assertLessEqual(abs(ours.statistic - float(theirs.statistic)), 8 * eps)
                    their_sign, their_loc = int(theirs.statistic_sign), theirs.statistic_location.item()
                    self.assertEqual(their_sign * d[their_loc], S)                 # scipy's location attains it too
                    if alt != "two-sided" or d_plus != d_minus:
                        self.assertEqual(ours.statistic_sign, their_sign)
                        places = [t for t, v in d.items() if their_sign * v == S]
                        self.assertEqual(ours.statistic_location, min(places))
                        if len(places) == 1:                                       # one place only: the same place
                            self.assertEqual(ours.statistic_location, their_loc)
                            one_place += 1
                    else:
                        self.assertEqual(ours.statistic_sign, 1)
        self.assertGreaterEqual(one_place, ONE_PLACE_AT_LEAST)

    def test_mixed_int_and_float_input(self):
        x, y = [1, 2, 2, 3], [1.5, 2.0, 3.0, 3.0, 4.0]
        ours, theirs = ks_2samp(x, y), scipy_result(x, y, "two-sided")
        self.assertEqual(ours.statistic, 7 / 20)                                   # d = 3*5 - 2*4 = 7 at the value 2
        self.assertLessEqual(abs(ours.statistic - float(theirs.statistic)), 8 * 2.0 ** -52)

    def test_the_last_digits_of_scipy_s_statistic(self):
        """The README's example of a statistic whose last digits scipy forms differently from version to version."""
        x = [4, 0, 0, 0, 0, 2, 1, 2, 1, 4, 3, 3, 0, 0, 4, 1, 4, 3, 0, 2, 2, 2, 0, 3]
        y = [1, 1, 2, 1, 2, 4, 2, 3, 4, 1]
        ours, theirs = ks_2samp(x, y, "less"), scipy_result(x, y, "less", "asymp")
        self.assertEqual(repr(ours.statistic), "0.03333333333333333")              # 1/30, rounded once
        self.assertEqual((ours.statistic_location, ours.statistic_sign), (2, -1))
        seen = {"1.17.1": "0.033333333333333326", "1.18.1": "0.03333333333333344"}
        import scipy
        if scipy.__version__ in seen:                                              # the two versions it was run on
            self.assertEqual(repr(float(theirs.statistic)), seen[scipy.__version__])
        self.assertLessEqual(abs(ours.statistic - float(theirs.statistic)), 8 * 2.0 ** -52)


if __name__ == "__main__":
    unittest.main()
