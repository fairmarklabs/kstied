"""The public interface: result object, invariances (monotone transformations, swapping the samples), input errors."""
import os
import sys
import unittest
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kstied import KSResult, ks_2samp, permutation_pvalue_bruteforce   # noqa: E402

ALTS = ("two-sided", "less", "greater")
MIRROR = {"two-sided": "two-sided", "less": "greater", "greater": "less"}


def tied_problems(count, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        m, n = int(rng.integers(1, 40)), int(rng.integers(1, 40))
        k = int(rng.integers(2, 7))
        out.append((rng.integers(0, k, m), rng.integers(0, k, n) + (rng.random(n) < 0.2)))
    return out


class Result(unittest.TestCase):
    def test_statistic_is_the_exact_value_rounded_once(self):
        """Against the definition with fractions: the statistic, the smallest pooled value that attains it, the
        sign; and +1 for the two-sided statistic when D+ and D- are exactly equal."""
        equal_sides = 0
        for x, y in tied_problems(150, 31) + [(np.array([1, 2, 3, 4]), np.array([0, 2.5, 2.5, 5]))]:
            m, n = len(x), len(y)
            xs, ys = [float(v) for v in x], [float(v) for v in y]
            pooled = sorted(set(xs) | set(ys))
            diff = [Fraction(sum(v <= t for v in xs), m) - Fraction(sum(v <= t for v in ys), n) for t in pooled]
            d_plus, d_minus = max(diff), -min(diff)
            want = {"greater": (d_plus, 1), "less": (d_minus, -1),
                    "two-sided": (d_minus, -1) if d_minus > d_plus else (d_plus, 1)}
            equal_sides += d_plus == d_minus
            for alt in ALTS:
                with self.subTest(x=xs, y=ys, alt=alt):
                    r = ks_2samp(x, y, alt)
                    value, sign = want[alt]
                    self.assertEqual(r.statistic, value.numerator / value.denominator)
                    self.assertEqual(r.statistic_sign, sign)
                    first = min(t for t, v in zip(pooled, diff) if sign * v == value)
                    self.assertEqual(float(r.statistic_location), first)
        self.assertGreaterEqual(equal_sides, 1)                # the last problem has D+ = D- = 1/4

    def test_fields_and_unpacking(self):
        r = ks_2samp([1, 2, 2, 3, 3, 3], [2, 3, 4, 4])
        self.assertIsInstance(r, KSResult)
        stat, p = r
        self.assertEqual((stat, p), (r.statistic, r.pvalue))
        self.assertIsInstance(r.pvalue, float)
        self.assertEqual(r.alternative, "two-sided")
        self.assertEqual(r.n_distinct, 4)          # values 1, 2, 3, 4
        self.assertEqual(r.n_tied, 9)              # blocks 2 (3 values), 3 (4 values), 4 (2 values); 1 is single
        self.assertEqual(r.statistic_location, 3)
        self.assertEqual(r.statistic_sign, 1)
        self.assertAlmostEqual(r.statistic, 0.5)
        q = ks_2samp([1, 2, 2, 3, 3, 3], [2, 3, 4, 4], exact="fraction")
        self.assertIsInstance(q.pvalue, Fraction)
        self.assertEqual(q.rel_error_bound, 0.0)
        self.assertEqual(q.pvalue, permutation_pvalue_bruteforce([1, 2, 2, 3, 3, 3], [2, 3, 4, 4]))

    def test_no_ties_reports_zero_tied(self):
        r = ks_2samp([0.1, 0.5, 0.9], [0.2, 0.3])
        self.assertEqual((r.n_distinct, r.n_tied), (5, 0))

    def test_result_is_frozen(self):
        r = ks_2samp([1, 2], [3, 4])
        with self.assertRaises(Exception):
            r.pvalue = 0.5

    def test_lists_and_integer_types(self):
        a = ks_2samp([1, 2, 2, 5], [2, 2, 3])
        for conv in (np.int8, np.uint16, np.int64, np.float32, np.float64):
            with self.subTest(dtype=conv):
                b = ks_2samp(np.array([1, 2, 2, 5], dtype=conv), np.array([2, 2, 3], dtype=conv))
                self.assertEqual(a.pvalue, b.pvalue)


class Invariance(unittest.TestCase):
    def test_increasing_transformations(self):
        for x, y in tied_problems(60, 21):
            for alt in ALTS:
                base = ks_2samp(x, y, alt, exact="fraction").pvalue
                basef = ks_2samp(x, y, alt).pvalue
                for f in (lambda v: np.exp(v / 3.0), lambda v: 3 * v + 1, lambda v: v.astype(float) ** 3 - 100):
                    with self.subTest(alt=alt):
                        self.assertEqual(ks_2samp(f(x), f(y), alt, exact="fraction").pvalue, base)
                        self.assertEqual(ks_2samp(f(x), f(y), alt).pvalue, basef)

    def test_decreasing_transformation_mirrors_the_alternative(self):
        for x, y in tied_problems(60, 22):
            for alt in ALTS:
                with self.subTest(alt=alt):
                    self.assertEqual(ks_2samp(-x, -y, MIRROR[alt], exact="fraction").pvalue,
                                     ks_2samp(x, y, alt, exact="fraction").pvalue)
                    r1, r2 = ks_2samp(-x, -y, MIRROR[alt]), ks_2samp(x, y, alt)
                    self.assertLessEqual(abs(r1.pvalue - r2.pvalue), 2 * r2.rel_error_bound * r2.pvalue + 1e-300)

    def test_swapping_the_samples_mirrors_the_alternative(self):
        for x, y in tied_problems(80, 23):
            for alt in ALTS:
                with self.subTest(alt=alt):
                    a, b = ks_2samp(x, y, alt), ks_2samp(y, x, MIRROR[alt])
                    self.assertEqual(a.statistic, b.statistic)
                    self.assertEqual(ks_2samp(x, y, alt, exact="fraction").pvalue,
                                     ks_2samp(y, x, MIRROR[alt], exact="fraction").pvalue)
                    self.assertLessEqual(abs(a.pvalue - b.pvalue), 2 * a.rel_error_bound * a.pvalue + 1e-300)

    def test_order_of_the_input_does_not_matter(self):
        rng = np.random.default_rng(24)
        for x, y in tied_problems(30, 25):
            self.assertEqual(ks_2samp(x, y).pvalue, ks_2samp(rng.permutation(x), rng.permutation(y)).pvalue)


class InputErrors(unittest.TestCase):
    def test_bad_samples(self):
        cases = [
            (([[1, 2], [3, 4]], [1, 2]), ValueError, "1-D"),
            ((5.0, [1, 2]), ValueError, "1-D"),
            (([], [1, 2]), ValueError, "empty"),
            (([1, 2], []), ValueError, "empty"),
            (([1, np.nan], [1, 2]), ValueError, "NaN"),
            (([1, 2], [np.inf, 2]), ValueError, "inf"),
            (([1, 2], [-np.inf, 2]), ValueError, "inf"),
            ((["a", "b"], [1, 2]), TypeError, "real numbers"),
            (("ab", [1, 2]), TypeError, "string"),
            (([1 + 2j, 2], [1, 2]), TypeError, "real numbers"),
            (([True, False], [1, 2]), TypeError, "real numbers"),
            (([None, 1], [1, 2]), TypeError, "real numbers"),
        ]
        for fn in (ks_2samp, permutation_pvalue_bruteforce):
            for (x, y), err, words in cases:
                with self.subTest(fn=fn.__name__, x=x, y=y):
                    with self.assertRaisesRegex(err, words):
                        fn(x, y)

    def test_bad_options(self):
        with self.assertRaisesRegex(ValueError, "alternative"):
            ks_2samp([1, 2], [3], alternative="two_sided")
        with self.assertRaisesRegex(ValueError, "alternative"):
            permutation_pvalue_bruteforce([1, 2], [3], alternative="bigger")
        with self.assertRaisesRegex(ValueError, "exact"):
            ks_2samp([1, 2], [3], exact=True)
        with self.assertRaisesRegex(ValueError, "exact"):
            ks_2samp([1, 2], [3], exact="mpmath")


if __name__ == "__main__":
    unittest.main()
