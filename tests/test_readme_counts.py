"""The counts and figures README.md states are recomputed here where that is quick, and the measured ones are
checked against each other and against the format the demo prints, so a number that went stale fails a test.
Counts about scipy's results are compared only when the installed scipy is the version the README names."""
import contextlib
import io
import math
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np                                                       # noqa: E402

import kstied                                                            # noqa: E402
from kstied import demo, ks_2samp, relative_error_bound                 # noqa: E402

with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as _f:
    RAW = _f.read()
TEXT = re.sub(r"\s+", " ", RAW)                       # one line: sentences may wrap anywhere


def find(pattern, text=TEXT):
    m = re.search(pattern, text)
    assert m is not None, f"README no longer contains {pattern!r}"
    return m.groups()


README_SCIPY, = find(r"scipy (\S+)'s `ks_2samp\(method='exact'\)` differed")
SAME_SCIPY = demo.scipy is not None and demo.scipy.__version__ == README_SCIPY


def demo_block():
    blocks = re.findall(r"Run 1 printed:\n\n```\n(.*?)```", RAW, re.S)
    assert len(blocks) == 1
    return blocks[0].rstrip("\n").split("\n")


def run_table():
    rows = re.findall(r"^\| (\d) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$", RAW, re.M)
    return [[int(r[0])] + [float(x) for x in r[1:]] for r in rows]


def shape(line):
    if line.startswith("kstied ") and "| Python" in line:
        return "VERSIONS"
    line = re.sub(r"\[[^\]]*\]", "[list]", re.sub(r"(two-sided|less|greater)\)$", "ALT)", line))
    return re.sub(r"\s+", " ", re.sub(r"\d+(\.\d+)?(e-?\d+)?", "#", line)).strip()


class Headline(unittest.TestCase):
    def test_part1_counts(self):
        cases, lo, hi, vlo, vhi, seed, bad, total, ours, total2 = find(
            r"On (\d+) random problems with ties \(m and n from (\d+) to (\d+), integer values (\d+) to (\d+), "
            r"seed (\d+)\), scipy \S+'s `ks_2samp\(method='exact'\)` differed from the p-value found by full "
            r"enumeration of all splits by more than 1e-9 in (\d+) of (\d+) problems; kstied in (\d+) of (\d+)\.")
        self.assertEqual(int(cases), 300)
        self.assertEqual(demo.parse_args([]).cases, 300)
        self.assertEqual(demo.parse_args([]).seed, int(seed))
        self.assertEqual((int(total), int(total2), int(ours)), (300, 300, 0))
        self.assertEqual((int(lo), int(hi), int(vlo), int(vhi)), (3, 8, 1, 4))
        with contextlib.redirect_stdout(io.StringIO()):
            scipy_bad, ours_bad, frac_ok = demo.part1(300, int(seed))
        self.assertEqual((ours_bad, frac_ok), (0, 300))
        if SAME_SCIPY:
            self.assertEqual(scipy_bad, int(bad))
        block = "\n".join(demo_block())
        self.assertIn(f"more than 1e-9 in {bad} of 300", block)
        self.assertIn("kstied: differs by more than 1e-9 in 0 of 300; exact='fraction' equal to it in 300 of 300",
                      block)

    def test_part3_rates(self):
        n, sims, seed, s_shift, k_shift, s_null, k_null = find(
            r"At m = n = (\d+) on five-level data \(([\d,]+) simulated pairs per setting, seed (\d+), reject when "
            r"p <= 0\.05\), scipy's `ks_2samp` with its default method detected the shift in ([\d.]+)% of trials "
            r"and kstied in ([\d.]+)%\. With no shift, the rejection rates were ([\d.]+)% \(scipy\) and "
            r"([\d.]+)% \(kstied\)")
        sims = int(sims.replace(",", ""))
        self.assertEqual((int(n), sims), (demo.POWER_N, demo.parse_args([]).sims))
        with contextlib.redirect_stdout(io.StringIO()):
            rates = demo.part3(sims, int(seed))
        pct = {k: tuple(f"{100.0 * c / sims:.2f}" for c in v) for k, v in rates.items()}
        self.assertEqual(pct["shift"][1], k_shift)
        self.assertEqual(pct["null"][1], k_null)
        if SAME_SCIPY:
            self.assertEqual(pct["shift"][0], s_shift)
            self.assertEqual(pct["null"][0], s_null)
        block = "\n".join(demo_block())
        for v in (s_shift, k_shift, s_null, k_null):
            self.assertIn(f"({v}%)", block)
        self.assertEqual(demo.P_NULL, (0.1, 0.2, 0.4, 0.2, 0.1))
        self.assertEqual(demo.P_SHIFT, (0.05, 0.1, 0.3, 0.3, 0.25))
        self.assertIn("The demo exits with code 1", TEXT)

    def test_versions(self):
        py, npv, spv = find(r"The demo runs on this PC \(Python (\S+), numpy (\S+), scipy (\S+), Windows AMD64\)")
        self.assertEqual(spv, README_SCIPY)
        self.assertIn(f"(Python {py}, numpy {npv})", TEXT)
        self.assertEqual(demo_block()[0], f"kstied {kstied.__version__} | Python {py} | numpy {npv} | "
                                          f"scipy {spv} | Windows AMD64")


class QuotedDemoOutput(unittest.TestCase):
    def test_every_quoted_line_has_the_demo_format(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = demo.main(["--cases", "30", "--sims", "40"])
        self.assertEqual(code, 0)
        printed = {shape(x) for x in buf.getvalue().splitlines()}
        for line in demo_block():
            with self.subTest(line=line):
                self.assertIn(shape(line), printed)

    def test_quoted_run_is_row_1_of_the_table_and_ranges_match(self):
        rows = run_table()
        self.assertEqual([r[0] for r in rows], [1, 2, 3, 4, 5])
        block = "\n".join(demo_block())
        r = rows[0]
        t_ours, = re.findall(r"kstied p = \S+ in ([\d.]+) s \(fastest of 3", block)
        t_scipy, = re.findall(r"scipy p = \S+ in ([\d.]+) s \(1 run\)", block)
        p_ours, = re.findall(r"kstied p = (\S+) in", block)
        p_scipy, = re.findall(r"scipy p = (\S+) in", block)
        wall, = re.findall(r"total wall time ([\d.]+) s", block)
        self.assertEqual([float(t_ours), float(t_scipy), float(p_ours), float(p_scipy), float(wall)], r[1:])
        for row in rows:
            self.assertEqual(row[3:5], r[3:5])                     # p-values do not depend on the run
        lo, hi, k = find(r"about 4 s; ([\d.]+) to ([\d.]+) s in the (\d) runs below")
        self.assertEqual(int(k), len(rows))
        self.assertEqual((float(lo), float(hi)), (min(x[5] for x in rows), max(x[5] for x in rows)))
        a, b = find(r"m = n = 2000 on ten levels took ([\d.]+) to ([\d.]+) s \(the demo's Part 4, fastest of 3 "
                    r"calls, 5 runs\)")
        self.assertEqual((float(a), float(b)), (min(x[1] for x in rows), max(x[1] for x in rows)))
        self.assertEqual(demo.SIZE_N, 2000)

    def test_part4_pvalue_and_fraction_line(self):
        rng = np.random.default_rng([0, 5])
        x = rng.choice(demo.LEVELS10, size=demo.SIZE_N)
        y = rng.choice(demo.LEVELS10, size=demo.SIZE_N, p=demo.P10_Y)
        self.assertEqual(f"{ks_2samp(x, y).pvalue:.6g}", f"{run_table()[0][3]:.6g}")
        self.assertIn(f"(stated bound {relative_error_bound(400):.1e})", "\n".join(demo_block()))


class Bound(unittest.TestCase):
    def test_bound_numbers(self):
        g, = find(r"For N = 4000, gamma = ([\d.]+e-\d+)\.")
        self.assertEqual(f"{relative_error_bound(4000):.2e}", g)
        self.assertIn("gamma = (3N + 1) u / (1 - (3N + 1) u)", TEXT)
        self.assertIn("|p̂ - p| <= gamma * p + 1e-300", TEXT)

    def test_disjoint_example_numbers(self):
        from fractions import Fraction
        p = Fraction(2, math.comb(1200, 600))                          # m = n = 600, disjoint: "about 1e-360"
        self.assertTrue(Fraction(1, 10 ** 360) < p < Fraction(1, 10 ** 359))
        self.assertIn("(about 1e-360)", TEXT)
        q = 1 / math.comb(510, 250)                                    # smallest p in test_tiny_pvalues (one split)
        self.assertEqual(f"{q:.0e}", "9e-153")
        self.assertIn("down to about 9e-153", TEXT)


class SizesInLimits(unittest.TestCase):
    """The problems named in the Limits list: their statistics and p-values (times are measurements)."""

    def test_largest_and_strong_shift_problems(self):
        d, p, t = find(r"m = n = 100000 without ties \(normal data shifted by 0\.01, D = ([\d.]+), "
                       r"p = ([\d.]+)\) in ([\d.]+) s \(one call\)")
        rng = np.random.default_rng([0, 10])
        r = ks_2samp(rng.normal(size=100000), rng.normal(size=100000) + 0.01)
        self.assertEqual((f"{r.statistic:.4f}", f"{r.pvalue:.4g}"), (d, p))
        d2, = find(r"shifted by 1\.5, D = ([\d.]+), exact p-value below the float range, returned as 0\.0\) "
                   r"m = n = 20000 took [\d.]+ to [\d.]+ s \(3 calls\)")
        rng = np.random.default_rng([0, 9])
        r = ks_2samp(rng.normal(size=20000), rng.normal(size=20000) + 1.5)
        self.assertEqual((f"{r.statistic:.4f}", r.pvalue), (d2, 0.0))

    def test_fraction_mode_problems(self):
        p1, p2 = find(r"m = n = 500 on ten levels \(p = ([\d.]+)\) took [\d.]+ s, without ties \(p = ([\d.]+)\)")
        rng = np.random.default_rng([0, 6])
        x = rng.choice(demo.LEVELS10, size=500)
        y = rng.choice(demo.LEVELS10, size=500, p=demo.P10_Y)
        self.assertEqual(f"{float(ks_2samp(x, y, exact='fraction').pvalue):.6g}", p1)
        rng = np.random.default_rng([0, 7])
        q = ks_2samp(rng.normal(size=500), rng.normal(size=500) + 0.05, exact="fraction").pvalue
        self.assertEqual(f"{float(q):.6g}", p2)


class TestCounts(unittest.TestCase):
    def test_number_of_tests(self):
        n, = find(r"runs (\d+) tests\.")
        here = os.path.join(ROOT, "tests")
        suite = unittest.TestLoader().discover(here, top_level_dir=here)
        self.assertEqual(int(n), suite.countTestCases())

    def test_problem_counts(self):
        p, a, c = find(r"on ([\d,]+) small problems x (\d) alternatives = ([\d,]+) checks")
        with open(os.path.join(ROOT, "tests", "test_exactness.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn(f"self.assertEqual(len(PROBLEMS), {p.replace(',', '')})", src)
        self.assertIn(f"self.assertEqual(checked, {c.replace(',', '')})", src)
        self.assertEqual(int(p.replace(",", "")) * int(a), int(c.replace(",", "")))
        k, = find(r"equality with scipy's exact p-value \((\d+) checks\)")
        with open(os.path.join(ROOT, "tests", "test_scipy.py"), encoding="utf-8") as f:
            self.assertIn(f"self.assertEqual(checked, {k})", f.read())
        mx, = find(r"problems with up to (\d+) values per sample")
        with open(os.path.join(ROOT, "tests", "test_float_bound.py"), encoding="utf-8") as f:
            self.assertIn(f"rng.integers(50, {int(mx) + 1})", f.read())

    def test_example_scipy_value(self):
        s, v = find(r"returns the statistic ([\d.]+) and a p-value of ([\d.]+)\.")
        if SAME_SCIPY:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = demo.stats.ks_2samp([2, 3, 3, 4, 4, 4, 5, 5, 5, 5], [1, 2, 2, 3, 3, 3, 4, 4, 5, 5])
            self.assertEqual((repr(float(r.statistic)), repr(float(r.pvalue))), (s, v))

    def test_statistic_example(self):
        """The three values in the paragraph on the statistic are the ones tests/test_scipy.py asserts, and the
        example's exact value is 3/10."""
        a, b, c = find(r"scipy 1\.17\.1 returned ([\d.]+), scipy 1\.18\.1 returned ([\d.]+), and kstied returns "
                       r"([\d.]+)\. The p-value")
        with open(os.path.join(ROOT, "tests", "test_scipy.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn(f'seen = {{"1.17.1": "{a}", "1.18.1": "{b}"}}', src)
        self.assertIn(f'self.assertEqual(repr(ours.statistic), "{c}")', src)
        self.assertEqual(ks_2samp([2, 3, 3, 4, 4, 4, 5, 5, 5, 5], [1, 2, 2, 3, 3, 3, 4, 4, 5, 5]).statistic, 3 / 10)
        self.assertEqual(float(c), 1 / 30)

    def test_bruteforce_limit_and_size_claims(self):
        lim, = find(r"refuses problems with more than ([\d,]+) splits")
        import inspect
        self.assertEqual(inspect.signature(kstied.permutation_pvalue_bruteforce).parameters["max_splits"].default,
                         int(lim.replace(",", "")))


if __name__ == "__main__":
    unittest.main()
