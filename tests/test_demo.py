"""The demo command at small sizes: output lines, exit codes, argument rules. Its exit code depends only on
kstied's own results, never on scipy's p-values for tied data."""
import contextlib
import dataclasses
import io
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kstied import demo, ks_2samp, permutation_pvalue_bruteforce       # noqa: E402

SMALL = ["--cases", "24", "--sims", "60", "--skip-size"]


def run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = demo.main(argv)
    return code, buf.getvalue()


class Demo(unittest.TestCase):
    def test_small_run_passes_and_prints_the_result_lines(self):
        code, out = run(["--cases", "24", "--sims", "60"])
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"kstied 0\.1\.0 \| Python \S+ \| numpy \S+ \| scipy \S+ \|")
        self.assertIn("Part 1: 24 small tied problems (m, n = 3..8, values 1..4, seed 0)", out)
        self.assertIn("kstied: differs by more than 1e-9 in 0 of 24; exact='fraction' equal to it in 24 of 24", out)
        self.assertIn("Part 3: m = n = 50, five levels, 60 simulated pairs per setting, seed 0", out)
        self.assertRegex(out, r"Part 4: m = n = 2000, ten levels, seed 0: kstied p = \S+ in [\d.]+ s")
        self.assertRegex(out, r"float mode relative difference \S+ \(stated bound 1\.3e-13\)")
        self.assertRegex(out, r"total wall time [\d.]+ s")
        self.assertTrue(out.rstrip().endswith("without ties, scipy's exact p-value"), out[-200:])
        if demo.stats is not None:
            self.assertRegex(out, r"ks_2samp\(method='exact'\): differs from the enumerated p-value by more than "
                                  r"1e-9 in \d+ of 24")
            self.assertRegex(out, r"differ by more than 1e-12 in 0 of 24")

    def test_exit_code_does_not_depend_on_scipy_ties(self):
        """If scipy returned the enumerated p-value on tied data, the command still passes and says so."""
        if demo.stats is None:
            self.skipTest("scipy is not installed")

        class Exact:
            @staticmethod
            def ks_2samp(x, y, alternative="two-sided", method="auto"):
                return ks_2samp(x, y, alternative)
        with mock.patch.object(demo, "stats", Exact):
            code, out = run(SMALL)
        self.assertEqual(code, 0, out)
        self.assertIn("in 0 of 24", out)
        self.assertIn("scipy agreed with enumeration on all 24 problems in this run", out)

    def test_runs_without_scipy(self):
        with mock.patch.object(demo, "stats", None), mock.patch.object(demo, "scipy", None):
            code, out = run(SMALL)
        self.assertEqual(code, 0, out)
        self.assertIn("scipy not installed", out)
        self.assertIn("scipy is not installed: scipy comparison skipped", out)
        self.assertIn("Part 2: skipped (scipy is not installed)", out)
        self.assertIn("scipy is not installed: scipy rates skipped", out)
        self.assertNotIn("ks_2samp(method='exact')", out)

    def test_fails_when_kstied_differs_from_enumeration(self):
        def off(x, y, alternative="two-sided", exact="float"):
            r = ks_2samp(x, y, alternative, exact)
            return dataclasses.replace(r, pvalue=r.pvalue * 0.5 + (0.5 if exact == "float" else 0))
        with mock.patch.object(demo, "ks_2samp", off):
            code, out = run(SMALL + ["--skip-power"])
        self.assertEqual(code, 1, out)
        self.assertIn("RESULT: FAIL: kstied differs from enumeration in Part 1", out)

    def test_fails_when_null_rejection_rate_is_too_high(self):
        def always_small(x, y, alternative="two-sided", exact="float"):
            r = ks_2samp(x, y, alternative, exact)
            if len(x) == demo.POWER_N:
                return dataclasses.replace(r, pvalue=0.0)
            return r
        with mock.patch.object(demo, "ks_2samp", always_small):
            code, out = run(SMALL)
        self.assertEqual(code, 1, out)
        self.assertIn("kstied null rejection rate 1.0000 above", out)

    def test_fails_when_float_differs_from_fraction(self):
        def off(x, y, alternative="two-sided", exact="float"):
            r = ks_2samp(x, y, alternative, exact)
            if exact == "float" and len(x) == demo.FRACTION_N:
                return dataclasses.replace(r, pvalue=r.pvalue * (1 + 1e-9))
            return r
        with mock.patch.object(demo, "ks_2samp", off):
            code, out = run(["--cases", "3", "--skip-power"])
        self.assertEqual(code, 1, out)
        self.assertIn("float mode differs from exact='fraction' by more than the stated bound", out)

    def test_argument_rules(self):
        for argv in (["--cases", "0"], ["--sims", "0"], ["--seed", "-1"], ["--cases", "x"], ["--nope"]):
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm:
                        demo.parse_args(argv)
                self.assertEqual(cm.exception.code, 2)
        a = demo.parse_args([])
        self.assertEqual((a.seed, a.cases, a.sims, a.skip_power, a.skip_size), (0, 300, 2000, False, False))

    def test_skip_flags(self):
        code, out = run(["--cases", "2", "--skip-power", "--skip-size"])
        self.assertEqual(code, 0)
        self.assertNotIn("Part 3", out)
        self.assertNotIn("Part 4", out)

    def test_bruteforce_is_the_part1_truth(self):
        self.assertIs(demo.permutation_pvalue_bruteforce, permutation_pvalue_bruteforce)


if __name__ == "__main__":
    unittest.main()
