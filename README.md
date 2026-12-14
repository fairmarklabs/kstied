# kstied

The exact p-value of the two-sample Kolmogorov-Smirnov test when the data have ties: counts, ratings, rounded
measurements.

- **Small tied problems.** On 300 random problems with ties (m and n from 3 to 8, integer values 1 to 4, seed 0),
  scipy 1.18.1's `ks_2samp(method='exact')` differed from the p-value found by full enumeration of all splits by
  more than 1e-9 in 210 of 300 problems; kstied in 0 of 300.
- **In practice.** At m = n = 50 on five-level data (2,000 simulated pairs per setting, seed 0, reject when
  p <= 0.05), scipy's `ks_2samp` with its default method detected the shift in 43.60% of trials and kstied in
  64.10%. With no shift, the rejection rates were 0.35% (scipy) and 3.40% (kstied); the nominal level is 5%.

Both statements are printed by one command (about 4 s; 3.7 to 4.1 s in the 5 runs below):

```
python -m kstied.demo
```

Install (numpy is the only dependency; scipy is optional and only used for the comparisons):

```
pip install git+https://github.com/fairmarklabs/kstied
pip install "kstied[compare] @ git+https://github.com/fairmarklabs/kstied"     # with scipy, for the demo's comparisons
```

## What scipy does with ties

scipy documents `ks_2samp` for samples from continuous distributions, where ties have probability zero. On
tied data it still returns a p-value, without a warning, and that value is computed as if there were no ties. In
the runs above the result was a test that rejected less often than its level allows and missed real differences.
This is a gap, not a broken promise. **Without ties nothing changes**: kstied's p-value
then equals scipy's exact p-value (difference at most 1e-12 in the demo's 300 problems and in the tests).

## Use

```python
from kstied import ks_2samp

x = [2, 3, 3, 4, 4, 4, 5, 5, 5, 5]      # ratings, group A
y = [1, 2, 2, 3, 3, 3, 4, 4, 5, 5]      # ratings, group B
res = ks_2samp(x, y)
print(res.statistic)                    # 0.3
print(res.pvalue)                       # 0.4479205005520795
print(res.statistic_location, res.statistic_sign)    # 3 -1
print(res.n_distinct, res.n_tied)       # 5 19
print(ks_2samp(x, y, alternative="less").pvalue)     # 0.22429041546688605
```

For these ratings scipy 1.18.1's `ks_2samp(x, y)` returns the statistic 0.30000000000000004 and a p-value of 0.7869297884777761.

The statistic is the exact value (3/10 here), rounded once. scipy forms it as a difference of two rounded
fractions, so its last digits can differ from kstied's, and they depend on the scipy version: for a problem with
D- = 1/30 (in `tests/test_scipy.py`) scipy 1.17.1 returned 0.033333333333333326, scipy 1.18.1 returned
0.03333333333333344, and kstied returns 0.03333333333333333. The p-value does not depend on any of this: it is
computed from integers.

```python
from kstied import ks_2samp, permutation_pvalue_bruteforce

x = [2, 3, 3, 4, 4, 4, 5, 5, 5, 5]
y = [1, 2, 2, 3, 3, 3, 4, 4, 5, 5]
print(ks_2samp(x, y, exact="fraction").pvalue)        # 1217/2717
print(permutation_pvalue_bruteforce(x, y))            # 1217/2717
```

`ks_2samp(x, y, alternative="two-sided", exact="float")`

- `x`, `y`: 1-D arrays (or lists) of real, finite numbers. NaN raises `ValueError`, so does inf; empty samples,
  more than one dimension, strings, booleans and complex numbers are refused.
- `alternative`: `"two-sided"`, `"less"` or `"greater"`, with scipy's meaning. `"greater"`: the statistic is
  D+ = max(F_x - F_y), large when x tends to be smaller than y. `"less"`: D- = max(F_y - F_x). `"two-sided"`:
  max |F_x - F_y|.
- `exact`: `"float"` (default, float64) or `"fraction"` (exact `fractions.Fraction`, slower; meant for checking
  small and medium problems).
- Returns `KSResult` with `statistic` (the exact value rounded once to float64), `pvalue`, `statistic_location`
  (the smallest pooled value at which the statistic is attained), `statistic_sign` (+1 or -1 as in scipy; +1 for
  `"two-sided"` when D+ and D- are exactly equal), `alternative`, `n_distinct` (distinct pooled values), `n_tied` (pooled observations whose value
  occurs more than once; 0 means no ties) and `rel_error_bound`. It unpacks as `statistic, pvalue = ks_2samp(x, y)`.

`permutation_pvalue_bruteforce(x, y, alternative)` lists every split and returns the exact `Fraction`; it refuses
problems with more than 2,000,000 splits.

## What "exact with ties" means

Pool the two samples; the p-value is the share of all C(m + n, m) ways to pick which m of the pooled values form
the first sample whose statistic is at least the observed one. With ties the empirical distribution functions are
compared only at the end of each block of tied values, the only places where both are defined, so tied values can
not be split apart by an arbitrary order.

This is a permutation test: it is exact given the observed values, under the hypothesis that the two samples come
from the same distribution. Without ties it is the classical exact Kolmogorov-Smirnov distribution.

## Method and error bound

With i values of x among the first c pooled values, F_x - F_y = (i(m + n) - cm) / (mn), so the statistic is
compared as an integer, never as a float. A dynamic program walks through the sorted pooled sample, one value at
a time, keeping the probability of every number i of x values taken so far; the next value belongs to x with
probability (m - i) / (m + n - c), which is the uniform distribution over all splits. At the end of each block of
ties, the splits whose statistic has reached the observed one are removed, and the p-value is the sum of all
removed probability: a sum of positive terms, so a small p-value keeps its relative accuracy. Only states that
still hold probability are updated.

**Error bound.** With N = m + n and u = 2^-53, the float result p̂ satisfies

    |p̂ - p| <= gamma * p + 1e-300,    gamma = (3N + 1) u / (1 - (3N + 1) u)

Every step makes at most three rounding errors on each path (a transition probability, a product, a sum), all
terms are positive, and the removed terms are added with `math.fsum` (one more rounding). The second term covers
values
below the normal float range (2^-1022). For N = 4000, gamma = 1.33e-12. So the relative error is at most gamma
for p-values above about 1e-280; below that, or when the result is 0.0 (the exact value is below the float
range), use `exact="fraction"`. The bound is returned as `res.rel_error_bound`.

`exact="fraction"` uses a second, separate program over the blocks with Python integers: a block of t tied values
moves i to i + a in C(t, a) ways, and the p-value is a `Fraction` with denominator C(m + n, m).

## Limits

- Two samples only. The one-sample test against a fixed distribution is not covered.
- A permutation test: the p-value is conditional on the observed pooled values.
- Time grows with N times the number of live states, at most (m + n)(min(m, n) + 1) updates; memory grows as
  m + n. On one Windows PC (Python 3.13.15, numpy 2.5.3), m = n = 2000 on ten levels took 0.015 to 0.016 s (the
  demo's Part 4, fastest of 3 calls, 5 runs). Without ties and with a large statistic (normal data shifted by
  1.5, D = 0.5472, exact p-value below the float range, returned as 0.0) m = n = 20000 took 1.144 to 1.175 s
  (3 calls). The largest problem run was m = n = 100000 without ties (normal data shifted by 0.01,
  D = 0.0069, p = 0.01735) in 2.760 s (one call).
- `exact="fraction"` is meant for checking: m = n = 500 on ten levels (p = 0.846745) took 0.011 s, without ties
  (p = 0.995953) 0.021 s (one call each).
- Values are compared exactly as given (integers as integers, otherwise as floats): values that differ only by
  float noise are not ties. Quantize them first if they should be.

The demo runs on this PC (Python 3.13.15, numpy 2.5.3, scipy 1.18.1, Windows AMD64), seed 0:

| run | kstied s, m = n = 2000 | scipy s | kstied p | scipy p | whole command s |
|---|---|---|---|---|---|
| 1 | 0.016 | 0.001 | 0.000425407 | 0.00167865 | 4.0 |
| 2 | 0.015 | 0.001 | 0.000425407 | 0.00167865 | 3.7 |
| 3 | 0.015 | 0.001 | 0.000425407 | 0.00167865 | 3.9 |
| 4 | 0.015 | 0.001 | 0.000425407 | 0.00167865 | 3.9 |
| 5 | 0.016 | 0.001 | 0.000425407 | 0.00167865 | 4.1 |

Run 1 printed:

```
kstied 0.1.0 | Python 3.13.15 | numpy 2.5.3 | scipy 1.18.1 | Windows AMD64
Part 1: 300 small tied problems (m, n = 3..8, values 1..4, seed 0); truth = full enumeration of all splits
  scipy 1.18.1 ks_2samp(method='exact'): differs from the enumerated p-value by more than 1e-9 in 210 of 300
  kstied: differs by more than 1e-9 in 0 of 300; exact='fraction' equal to it in 300 of 300
  largest scipy difference 0.5000: scipy 0.9643, exact 0.4643 = 13/28 (x = [1, 3, 1, 3, 1], y = [3, 4, 1], two-sided)
Part 2: 300 problems without ties (normal data, m, n = 3..12, seed 0)
  kstied and scipy ks_2samp(method='exact') differ by more than 1e-12 in 0 of 300 (largest difference 3.3e-16)
Part 3: m = n = 50, five levels, 2000 simulated pairs per setting, seed 0, reject when p <= 0.05
  null  (both from 0.1/0.2/0.4/0.2/0.1): scipy ks_2samp (default method) rejects 7 of 2000 (0.35%); kstied rejects 68 of 2000 (3.40%)
  shift (y from 0.05/0.1/0.3/0.3/0.25): scipy ks_2samp (default method) detects 872 of 2000 (43.60%); kstied detects 1282 of 2000 (64.10%)
Part 4: m = n = 2000, ten levels, seed 0: kstied p = 0.000425407 in 0.016 s (fastest of 3 runs); scipy p = 0.00167865 in 0.001 s (1 run)
  m = n = 200: exact='fraction' p = 0.0362083; float mode relative difference 1.7e-16 (stated bound 1.3e-13)
total wall time 4.0 s
RESULT: OK: kstied matched full enumeration and, without ties, scipy's exact p-value
```

The demo exits with code 1 if kstied differs from enumeration (Part 1) or, without ties, from scipy (Part 2), if
its rejection rate with no shift exceeds 5% by more than three binomial standard errors (Part 3), or if the float
mode differs from `exact="fraction"` by more than the bound (Part 4). It does not fail if a future scipy handles
ties; it then prints that scipy agreed. Without scipy it skips the comparisons and says so. Options: `--seed`,
`--cases`, `--sims`, `--skip-power`, `--skip-size`. Timings and simulated rates are statements about these runs
and seeds.

## How it is tested

`python -m unittest discover tests` runs 53 tests. They include:

- Full enumeration as the truth on 1,200 small problems x 3 alternatives = 3,600 checks: heavy ties (1 to 3
  levels), moderate ties, all values equal, one sample constant, disjoint supports, m or n = 1, unbalanced sizes,
  no ties. `exact="fraction"` must equal the enumerated value exactly; the float mode must be within its bound.
  The enumeration itself is compared with a plain pure-Python reference built from the definition.
- The float mode against `exact="fraction"` on problems with up to 300 values per sample, with exact p-values down
  to about 9e-153, all within the bound; and a disjoint pair with m = n = 600 whose exact p-value (about 1e-360)
  is below the float range, where the float result stays below 1e-300.
- Without ties, equality with scipy's exact p-value (432 checks). The statistic, its location and its sign
  against the definition computed with fractions; the statistic against scipy's within a few units of rounding,
  and scipy's location and sign against the exact differences, on tied, untied and float32 data.
- Invariance under increasing transformations, under a decreasing one and under swapping the samples (both with
  the alternative mirrored); every input error; the demo at small sizes with each of its exit codes; that every
  number in this README is printed by the demo or recomputed by a test.

No test asserts what scipy's p-value is on tied data. One test quotes the last digits of scipy's statistic for
the two scipy versions it was run on (1.17.1 and 1.18.1) and asserts nothing about them on any other version.
The suite was run on Windows (Python 3.13.15, numpy 2.5.3, scipy 1.18.1) and in two Linux containers
(Python 3.12.15, numpy 2.5.2, scipy 1.18.1; Python 3.11.17, numpy 2.4.6, scipy 1.17.1). Nothing was run on macOS.

## Related work

- R has this already. The news for R 4.2.0 says: "`ks.test()` now provides exact p-values also with ties and MC
  p-values in the two-sample (Smirnov) case." (`psmirnov`). Its documentation credits Schröer (1991) and Schröer
  and Trenkler (1995). The p-value here is the same permutation distribution, so nothing in the definition is
  new. R was not run or compared here.
- scipy issue #6575 ("Behavior of stats.ks_2samp for ties needs investigating", opened 2016-09-14) was closed on
  2024-10-22 with the comment that `ks_2samp` is documented for continuous distributions, so ties are outside its
  current scope. scipy issue #14434, a request for a Kolmogorov-Smirnov test for discrete distributions (opened
  2021-07-19), was open when checked on 2026-12-13.
- A search on 2026-12-13 found no standalone Python package for the tied case; two projects carry a small port of
  the R routine inside their own code.
- What this package adds: the tied case for Python with numpy as the only dependency, a float mode with a stated
  error bound, an exact mode in fractions, and one command that checks both against a full listing of all splits.

## License

Apache-2.0. See LICENSE.
