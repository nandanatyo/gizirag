"""Statistical comparison of the two retrieval methods (Subbab 4.3.5 and 4.5.5).

Main test for continuous per-question scores: the paired randomization (sign-flip) test
recommended by Smucker et al. (2007), with the paired t-test as a complement. Binary
Recall@K outcomes use McNemar's test (exact when fewer than 25 discordant pairs).
Because questions are nested in documents, confidence intervals come from a cluster
bootstrap that resamples whole documents. Holm's procedure controls each test family.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PairedTestResult:
    mean_difference: float
    p_value: float
    method: str
    n: int


def paired_randomization_test(
    x: Sequence[float],
    y: Sequence[float],
    n_permutations: int = 10_000,
    seed: int = 0,
    exact_max: int = 16,
) -> PairedTestResult:
    """Two-sided sign-flip test on the mean of paired differences.

    Under H0 the method labels within a pair are exchangeable, so each difference keeps
    or flips its sign with probability 1/2. Zero differences do not change when flipped,
    so with m non-zero differences there are 2**m distinct sign patterns. When m is small
    all of them are enumerated (exact p value); otherwise ``n_permutations`` random
    patterns are drawn and p = (b + 1) / (B + 1).
    """
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    d = d[~np.isnan(d)]
    n = d.size
    observed = abs(d.mean())
    nonzero = d[d != 0]
    m = nonzero.size
    tol = 1e-12 * max(1.0, observed)
    if m == 0:
        return PairedTestResult(0.0, 1.0, "exact", n)
    if m <= exact_max:
        patterns = np.arange(2**m, dtype=np.int64)[:, None] >> np.arange(m)
        signs = 1.0 - 2.0 * (patterns & 1)
        means = np.abs(signs @ nonzero) / n
        p = float(np.mean(means >= observed - tol))
        return PairedTestResult(float(d.mean()), p, "exact", n)
    rng = np.random.default_rng(seed)
    exceed = 0
    for start in range(0, n_permutations, 1000):
        size = min(1000, n_permutations - start)
        signs = rng.choice((-1.0, 1.0), size=(size, n))
        exceed += int(np.sum(np.abs(signs @ d) / n >= observed - tol))
    p = (exceed + 1) / (n_permutations + 1)
    return PairedTestResult(float(d.mean()), p, f"monte_carlo_{n_permutations}", n)


def paired_t_test(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    res = stats.ttest_rel(x, y, nan_policy="omit")
    return {"t": float(res.statistic), "p_value": float(res.pvalue), "df": float(res.df)}


def cohen_dz(x: Sequence[float], y: Sequence[float]) -> float:
    """Standardized mean of paired differences."""
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    d = d[~np.isnan(d)]
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else 0.0


@dataclass(frozen=True)
class McNemarResult:
    b: int  # method A correct, method B wrong
    c: int  # method A wrong, method B correct
    statistic: float | None
    p_value: float
    exact: bool
    odds_ratio: float


def mcnemar_test(a: Sequence[bool], b: Sequence[bool], exact_below: int = 25) -> McNemarResult:
    a = np.asarray(a, dtype=bool)
    b_arr = np.asarray(b, dtype=bool)
    n_b = int(np.sum(a & ~b_arr))
    n_c = int(np.sum(~a & b_arr))
    discordant = n_b + n_c
    if discordant == 0:
        return McNemarResult(0, 0, None, 1.0, True, 1.0)
    odds = n_b / n_c if n_c else float("inf")
    if discordant < exact_below:
        p = stats.binomtest(n_b, discordant, 0.5).pvalue
        return McNemarResult(n_b, n_c, None, float(p), True, odds)
    chi2 = (abs(n_b - n_c) - 1) ** 2 / discordant  # continuity-corrected
    p = stats.chi2.sf(chi2, df=1)
    return McNemarResult(n_b, n_c, float(chi2), float(p), False, odds)


def cluster_bootstrap_ci(
    differences: Sequence[float],
    clusters: Sequence[str],
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile CI of the mean difference, resampling whole documents with replacement."""
    d = np.asarray(differences, dtype=np.float64)
    keep = ~np.isnan(d)
    d = d[keep]
    labels = np.asarray(clusters)[keep]
    _, group = np.unique(labels, return_inverse=True)
    sums = np.bincount(group, weights=d)
    counts = np.bincount(group).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, sums.size, size=(n_boot, sums.size))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def holm(p_values: Mapping[str, float], alpha: float = 0.05) -> dict[str, dict[str, float]]:
    """Holm step-down adjustment within one family of tests."""
    names = sorted(p_values, key=p_values.get)
    m = len(names)
    adjusted: dict[str, dict[str, float]] = {}
    running = 0.0
    still_rejecting = True
    for i, name in enumerate(names):
        running = max(running, min(1.0, (m - i) * p_values[name]))
        still_rejecting = still_rejecting and p_values[name] <= alpha / (m - i)
        adjusted[name] = {
            "p_value": p_values[name],
            "p_holm": running,
            "reject": bool(still_rejecting),
        }
    return adjusted


def icc1(values: Sequence[float], clusters: Sequence[str]) -> float:
    """One-way random-effects ICC(1) for unequal cluster sizes (ANOVA estimator)."""
    x = np.asarray(values, dtype=np.float64)
    keep = ~np.isnan(x)
    x = x[keep]
    _, group = np.unique(np.asarray(clusters)[keep], return_inverse=True)
    k = group.max() + 1
    n_total = x.size
    sizes = np.bincount(group).astype(np.float64)
    means = np.bincount(group, weights=x) / sizes
    grand = x.mean()
    ms_between = np.sum(sizes * (means - grand) ** 2) / (k - 1)
    ms_within = np.sum((x - means[group]) ** 2) / (n_total - k)
    n0 = (n_total - np.sum(sizes**2) / n_total) / (k - 1)
    denominator = ms_between + (n0 - 1) * ms_within
    return float((ms_between - ms_within) / denominator) if denominator > 0 else 0.0


def effective_sample_size(n: int, mean_cluster_size: float, icc: float) -> float:
    """Kish design effect: n / (1 + (m - 1) * rho)."""
    return n / (1.0 + (mean_cluster_size - 1.0) * max(icc, 0.0))


def minimum_detectable_dz(n: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest standardized paired effect detectable with the given n, alpha and power."""
    return float((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) / np.sqrt(n))
