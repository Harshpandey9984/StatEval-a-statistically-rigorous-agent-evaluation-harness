"""Paired hypothesis tests: exact/Monte Carlo sign-flip permutation test and McNemar's test."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest

from stateval.stats.bootstrap import paired_bootstrap_diff_ci


@dataclass
class TestResult:
    """Result of a paired statistical hypothesis test."""

    statistic: float
    p_value: float
    mean_diff: float
    ci_low: float
    ci_high: float
    standardized_effect: float
    n_pairs: int
    method: str


def paired_signflip_test(
    rates_a: np.ndarray,
    rates_b: np.ndarray,
    n_perm: int = 10_000,
    rng: np.random.Generator | None = None,
    confidence: float = 0.95,
    n_boot: int = 10_000,
) -> TestResult:
    """Two-sided paired sign-flip permutation test on per-task pass-rate differences.

    Adds +1 to numerator and denominator so p-value is never zero and remains valid.
    """
    local_rng = rng or np.random.default_rng()
    a = np.asarray(rates_a, dtype=float)
    b = np.asarray(rates_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")

    mask = np.isfinite(a) & np.isfinite(b)
    d = a[mask] - b[mask]
    m = d.size
    if m == 0:
        raise ValueError("No valid paired observations")

    obs_mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if m > 1 else 0.0
    std_eff = obs_mean / sd if sd > 1e-12 else 0.0

    # Chunk permutations to bound memory while staying vectorized
    chunk_size = 2000
    exceed = 0
    remaining = n_perm
    abs_obs = abs(obs_mean)
    while remaining > 0:
        cur = min(chunk_size, remaining)
        signs = local_rng.choice([-1.0, 1.0], size=(cur, m))
        perm_means = (signs * d[None, :]).mean(axis=1)
        exceed += int(np.sum(np.abs(perm_means) >= abs_obs - 1e-12))
        remaining -= cur

    p_val = (exceed + 1) / (n_perm + 1)
    ci_low, ci_high = paired_bootstrap_diff_ci(
        a[mask], b[mask], n_boot=n_boot, confidence=confidence, rng=local_rng
    )

    return TestResult(
        statistic=obs_mean,
        p_value=float(p_val),
        mean_diff=obs_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        standardized_effect=float(std_eff),
        n_pairs=m,
        method="paired_signflip_permutation",
    )


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> TestResult:
    """Exact two-sided McNemar test for single-run binary paired outcomes (0/1)."""
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    mask = np.isfinite(a) & np.isfinite(b)
    ab = a[mask].astype(int)
    bb = b[mask].astype(int)
    n = ab.size
    if n == 0:
        raise ValueError("No valid paired binary observations")

    b_only = int(np.sum((ab == 1) & (bb == 0)))
    c_only = int(np.sum((ab == 0) & (bb == 1)))
    discordant = b_only + c_only
    mean_diff = float(np.mean(ab - bb))

    if discordant == 0:
        p_val = 1.0
    else:
        res = binomtest(k=min(b_only, c_only), n=discordant, p=0.5, alternative="two-sided")
        p_val = float(res.pvalue)

    sd = float(np.std(ab - bb, ddof=1)) if n > 1 else 0.0
    std_eff = mean_diff / sd if sd > 1e-12 else 0.0
    return TestResult(
        statistic=float(b_only - c_only),
        p_value=p_val,
        mean_diff=mean_diff,
        ci_low=mean_diff,
        ci_high=mean_diff,
        standardized_effect=float(std_eff),
        n_pairs=n,
        method="mcnemar_exact",
    )
