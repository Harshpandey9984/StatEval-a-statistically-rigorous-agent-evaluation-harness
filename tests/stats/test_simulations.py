"""Monte Carlo statistical simulation tests: coverage, FPR/FWER, power, and naive vs. cluster."""

from __future__ import annotations

import numpy as np
import pytest

from stateval.stats import (
    cluster_bootstrap_ci,
    holm_adjust,
    naive_pooled_bootstrap_ci,
    paired_signflip_test,
)


def _simulate_coverage(
    *, reps: int, n_tasks: int = 50, k_runs: int = 5, n_boot: int = 800
) -> tuple[float, float]:
    rng = np.random.default_rng(20260101)
    # Beta(1.2, 0.8) gives mean 0.60 and substantial between-task heterogeneity (high ICC)
    alpha_b, beta_b = 1.2, 0.8
    true_mean = alpha_b / (alpha_b + beta_b)

    cluster_hits = 0
    naive_hits = 0
    for _ in range(reps):
        p_tasks = rng.beta(alpha_b, beta_b, size=n_tasks)
        mat = (rng.random((n_tasks, k_runs)) < p_tasks[:, None]).astype(float)

        c_res = cluster_bootstrap_ci(mat, n_boot=n_boot, rng=rng)
        if c_res.ci_low <= true_mean <= c_res.ci_high:
            cluster_hits += 1

        _, n_lo, n_hi = naive_pooled_bootstrap_ci(mat, n_boot=n_boot, rng=rng)
        if n_lo <= true_mean <= n_hi:
            naive_hits += 1

    return cluster_hits / reps, naive_hits / reps


def _simulate_fpr_and_fwer(
    *, reps: int, n_tasks: int = 40, k_runs: int = 5, n_perm: int = 400
) -> tuple[float, float]:
    rng = np.random.default_rng(20260202)
    single_reject = 0
    fwer_reject = 0

    for _ in range(reps):
        p_tasks = rng.beta(1.5, 1.0, size=n_tasks)
        # Four identical agents sharing task difficulty
        mats = [(rng.random((n_tasks, k_runs)) < p_tasks[:, None]).astype(float) for _ in range(4)]
        rates = [m.mean(axis=1) for m in mats]

        pvals = []
        for i in range(4):
            for j in range(i + 1, 4):
                res = paired_signflip_test(rates[i], rates[j], n_perm=n_perm, n_boot=200, rng=rng)
                pvals.append(res.p_value)

        if pvals[0] < 0.05:
            single_reject += 1
        adj = holm_adjust(pvals)
        if any(p < 0.05 for p in adj):
            fwer_reject += 1

    return single_reject / reps, fwer_reject / reps


def _simulate_power(
    *, reps: int, n_tasks: int, delta: float, k_runs: int = 5, n_perm: int = 400
) -> float:
    rng = np.random.default_rng(20260303 + n_tasks + int(delta * 100))
    rejects = 0
    for _ in range(reps):
        base = rng.uniform(0.25, 0.70, size=n_tasks)
        p_a = np.clip(base + delta, 0.02, 0.98)
        p_b = base
        ra = (rng.random((n_tasks, k_runs)) < p_a[:, None]).mean(axis=1)
        rb = (rng.random((n_tasks, k_runs)) < p_b[:, None]).mean(axis=1)
        res = paired_signflip_test(ra, rb, n_perm=n_perm, n_boot=100, rng=rng)
        if res.p_value < 0.05:
            rejects += 1
    return rejects / reps


def test_fast_ci_simulations() -> None:
    """Fast simulation sanity checks executed in CI."""
    c_cov, n_cov = _simulate_coverage(reps=120, n_tasks=45, k_runs=5, n_boot=500)
    assert 0.88 <= c_cov <= 0.99
    assert n_cov < c_cov  # naive pooling strictly under-covers when ICC > 0

    single_fpr, fwer = _simulate_fpr_and_fwer(reps=100, n_tasks=35, k_runs=5, n_perm=300)
    assert single_fpr <= 0.12
    assert fwer <= 0.10

    p_small = _simulate_power(reps=80, n_tasks=15, delta=0.15)
    p_large = _simulate_power(reps=80, n_tasks=50, delta=0.15)
    assert p_large > p_small


@pytest.mark.slow
def test_full_monte_carlo_simulations() -> None:
    """Full 1,000-replicate simulation verification (nominal ~95% coverage, <=5% FWER)."""
    c_cov, n_cov = _simulate_coverage(reps=1000, n_tasks=50, k_runs=5, n_boot=1000)
    assert 0.92 <= c_cov <= 0.975, f"Cluster coverage {c_cov:.3f} outside [0.92, 0.975]"
    assert n_cov < 0.85, f"Expected naive pooled coverage < 0.85, got {n_cov:.3f}"

    single_fpr, fwer = _simulate_fpr_and_fwer(reps=500, n_tasks=40, k_runs=5, n_perm=500)
    assert 0.025 <= single_fpr <= 0.08, f"Single-test FPR {single_fpr:.3f}"
    assert fwer <= 0.07, f"Holm FWER {fwer:.3f}"

    p_small_delta = _simulate_power(reps=250, n_tasks=40, delta=0.08)
    p_large_delta = _simulate_power(reps=250, n_tasks=40, delta=0.20)
    assert p_large_delta > p_small_delta + 0.25
