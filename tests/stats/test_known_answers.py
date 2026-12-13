"""Cross-check statistical functions against statsmodels, scipy, and brute-force enumeration."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.stats import bootstrap as scipy_bootstrap
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from stateval.stats import (
    budget_curve,
    classical_sample_size,
    cluster_bootstrap_ci,
    holm_adjust,
    icc_oneway,
    mcnemar_test,
    paired_signflip_test,
    pass_at_k,
    pass_hat_k,
    tiers,
    wilson_interval,
)


def test_passk_matches_bruteforce_enumeration() -> None:
    for n in range(1, 7):
        for c in range(0, n + 1):
            outcomes = [1] * c + [0] * (n - c)
            for k in range(1, n + 1):
                subsets = list(itertools.combinations(outcomes, k))
                bf_at = sum(1 for s in subsets if any(s)) / len(subsets)
                bf_hat = sum(1 for s in subsets if all(s)) / len(subsets)
                assert pass_at_k(n, c, k) == pytest.approx(bf_at, abs=1e-12)
                assert pass_hat_k(n, c, k) == pytest.approx(bf_hat, abs=1e-12)


@pytest.mark.parametrize("n", [1, 5, 20, 100])
@pytest.mark.parametrize("frac", [0.0, 0.2, 0.5, 0.8, 1.0])
def test_wilson_matches_statsmodels(n: int, frac: float) -> None:
    c = round(n * frac)
    lo, hi = wilson_interval(c, n, confidence=0.95)
    sm_lo, sm_hi = proportion_confint(c, n, alpha=0.05, method="wilson")
    assert lo == pytest.approx(sm_lo, abs=1e-10)
    assert hi == pytest.approx(sm_hi, abs=1e-10)


def test_holm_matches_statsmodels() -> None:
    pvals = [0.04, 0.001, 0.25, 0.012, 0.049, 0.80]
    ours = holm_adjust(pvals)
    _, sm_adj, _, _ = multipletests(pvals, alpha=0.05, method="holm")
    assert ours == pytest.approx(sm_adj.tolist(), abs=1e-10)


def test_cluster_bootstrap_sanity_and_degenerate() -> None:
    rng = np.random.default_rng(42)
    mat = (rng.random((30, 5)) < 0.72).astype(float)
    res = cluster_bootstrap_ci(mat, n_boot=5000, rng=np.random.default_rng(7))

    task_means = mat.mean(axis=1)
    sp = scipy_bootstrap(
        (task_means,),
        np.mean,
        n_resamples=5000,
        method="percentile",
        random_state=np.random.default_rng(7),
    )
    assert res.mean == pytest.approx(float(task_means.mean()), abs=1e-12)
    assert res.ci_low == pytest.approx(float(sp.confidence_interval.low), abs=0.02)
    assert res.ci_high == pytest.approx(float(sp.confidence_interval.high), abs=0.02)

    # Degenerate all-ones falls back to Wilson
    all_ones = np.ones((10, 5), dtype=float)
    deg = cluster_bootstrap_ci(all_ones, rng=np.random.default_rng(1))
    assert deg.degenerate is True
    assert deg.ci_low < 1.0
    assert deg.ci_high == pytest.approx(1.0)


def test_missing_nan_task_exclusion() -> None:
    mat = np.array(
        [
            [1.0, 0.0, np.nan],
            [np.nan, np.nan, np.nan],  # excluded
            [1.0, 1.0, 1.0],
        ]
    )
    res = cluster_bootstrap_ci(mat, n_boot=500, rng=np.random.default_rng(3))
    assert res.n_tasks == 2
    assert res.excluded_tasks == 1
    assert res.mean == pytest.approx(0.75)


def test_paired_tests_tiers_icc_and_power() -> None:
    a = np.array([0.8, 0.9, 1.0, 0.7, 0.85, 0.95, 0.8, 0.9, 1.0, 0.8] * 3)
    b = np.array([0.4, 0.5, 0.4, 0.3, 0.5, 0.4, 0.4, 0.6, 0.5, 0.4] * 3)
    t_res = paired_signflip_test(a, b, n_perm=2000, n_boot=2000, rng=np.random.default_rng(9))
    assert t_res.p_value < 0.001
    assert t_res.ci_low > 0.25

    mc = mcnemar_test(
        np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0]), np.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 0])
    )
    assert mc.p_value < 0.05

    grp = tiers(
        {"A": 0.85, "B": 0.81, "C": 0.45},
        {("A", "B"): 0.32, ("A", "C"): 0.001, ("B", "C"): 0.002},
        alpha=0.05,
    )
    assert grp == [["A", "B"], ["C"]]

    # High-ICC matrix: half tasks always 1, half tasks always 0
    high_icc = np.vstack([np.ones((10, 5)), np.zeros((10, 5))])
    v_info = icc_oneway(high_icc)
    assert v_info["icc"] > 0.95

    n_req = classical_sample_size(delta=0.10, sigma_d=0.35)
    assert n_req > 50

    b_df = budget_curve(a, b, grid=[10, 20, 30], n_rep=80, n_perm=200, rng=np.random.default_rng(5))
    assert len(b_df) == 3
    assert b_df["sig_rate"].iloc[-1] >= b_df["sig_rate"].iloc[0]
