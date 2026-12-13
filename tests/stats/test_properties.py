"""Property-based tests (Hypothesis) for statistical invariants."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from stateval.stats import (
    cluster_bootstrap_ci,
    holm_adjust,
    pass_at_k,
    pass_hat_k,
    wilson_interval,
)


@given(n=st.integers(min_value=1, max_value=30), c=st.integers(min_value=0, max_value=30))
def test_passk_invariants(n: int, c: int) -> None:
    c = min(c, n)
    p1_at = pass_at_k(n, c, 1)
    p1_hat = pass_hat_k(n, c, 1)
    assert abs(p1_at - c / n) < 1e-12
    assert abs(p1_hat - c / n) < 1e-12

    prev_at = 0.0
    prev_hat = 1.0
    for k in range(1, n + 1):
        at_k = pass_at_k(n, c, k)
        hat_k = pass_hat_k(n, c, k)
        assert 0.0 <= hat_k <= at_k + 1e-12
        assert at_k <= 1.0 + 1e-12
        assert at_k >= prev_at - 1e-12
        assert hat_k <= prev_hat + 1e-12
        prev_at = at_k
        prev_hat = hat_k


@given(n=st.integers(min_value=1, max_value=100), c=st.integers(min_value=0, max_value=100))
def test_wilson_bounds_contain_proportion(n: int, c: int) -> None:
    c = min(c, n)
    lo, hi = wilson_interval(c, n)
    p = c / n
    assert 0.0 <= lo <= p <= hi <= 1.0


@given(pvals=st.lists(st.floats(min_value=0.0, max_value=1.0), min_size=1, max_size=20))
def test_holm_monotonic_and_bounded(pvals: list[float]) -> None:
    adj = holm_adjust(pvals)
    assert len(adj) == len(pvals)
    for raw, a in zip(pvals, adj, strict=True):
        assert raw - 1e-12 <= a <= 1.0


@settings(max_examples=25, deadline=None)
@given(
    m=st.integers(min_value=5, max_value=20),
    k=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_cluster_bootstrap_bounds_contain_mean(m: int, k: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    mat = (rng.random((m, k)) < 0.6).astype(float)
    res = cluster_bootstrap_ci(mat, n_boot=400, rng=np.random.default_rng(seed + 1))
    assert 0.0 <= res.ci_low <= res.mean + 1e-12
    assert res.mean - 1e-12 <= res.ci_high <= 1.0
