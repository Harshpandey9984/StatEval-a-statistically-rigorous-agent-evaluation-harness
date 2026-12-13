"""Power analysis: task-budget subsampling curve and classical paired sample-size formula."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm


def classical_sample_size(
    delta: float,
    sigma_d: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Approximate number of paired tasks needed to detect difference delta with SD sigma_d."""
    if delta <= 0:
        raise ValueError(f"delta must be positive, got {delta}")
    if sigma_d < 0:
        raise ValueError(f"sigma_d must be non-negative, got {sigma_d}")
    if sigma_d == 0:
        return 1
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_power = float(norm.ppf(power))
    return math.ceil(((z_alpha + z_power) ** 2) * (sigma_d**2) / (delta**2))


def budget_curve(
    rates_a: np.ndarray,
    rates_b: np.ndarray,
    grid: Sequence[int],
    n_rep: int = 1000,
    alpha: float = 0.05,
    n_perm: int = 1000,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Estimate power & directional agreement vs. number of tasks m by subsampling without replacement.

    Note: Finite-population subsampling overstates stability as m approaches N.
    """
    local_rng = rng or np.random.default_rng()
    a = np.asarray(rates_a, dtype=float)
    b = np.asarray(rates_b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    d = a[mask] - b[mask]
    n_full = int(d.size)
    if n_full == 0:
        raise ValueError("No valid paired observations")

    full_mean = float(np.mean(d))
    full_sign = 1 if full_mean > 1e-12 else (-1 if full_mean < -1e-12 else 0)

    rows: list[dict[str, float | int]] = []
    for m_raw in grid:
        m = int(m_raw)
        if m <= 0 or m > n_full:
            continue
        sig_count = 0
        sign_match_count = 0

        # Vectorize across all n_rep subsamples + fast sign flips
        # Draw (n_rep, m) indices without replacement per replicate
        sub_d = np.empty((n_rep, m), dtype=float)
        for r in range(n_rep):
            idx = local_rng.choice(n_full, size=m, replace=False)
            sub_d[r] = d[idx]

        sub_means = sub_d.mean(axis=1)
        abs_sub_means = np.abs(sub_means)

        # Compute sign-flip p-values in memory-bounded batches across replicates
        batch_size = 200
        p_vals = np.empty(n_rep, dtype=float)
        for start in range(0, n_rep, batch_size):
            end = min(start + batch_size, n_rep)
            cur = end - start
            signs = local_rng.choice([-1.0, 1.0], size=(cur, n_perm, m))
            perm_means = np.abs((signs * sub_d[start:end, None, :]).mean(axis=2))
            exceed = np.sum(perm_means >= abs_sub_means[start:end, None] - 1e-12, axis=1)
            p_vals[start:end] = (exceed + 1.0) / (n_perm + 1.0)

        sig_count = int(np.sum(p_vals < alpha))
        if full_sign == 0:
            sign_match_count = int(np.sum(np.abs(sub_means) <= 1e-12))
        elif full_sign > 0:
            sign_match_count = int(np.sum(sub_means > 0.0))
        else:
            sign_match_count = int(np.sum(sub_means < 0.0))

        rows.append(
            {
                "m": m,
                "sig_rate": sig_count / n_rep,
                "sign_agreement": sign_match_count / n_rep,
                "n_rep": n_rep,
                "n_full": n_full,
            }
        )

    return pd.DataFrame(rows)
