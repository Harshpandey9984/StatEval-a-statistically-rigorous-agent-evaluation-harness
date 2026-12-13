"""One-way random-effects variance decomposition (ICC) for task vs. run noise."""

from __future__ import annotations

import numpy as np


def icc_oneway(matrix: np.ndarray) -> dict[str, float]:
    """Estimate Intraclass Correlation Coefficient ICC(1) on a tasks x runs binary matrix.

    Decomposes total outcome variance into:
      - task_share: fraction attributable to task identity (between-task variance)
      - run_share:  fraction attributable to stochastic run-to-run noise (within-task variance)
    """
    mat = np.asarray(matrix, dtype=float)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {mat.shape}")

    valid_rows = [row[~np.isnan(row)] for row in mat]
    valid_rows = [r for r in valid_rows if r.size > 0]
    m = len(valid_rows)
    if m < 2:
        raise ValueError("Need at least 2 tasks with valid runs to estimate ICC")

    n_i = np.array([r.size for r in valid_rows], dtype=float)
    total_n = float(np.sum(n_i))
    if total_n <= m:
        return {
            "icc": 0.0,
            "task_share": 0.0,
            "run_share": 1.0,
            "ms_between": 0.0,
            "ms_within": 0.0,
            "k_effective": 1.0,
        }

    all_vals = np.concatenate(valid_rows)
    grand_mean = float(np.mean(all_vals))

    row_means = np.array([float(np.mean(r)) for r in valid_rows])
    ss_between = float(np.sum(n_i * (row_means - grand_mean) ** 2))
    ss_within = float(
        sum(np.sum((r - rm) ** 2) for r, rm in zip(valid_rows, row_means, strict=True))
    )

    ms_between = ss_between / (m - 1)
    ms_within = ss_within / (total_n - m)

    # Effective cluster size for potentially unbalanced replicates
    k0 = (total_n - float(np.sum(n_i**2)) / total_n) / (m - 1)
    var_task = max(0.0, (ms_between - ms_within) / k0) if k0 > 0 else 0.0
    var_run = max(0.0, ms_within)
    denom = var_task + var_run

    icc = 0.0 if denom <= 1e-12 else var_task / denom

    return {
        "icc": float(icc),
        "task_share": float(icc),
        "run_share": float(1.0 - icc),
        "ms_between": float(ms_between),
        "ms_within": float(ms_within),
        "k_effective": float(k0),
    }
