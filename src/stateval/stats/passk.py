"""Unbiased pass@k (capability) and pass^k (reliability) estimators."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of Pr(at least 1 of k tries succeeds) given c successes in n runs."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if c < 0 or c > n:
        raise ValueError(f"c must be in [0, {n}], got {c}")
    if k <= 0 or k > n:
        raise ValueError(f"k must be in [1, {n}], got {k}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of Pr(all k tries succeed) given c successes in n runs (pass^k)."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if c < 0 or c > n:
        raise ValueError(f"c must be in [0, {n}], got {c}")
    if k <= 0 or k > n:
        raise ValueError(f"k must be in [1, {n}], got {k}")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def suite_pass_metrics(
    matrix: np.ndarray,
    ks: Sequence[int] = (1, 2, 3, 4, 5),
) -> pd.DataFrame:
    """Compute mean pass@k and pass^k across tasks in an outcome matrix (tasks x runs)."""
    mat = np.asarray(matrix, dtype=float)
    rows: list[dict[str, float | int]] = []
    for k in ks:
        at_vals: list[float] = []
        hat_vals: list[float] = []
        for task_row in mat:
            valid = task_row[~np.isnan(task_row)]
            n_i = int(valid.size)
            if n_i < k:
                continue
            c_i = int(np.sum(valid > 0.5))
            at_vals.append(pass_at_k(n_i, c_i, k))
            hat_vals.append(pass_hat_k(n_i, c_i, k))
        rows.append(
            {
                "k": int(k),
                "pass_at_k": float(np.mean(at_vals)) if at_vals else float("nan"),
                "pass_hat_k": float(np.mean(hat_vals)) if hat_vals else float("nan"),
                "n_tasks_eligible": len(at_vals),
            }
        )
    return pd.DataFrame(rows)
