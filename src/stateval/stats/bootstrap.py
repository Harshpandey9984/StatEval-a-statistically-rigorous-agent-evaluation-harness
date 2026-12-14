"""Task-level cluster bootstrap and paired difference bootstrap CIs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stateval.stats.intervals import wilson_interval


@dataclass
class BootstrapResult:
    """Result of cluster bootstrap confidence interval estimation."""

    mean: float
    ci_low: float
    ci_high: float
    se: float
    n_tasks: int
    total_valid_runs: int
    excluded_tasks: int
    degenerate: bool = False
    note: str = ""


def _valid_task_rows(matrix: np.ndarray) -> tuple[np.ndarray, int]:
    mat = np.asarray(matrix, dtype=float)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D (tasks x runs) matrix, got shape {mat.shape}")
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError("Outcome matrix cannot be empty")
    valid_mask = ~np.all(np.isnan(mat), axis=1)
    excluded = int(np.sum(~valid_mask))
    valid_mat = mat[valid_mask]
    if valid_mat.shape[0] == 0:
        raise ValueError("All tasks have 0 valid (non-NaN) runs")
    return valid_mat, excluded


def cluster_bootstrap_ci(
    matrix: np.ndarray,
    n_boot: int = 10_000,
    confidence: float = 0.95,
    resample_runs: bool = False,
    rng: np.random.Generator | None = None,
) -> BootstrapResult:
    """Compute a task-level cluster bootstrap CI for mean per-task pass rate.

    Parameters
    ----------
    matrix:
        2D array of shape (n_tasks, n_runs) with entries in {0, 1} and NaN for missing runs.
    n_boot:
        Number of bootstrap replicates (default 10,000).
    confidence:
        Confidence level in (0, 1), default 0.95.
    resample_runs:
        If True, performs two-stage cluster bootstrap (resamples task IDs, then resamples valid
        runs within each sampled task). Default False resamples tasks and preserves observed
        per-task pass rates (exact when runs are balanced).
    rng:
        Explicit numpy Generator for reproducibility.
    """
    local_rng = rng or np.random.default_rng()
    valid_mat, excluded = _valid_task_rows(matrix)
    m, k = valid_mat.shape

    task_rates = np.nanmean(valid_mat, axis=1)
    obs_mean = float(np.mean(task_rates))
    valid_flat = valid_mat[~np.isnan(valid_mat)]
    total_valid = int(valid_flat.size)

    # Degenerate check: all 1s, all 0s, or zero variance across tasks & runs
    if np.all(valid_flat == 1.0) or np.all(valid_flat == 0.0):
        successes = int(np.sum(valid_flat))
        w_low, w_high = wilson_interval(successes, total_valid, confidence=confidence)
        return BootstrapResult(
            mean=obs_mean,
            ci_low=w_low,
            ci_high=w_high,
            se=0.0,
            n_tasks=m,
            total_valid_runs=total_valid,
            excluded_tasks=excluded,
            degenerate=True,
            note="Degenerate all-pass or all-fail outcome; fell back to pooled Wilson interval.",
        )

    alpha = 1.0 - confidence
    if not resample_runs:
        idx = local_rng.integers(0, m, size=(n_boot, m))
        boot_means = task_rates[idx].mean(axis=1)
    else:
        if not np.any(np.isnan(valid_mat)):
            task_idx = local_rng.integers(0, m, size=(n_boot, m))
            run_idx = local_rng.integers(0, k, size=(n_boot, m, k))
            sampled = valid_mat[task_idx[:, :, None], run_idx]
            boot_means = sampled.mean(axis=(1, 2))
        else:
            # Unbalanced two-stage resampling over each task's non-NaN entries
            valid_per_task = [row[~np.isnan(row)] for row in valid_mat]
            boot_means = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                t_ids = np.asarray(local_rng.integers(0, m, size=m), dtype=int).tolist()
                t_means = np.empty(m, dtype=float)
                for j, tid in enumerate(t_ids):
                    arr = valid_per_task[tid]
                    r_ids = local_rng.integers(0, arr.size, size=arr.size)
                    t_means[j] = float(arr[r_ids].mean())
                boot_means[b] = float(t_means.mean())

    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    se = float(np.std(boot_means, ddof=1))

    # If tasks all had identical empirical pass rates (e.g., every task 3/5) but runs vary,
    # task-only resampling gives zero width; warn or resample runs if needed.
    note = (
        "two-stage cluster bootstrap (tasks + runs)"
        if resample_runs
        else "task-level cluster bootstrap"
    )
    if not resample_runs and np.allclose(ci_low, ci_high):
        note += "; zero between-task variance observed (consider resample_runs=True)"

    return BootstrapResult(
        mean=obs_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        se=se,
        n_tasks=m,
        total_valid_runs=total_valid,
        excluded_tasks=excluded,
        degenerate=False,
        note=note,
    )


def naive_pooled_bootstrap_ci(
    matrix: np.ndarray,
    n_boot: int = 10_000,
    confidence: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Anti-pattern reference: pools all runs as independent (used in simulation comparisons)."""
    local_rng = rng or np.random.default_rng()
    flat = np.asarray(matrix, dtype=float)
    flat = flat[~np.isnan(flat)]
    n = flat.size
    if n == 0:
        raise ValueError("No valid runs in matrix")
    idx = local_rng.integers(0, n, size=(n_boot, n))
    boot_means = flat[idx].mean(axis=1)
    alpha = 1.0 - confidence
    return (
        float(flat.mean()),
        float(np.quantile(boot_means, alpha / 2.0)),
        float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
    )


def paired_bootstrap_diff_ci(
    rates_a: np.ndarray,
    rates_b: np.ndarray,
    n_boot: int = 10_000,
    confidence: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Compute a paired task-level bootstrap CI for mean(rates_a - rates_b)."""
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

    if np.all(d == d[0]):
        val = float(d[0])
        return (val, val)

    idx = local_rng.integers(0, m, size=(n_boot, m))
    boot_diffs = d[idx].mean(axis=1)
    alpha = 1.0 - confidence
    return (
        float(np.quantile(boot_diffs, alpha / 2.0)),
        float(np.quantile(boot_diffs, 1.0 - alpha / 2.0)),
    )
