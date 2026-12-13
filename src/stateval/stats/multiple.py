"""Multiple-comparison p-value adjustments (Holm-Bonferroni and Benjamini-Hochberg)."""

from __future__ import annotations

from collections.abc import Sequence


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values (FWER control).

    Matches `statsmodels.stats.multitest.multipletests(..., method='holm')`.
    """
    m = len(pvalues)
    if m == 0:
        return []
    for p in pvalues:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value must be in [0, 1], got {p}")

    indexed = sorted(enumerate(pvalues), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        factor = m - rank
        val = min(1.0, p * factor)
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def bh_adjust(pvalues: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg step-up adjusted p-values (FDR control)."""
    m = len(pvalues)
    if m == 0:
        return []
    for p in pvalues:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value must be in [0, 1], got {p}")

    indexed = sorted(enumerate(pvalues), key=lambda x: x[1], reverse=True)
    adjusted = [0.0] * m
    running_min = 1.0
    for rev_idx, (orig_idx, p) in enumerate(indexed):
        rank = m - rev_idx  # 1-based rank from smallest
        val = min(1.0, p * m / rank)
        running_min = min(running_min, val)
        adjusted[orig_idx] = running_min
    return adjusted
