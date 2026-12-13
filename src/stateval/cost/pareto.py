"""Cost vs. accuracy Pareto frontier computation."""

from __future__ import annotations

import pandas as pd


def pareto_frontier(
    df: pd.DataFrame,
    cost_col: str = "mean_cost_usd",
    score_col: str = "mean_pass_rate",
) -> pd.DataFrame:
    """Add `is_pareto_optimal` column (minimizing cost, maximizing score)."""
    out = df.copy()
    if out.empty:
        out["is_pareto_optimal"] = pd.Series(dtype=bool)
        return out

    costs = out[cost_col].to_numpy(dtype=float)
    scores = out[score_col].to_numpy(dtype=float)
    n = len(out)
    pareto = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if (costs[j] <= costs[i] and scores[j] >= scores[i]) and (
                costs[j] < costs[i] or scores[j] > scores[i]
            ):
                dominated = True
                break
        pareto.append(not dominated)

    out["is_pareto_optimal"] = pareto
    return out
