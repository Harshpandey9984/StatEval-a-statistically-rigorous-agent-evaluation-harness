"""Publication-grade matplotlib figures (PNG + SVG, colorblind-safe Okabe-Ito palette)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Colorblind-safe Okabe-Ito palette
OKABE_ITO = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#D55E00",  # vermillion
    "#56B4E9",  # sky blue
]


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.color": "#EEEEEE",
            "grid.linestyle": "-",
            "grid.linewidth": 0.8,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    svg = out_dir / f"{stem}.svg"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return [png.as_posix(), svg.as_posix()]


def plot_tier_dot_whisker(
    summary_df: pd.DataFrame, out_dir: Path, meta: dict[str, Any]
) -> list[str]:
    """Horizontal dot-and-whisker plot ordered by score and colored by statistical tier."""
    _setup_style()
    df = summary_df.sort_values("mean_pass_rate", ascending=True).reset_index(drop=True)
    n_tasks = int(meta["n_tasks"])
    k_runs = int(meta["runs_per_task"])

    fig, ax = plt.subplots(figsize=(8.5, max(3.6, 0.9 * len(df) + 1.4)))
    y_pos = np.arange(len(df))

    for idx, row in df.iterrows():
        tier = int(row.get("tier", 1))
        color = OKABE_ITO[(tier - 1) % len(OKABE_ITO)]
        mean_pct = float(row["mean_pass_rate"]) * 100.0
        low_err = (float(row["mean_pass_rate"]) - float(row["ci_low"])) * 100.0
        high_err = (float(row["ci_high"]) - float(row["mean_pass_rate"])) * 100.0
        ax.errorbar(
            mean_pct,
            idx,
            xerr=[[max(0.0, low_err)], [max(0.0, high_err)]],
            fmt="o",
            markersize=8,
            capsize=5,
            elinewidth=2.0,
            color=color,
            label=f"Tier {tier}",
        )
        ax.text(
            min(99.0, float(row["ci_high"]) * 100.0 + 1.5),
            idx,
            f"{mean_pct:.1f}% [{float(row['ci_low']) * 100:.1f}, {float(row['ci_high']) * 100:.1f}]",
            va="center",
            fontsize=9,
        )

    # Deduplicate tier legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles, strict=True))
    ax.legend(by_label.values(), by_label.keys(), loc="lower right", frameon=True)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["agent_id"].tolist())
    ax.set_xlim(0, 108)
    ax.set_xlabel("Mean Per-Task Pass Rate (%) with 95% Cluster Bootstrap CI")
    ax.set_title(f"Agent Performance & Statistical Tiers (n = {n_tasks} tasks x {k_runs} runs)")
    return _save_both(fig, out_dir, "tier_dot_whisker")


def plot_passk_curves(passk_df: pd.DataFrame, out_dir: Path, meta: dict[str, Any]) -> list[str]:
    """Plot pass@k (capability) and pass^k (reliability) across k = 1..k_max."""
    _setup_style()
    n_tasks = int(meta["n_tasks"])
    k_runs = int(meta["runs_per_task"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)

    agents = sorted(passk_df["agent_id"].unique().tolist())
    for i, aid in enumerate(agents):
        sub = passk_df[passk_df["agent_id"] == aid].sort_values("k")
        color = OKABE_ITO[i % len(OKABE_ITO)]
        axes[0].plot(
            sub["k"], sub["pass_at_k"] * 100.0, marker="o", linewidth=2, color=color, label=aid
        )
        axes[1].plot(
            sub["k"], sub["pass_hat_k"] * 100.0, marker="s", linewidth=2, color=color, label=aid
        )

    axes[0].set_title(f"Capability: pass@k (n = {n_tasks} tasks)")
    axes[1].set_title(f"Reliability: pass^k (n = {n_tasks} tasks, k <= {k_runs})")
    for ax in axes:
        ax.set_xlabel("Attempts k")
        ax.set_xticks(sorted(passk_df["k"].unique().tolist()))
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("Success Probability (%)")
    axes[1].legend(loc="best", frameon=True, fontsize=8.5)
    fig.suptitle("Capability vs. Reliability Gap Across Attempts", fontweight="bold", y=1.02)
    return _save_both(fig, out_dir, "passk_curves")


def plot_budget_curve(budget_df: pd.DataFrame, out_dir: Path, meta: dict[str, Any]) -> list[str]:
    """Plot detection power and directional agreement vs. task count m."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    if budget_df.empty:
        ax.text(0.5, 0.5, "Not enough tasks or agents for budget curve", ha="center", va="center")
        return _save_both(fig, out_dir, "budget_curve")

    a_name = str(budget_df["agent_a"].iloc[0])
    b_name = str(budget_df["agent_b"].iloc[0])
    n_full = int(budget_df["n_full"].iloc[0])

    ax.plot(
        budget_df["m"],
        budget_df["sig_rate"] * 100.0,
        marker="o",
        linewidth=2.2,
        color=OKABE_ITO[0],
        label="Significant difference rate (p < 0.05)",
    )
    ax.plot(
        budget_df["m"],
        budget_df["sign_agreement"] * 100.0,
        marker="^",
        linewidth=2.2,
        linestyle="--",
        color=OKABE_ITO[2],
        label="Directional agreement with full set",
    )
    ax.axhline(80.0, color="#666666", linestyle=":", linewidth=1.2, label="80% target threshold")
    ax.set_ylim(0, 105)
    ax.set_xlabel("Subsampled Task Count (m)")
    ax.set_ylabel("Agreement / Detection Rate (%)")
    ax.set_title(f"Task-Budget Curve: {a_name} vs. {b_name} (N = {n_full} tasks)")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    return _save_both(fig, out_dir, "budget_curve")


def plot_cost_vs_accuracy(
    summary_df: pd.DataFrame, out_dir: Path, meta: dict[str, Any]
) -> list[str]:
    """Scatter plot of mean cost per run (USD) vs. mean pass rate (%) with Pareto frontier."""
    _setup_style()
    n_tasks = int(meta["n_tasks"])
    k_runs = int(meta["runs_per_task"])
    fig, ax = plt.subplots(figsize=(8.0, 4.8))

    for i, row in summary_df.iterrows():
        color = OKABE_ITO[i % len(OKABE_ITO)]
        cost = float(row["mean_cost_usd"])
        score = float(row["mean_pass_rate"]) * 100.0
        low_e = (float(row["mean_pass_rate"]) - float(row["ci_low"])) * 100.0
        high_e = (float(row["ci_high"]) - float(row["mean_pass_rate"])) * 100.0
        marker = "*" if bool(row.get("is_pareto_optimal", False)) else "o"
        ms = 12 if marker == "*" else 8
        ax.errorbar(
            cost,
            score,
            yerr=[[max(0.0, low_e)], [max(0.0, high_e)]],
            fmt=marker,
            markersize=ms,
            capsize=4,
            color=color,
            label=f"{row['agent_id']} ({'Pareto' if marker == '*' else 'dominated'})",
        )

    pareto_pts = summary_df[summary_df["is_pareto_optimal"]].sort_values("mean_cost_usd")
    if len(pareto_pts) >= 2:
        ax.plot(
            pareto_pts["mean_cost_usd"],
            pareto_pts["mean_pass_rate"] * 100.0,
            linestyle="--",
            color="#333333",
            linewidth=1.5,
            label="Pareto frontier",
        )

    ax.set_ylim(0, 105)
    ax.set_xlim(left=0)
    ax.set_xlabel("Mean Cost per Run (USD)")
    ax.set_ylabel("Mean Pass Rate (%)")
    ax.set_title(f"Cost vs. Accuracy Pareto Frontier (n = {n_tasks} tasks x {k_runs} runs)")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    return _save_both(fig, out_dir, "cost_vs_accuracy")


def plot_variance_decomposition(
    variance_df: pd.DataFrame, out_dir: Path, meta: dict[str, Any]
) -> list[str]:
    """Stacked horizontal bar chart splitting variance into task identity (ICC) vs. run noise."""
    _setup_style()
    n_tasks = int(meta["n_tasks"])
    k_runs = int(meta["runs_per_task"])
    fig, ax = plt.subplots(figsize=(8.2, max(3.2, 0.75 * len(variance_df) + 1.3)))

    df = variance_df.sort_values("task_share", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))
    task_pct = df["task_share"].to_numpy(dtype=float) * 100.0
    run_pct = df["run_share"].to_numpy(dtype=float) * 100.0

    ax.barh(y, task_pct, color=OKABE_ITO[0], label="Between-Task Variance (ICC)")
    ax.barh(y, run_pct, left=task_pct, color=OKABE_ITO[1], label="Within-Task Run Noise (1 - ICC)")

    for i, (tp, rp) in enumerate(zip(task_pct, run_pct, strict=True)):
        if tp >= 10:
            ax.text(
                tp / 2.0,
                i,
                f"{tp:.0f}%",
                va="center",
                ha="center",
                color="white",
                fontweight="bold",
            )
        if rp >= 10:
            ax.text(
                tp + rp / 2.0,
                i,
                f"{rp:.0f}%",
                va="center",
                ha="center",
                color="black",
                fontweight="bold",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(df["agent_id"].tolist())
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Outcome Variance (%)")
    ax.set_title(
        f"Variance Decomposition: Task Difficulty vs. Run Noise (n = {n_tasks} x {k_runs})"
    )
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    return _save_both(fig, out_dir, "variance_decomposition")


def plot_category_breakdown(cat_df: pd.DataFrame, out_dir: Path, meta: dict[str, Any]) -> list[str]:
    """Heatmap of exploratory per-category pass rates across agents."""
    _setup_style()
    if cat_df.empty:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No category breakdown available", ha="center", va="center")
        return _save_both(fig, out_dir, "category_heatmap")

    piv = cat_df.pivot(index="category", columns="agent_id", values="mean_pass_rate") * 100.0
    fig, ax = plt.subplots(
        figsize=(max(6.5, 1.5 * len(piv.columns) + 2.0), max(4.0, 0.55 * len(piv.index) + 1.5))
    )
    im = ax.imshow(piv.to_numpy(dtype=float), cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")

    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels(piv.columns.tolist(), rotation=20, ha="right")
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels(piv.index.tolist())

    vals = piv.to_numpy(dtype=float)
    for r in range(vals.shape[0]):
        for c in range(vals.shape[1]):
            v = vals[r, c]
            txt = f"{v:.0f}%" if np.isfinite(v) else "N/A"
            color = "white" if np.isfinite(v) and v > 55.0 else "black"
            ax.text(c, r, txt, ha="center", va="center", color=color, fontsize=9)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean Pass Rate (%)")
    ax.set_title(f"Exploratory Per-Category Pass Rate (%) (n = {int(meta['n_tasks'])} tasks)")
    return _save_both(fig, out_dir, "category_heatmap")


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def generate_all_plots(
    processed_dir: Path, figures_dir: Path, meta: dict[str, Any]
) -> dict[str, list[str]]:
    """Generate all standard report figures and return paths keyed by chart name."""
    summary_df = _safe_read_csv(processed_dir / "summary.csv")
    passk_df = _safe_read_csv(processed_dir / "passk.csv")
    budget_df = _safe_read_csv(processed_dir / "budget_curve.csv")
    variance_df = _safe_read_csv(processed_dir / "variance.csv")
    cat_df = _safe_read_csv(processed_dir / "category_breakdown.csv")

    return {
        "tier_dot_whisker": plot_tier_dot_whisker(summary_df, figures_dir, meta),
        "passk_curves": plot_passk_curves(passk_df, figures_dir, meta),
        "budget_curve": plot_budget_curve(budget_df, figures_dir, meta),
        "cost_vs_accuracy": plot_cost_vs_accuracy(summary_df, figures_dir, meta),
        "variance_decomposition": plot_variance_decomposition(variance_df, figures_dir, meta),
        "category_heatmap": plot_category_breakdown(cat_df, figures_dir, meta),
    }
