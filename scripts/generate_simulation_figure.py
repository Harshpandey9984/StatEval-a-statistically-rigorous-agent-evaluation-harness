"""Generate Monte Carlo simulation verification figure: Naive Pooled vs. Cluster Bootstrap Coverage.

Run:
    python scripts/generate_simulation_figure.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stateval.stats import cluster_bootstrap_ci, naive_pooled_bootstrap_ci

OUT_DIR = Path("docs/figures")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260404)

    # Vary between-task heterogeneity (higher Beta concentration -> lower ICC; lower -> higher ICC)
    configs = [
        ("Low ICC\n(Beta(20, 13.3))", 20.0, 13.3),
        ("Moderate ICC\n(Beta(3.0, 2.0))", 3.0, 2.0),
        ("High ICC\n(Beta(0.9, 0.6))", 0.9, 0.6),
    ]
    reps = 400
    n_tasks = 45
    k_runs = 5
    n_boot = 600

    labels = []
    cluster_covs = []
    naive_covs = []

    for label, a_b, b_b in configs:
        true_mean = a_b / (a_b + b_b)
        c_hit = 0
        n_hit = 0
        for _ in range(reps):
            p_t = rng.beta(a_b, b_b, size=n_tasks)
            mat = (rng.random((n_tasks, k_runs)) < p_t[:, None]).astype(float)
            c_res = cluster_bootstrap_ci(mat, n_boot=n_boot, rng=rng)
            if c_res.ci_low <= true_mean <= c_res.ci_high:
                c_hit += 1
            _, n_lo, n_hi = naive_pooled_bootstrap_ci(mat, n_boot=n_boot, rng=rng)
            if n_lo <= true_mean <= n_hi:
                n_hit += 1
        labels.append(label)
        cluster_covs.append(100.0 * c_hit / reps)
        naive_covs.append(100.0 * n_hit / reps)
        print(
            f"{label.replace(chr(10), ' ')}: cluster={cluster_covs[-1]:.1f}%, naive={naive_covs[-1]:.1f}%"
        )

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.bar(
        x - width / 2, cluster_covs, width, color="#0072B2", label="Task-Level Cluster Bootstrap"
    )
    ax.bar(
        x + width / 2,
        naive_covs,
        width,
        color="#D55E00",
        label="Naive Pooled Bootstrap (Anti-Pattern)",
    )
    ax.axhline(95.0, color="#111111", linestyle="--", linewidth=1.3, label="Nominal 95% Target")

    for xi, cc, nc in zip(x, cluster_covs, naive_covs, strict=True):
        ax.text(
            xi - width / 2,
            cc + 1.2,
            f"{cc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
        ax.text(
            xi + width / 2,
            nc + 1.2,
            f"{nc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Empirical 95% CI Coverage (%)")
    ax.set_title(
        f"Monte Carlo CI Coverage: Cluster vs. Naive Pooled ({reps} reps, n = {n_tasks} tasks x {k_runs} runs)"
    )
    ax.legend(loc="lower left", frameon=True)
    ax.grid(axis="y", color="#EEEEEE")

    fig.savefig(OUT_DIR / "naive_vs_cluster.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT_DIR / "naive_vs_cluster.svg", bbox_inches="tight")
    plt.close(fig)
    print("Saved docs/figures/naive_vs_cluster.{png,svg}")


if __name__ == "__main__":
    main()
