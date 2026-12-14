"""Deterministic statistical analysis pipeline from raw JSONL RunRecords."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stateval.cost import pareto_frontier
from stateval.stats import (
    bh_adjust,
    budget_curve,
    classical_sample_size,
    cluster_bootstrap_ci,
    holm_adjust,
    icc_oneway,
    mcnemar_test,
    paired_signflip_test,
    suite_pass_metrics,
    tiers,
    wilson_interval,
)
from stateval.store import build_outcome_matrix, load_run_records, records_to_dataframe


def compute_audit_summary(audit_csv: Path) -> dict[str, Any]:
    """Compute estimated verifier error rate and Wilson 95% CI from a completed human review CSV."""
    adf = pd.read_csv(audit_csv)
    if "human_agrees" not in adf.columns:
        raise ValueError(f"Audit CSV {audit_csv} must contain column 'human_agrees' (true/false)")

    reviewed = adf[adf["human_agrees"].notna()].copy()
    n = len(reviewed)
    if n == 0:
        return {
            "reviewed_count": 0,
            "errors": 0,
            "error_rate": None,
            "ci_low": None,
            "ci_high": None,
        }

    agrees = (
        reviewed["human_agrees"].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])
    )
    errors = int((~agrees).sum())
    false_passes = 0
    false_fails = 0
    if "passed" in reviewed.columns:
        passed_col = (
            reviewed["passed"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
        )
        false_passes = int((~agrees & passed_col).sum())
        false_fails = int((~agrees & ~passed_col).sum())

    ci_low, ci_high = wilson_interval(errors, n, confidence=0.95)
    return {
        "reviewed_count": n,
        "errors": errors,
        "false_passes": false_passes,
        "false_fails": false_fails,
        "error_rate": errors / n,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def generate_review_sheet(
    results_path: str | Path,
    out_csv: str | Path,
    *,
    sample_frac: float = 0.10,
    seed: int = 20260101,
) -> Path:
    """Sample a stratified fraction of non-infra-error verdicts for manual inspection."""
    records = load_run_records(results_path)
    df = records_to_dataframe(records)
    valid = df[~df["infra_error"]].copy()
    if valid.empty:
        raise ValueError("No valid non-infra-error records to sample")

    rng = np.random.default_rng(seed)
    n_total = len(valid)
    n_sample = max(1, round(n_total * sample_frac))

    sampled_parts: list[pd.DataFrame] = []
    for _, grp in valid.groupby(["agent_id", "passed"], sort=True):
        k = max(1, round(len(grp) * sample_frac))
        k = min(k, len(grp))
        idx = rng.choice(len(grp), size=k, replace=False)
        sampled_parts.append(grp.iloc[idx])

    sampled = pd.concat(sampled_parts, ignore_index=True)
    if len(sampled) > n_sample:
        keep_idx = rng.choice(len(sampled), size=n_sample, replace=False)
        sampled = sampled.iloc[keep_idx].reset_index(drop=True)

    sampled = sampled.sort_values(["agent_id", "task_id", "attempt"]).reset_index(drop=True)
    sheet = pd.DataFrame(
        {
            "run_id": sampled["run_id"],
            "experiment_id": sampled["experiment_id"],
            "agent_id": sampled["agent_id"],
            "task_id": sampled["task_id"],
            "category": sampled["category"],
            "attempt": sampled["attempt"],
            "passed": sampled["passed"],
            "verdict_reason": sampled["verdict_reason"],
            "final_answer": sampled["final_answer"],
            "human_agrees": "",
            "error_type": "",
            "reviewer_notes": "",
        }
    )

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out_path, index=False)
    return out_path


def analyze_experiment(
    results_path: str | Path,
    out_dir: str | Path,
    *,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    seed: int = 20260101,
    alpha: float = 0.05,
    resample_runs: bool = False,
    audit_csv: str | Path | None = None,
    budget_reps: int = 400,
) -> dict[str, Any]:
    """Run full statistical analysis on raw RunRecords and persist processed artifacts."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    records = load_run_records(results_path)
    df = records_to_dataframe(records)
    if df.empty:
        raise ValueError(f"No run records found at {results_path}")

    rng = np.random.default_rng(seed)
    agent_ids = sorted(df["agent_id"].unique().tolist())
    all_tasks = sorted(df["task_id"].unique().tolist())
    max_k = min(5, int(df["attempt"].nunique()))
    ks = list(range(1, max(1, max_k) + 1))

    summary_rows: list[dict[str, Any]] = []
    passk_rows: list[pd.DataFrame] = []
    variance_rows: list[dict[str, Any]] = []
    agent_matrices: dict[str, np.ndarray] = {}
    agent_task_rates: dict[str, pd.Series] = {}

    for aid in agent_ids:
        sub = df[df["agent_id"] == aid]
        valid_sub = sub[~sub["infra_error"]]
        infra_err_count = int(sub["infra_error"].sum())

        mat, kept_tasks, excluded = build_outcome_matrix(df, aid, task_order=all_tasks)
        agent_matrices[aid] = mat
        task_rates = pd.Series(np.nanmean(mat, axis=1), index=kept_tasks)
        agent_task_rates[aid] = task_rates

        boot = cluster_bootstrap_ci(
            mat,
            n_boot=n_boot,
            confidence=1.0 - alpha,
            resample_runs=resample_runs,
            rng=np.random.default_rng(rng.integers(0, 2**32 - 1)),
        )

        pk_df = suite_pass_metrics(mat, ks=ks)
        pk_df["agent_id"] = aid
        passk_rows.append(pk_df)

        pass_at_max = float(pk_df.loc[pk_df["k"] == max_k, "pass_at_k"].iloc[0])
        pass_hat_max = float(pk_df.loc[pk_df["k"] == max_k, "pass_hat_k"].iloc[0])

        mean_cost = float(valid_sub["cost_usd"].mean()) if not valid_sub.empty else 0.0
        total_cost = float(valid_sub["cost_usd"].sum()) if not valid_sub.empty else 0.0
        n_successes = int((valid_sub["passed"] == True).sum())  # noqa: E712
        cost_per_success = (total_cost / n_successes) if n_successes > 0 else float("inf")

        mean_steps = float(valid_sub["steps"].mean()) if not valid_sub.empty else 0.0
        mean_latency = float(valid_sub["latency_s"].mean()) if not valid_sub.empty else 0.0
        model_name = str(sub["model"].iloc[0])

        icc_info = icc_oneway(mat)
        variance_rows.append({"agent_id": aid, **icc_info})

        summary_rows.append(
            {
                "agent_id": aid,
                "model": model_name,
                "mean_pass_rate": boot.mean,
                "ci_low": boot.ci_low,
                "ci_high": boot.ci_high,
                "se": boot.se,
                "n_tasks": boot.n_tasks,
                "total_valid_runs": boot.total_valid_runs,
                "excluded_tasks": excluded,
                "infra_errors": infra_err_count,
                f"pass_at_{max_k}": pass_at_max,
                f"pass_hat_{max_k}": pass_hat_max,
                "mean_cost_usd": mean_cost,
                "total_cost_usd": total_cost,
                "cost_per_success_usd": cost_per_success,
                "mean_steps": mean_steps,
                "mean_latency_s": mean_latency,
                "degenerate_ci": boot.degenerate,
                "ci_note": boot.note,
            }
        )

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values("mean_pass_rate", ascending=False)
        .reset_index(drop=True)
    )
    summary_df = pareto_frontier(summary_df, cost_col="mean_cost_usd", score_col="mean_pass_rate")
    passk_df = pd.concat(passk_rows, ignore_index=True) if passk_rows else pd.DataFrame()
    variance_df = pd.DataFrame(variance_rows)

    # Pairwise comparisons across all agent pairs
    pair_rows: list[dict[str, Any]] = []
    raw_pvals: list[float] = []
    ordered_agents = summary_df["agent_id"].tolist()

    for a, b in itertools.combinations(ordered_agents, 2):
        common_tasks = agent_task_rates[a].index.intersection(agent_task_rates[b].index)
        if len(common_tasks) == 0:
            continue
        ra = agent_task_rates[a].loc[common_tasks].to_numpy(dtype=float)
        rb = agent_task_rates[b].loc[common_tasks].to_numpy(dtype=float)

        res = paired_signflip_test(
            ra,
            rb,
            n_perm=n_perm,
            n_boot=n_boot,
            rng=np.random.default_rng(rng.integers(0, 2**32 - 1)),
        )
        # Single-run binary cross-check: pick first attempt with overlapping valid outcomes
        mcn_p = float("nan")
        for att_val in sorted(df["attempt"].unique().tolist()):
            att_a = (
                df[(df["agent_id"] == a) & (df["attempt"] == att_val)]
                .set_index("task_id")["passed_num"]
                .reindex(common_tasks)
            )
            att_b = (
                df[(df["agent_id"] == b) & (df["attempt"] == att_val)]
                .set_index("task_id")["passed_num"]
                .reindex(common_tasks)
            )
            if int((att_a.notna() & att_b.notna()).sum()) > 0:
                mcn = mcnemar_test(att_a.to_numpy(dtype=float), att_b.to_numpy(dtype=float))
                mcn_p = mcn.p_value
                break

        raw_pvals.append(res.p_value)
        pair_rows.append(
            {
                "agent_a": a,
                "agent_b": b,
                "mean_diff": res.mean_diff,
                "diff_pct_pts": res.mean_diff * 100.0,
                "ci_low": res.ci_low,
                "ci_high": res.ci_high,
                "standardized_effect": res.standardized_effect,
                "n_pairs": res.n_pairs,
                "raw_p": res.p_value,
                "mcnemar_att1_p": mcn_p,
            }
        )

    pairwise_df = pd.DataFrame(pair_rows)
    adjusted_p_map: dict[tuple[str, str], float] = {}
    if not pairwise_df.empty:
        pairwise_df["holm_p"] = holm_adjust(raw_pvals)
        pairwise_df["bh_p"] = bh_adjust(raw_pvals)
        pairwise_df["significant_holm"] = pairwise_df["holm_p"] < alpha
        for _, row in pairwise_df.iterrows():
            adjusted_p_map[(str(row["agent_a"]), str(row["agent_b"]))] = float(row["holm_p"])

    scores_map = {str(r["agent_id"]): float(r["mean_pass_rate"]) for _, r in summary_df.iterrows()}
    tier_groups = (
        tiers(scores_map, adjusted_p_map, alpha=alpha)
        if len(ordered_agents) > 1
        else [[ordered_agents[0]]]
    )
    tier_lookup = {aid: idx + 1 for idx, grp in enumerate(tier_groups) for aid in grp}
    summary_df["tier"] = summary_df["agent_id"].map(tier_lookup)

    # Task-budget curve between top-ranked agent and lowest-ranked (or baseline) agent
    budget_df = pd.DataFrame()
    sample_size_est: dict[str, Any] = {}
    if len(ordered_agents) >= 2:
        top_a = ordered_agents[0]
        comp_b = (
            "baseline"
            if "baseline" in ordered_agents and ordered_agents[0] != "baseline"
            else ordered_agents[-1]
        )
        common = agent_task_rates[top_a].index.intersection(agent_task_rates[comp_b].index)
        ra = agent_task_rates[top_a].loc[common].to_numpy(dtype=float)
        rb = agent_task_rates[comp_b].loc[common].to_numpy(dtype=float)
        n_common = len(common)
        grid = [m for m in range(5, n_common + 1, 5)]
        if n_common not in grid and n_common >= 5:
            grid.append(n_common)
        if grid and n_common >= 5:
            budget_df = budget_curve(
                ra,
                rb,
                grid=grid,
                n_rep=budget_reps,
                alpha=alpha,
                n_perm=min(1000, n_perm),
                rng=np.random.default_rng(rng.integers(0, 2**32 - 1)),
            )
            budget_df["agent_a"] = top_a
            budget_df["agent_b"] = comp_b

        diff_vec = ra - rb
        sigma_d = float(np.std(diff_vec, ddof=1)) if len(diff_vec) > 1 else 0.0
        obs_delta = abs(float(np.mean(diff_vec))) if len(diff_vec) > 0 else 0.0
        sample_size_est = {
            "agent_a": top_a,
            "agent_b": comp_b,
            "observed_delta": obs_delta,
            "sigma_d": sigma_d,
            "n_for_10pt_80power": classical_sample_size(0.10, sigma_d, alpha=alpha, power=0.80),
            "n_for_15pt_80power": classical_sample_size(0.15, sigma_d, alpha=alpha, power=0.80),
        }

    # Exploratory category breakdown
    cat_rows: list[dict[str, Any]] = []
    for (aid, cat), grp in df[~df["infra_error"]].groupby(["agent_id", "category"], sort=True):
        task_means = grp.groupby("task_id")["passed_num"].mean()
        n_cat_tasks = len(task_means)
        cat_rows.append(
            {
                "agent_id": aid,
                "category": cat,
                "mean_pass_rate": float(task_means.mean()),
                "n_tasks": n_cat_tasks,
                "n_runs": len(grp),
            }
        )
    category_df = pd.DataFrame(cat_rows)

    audit_info = compute_audit_summary(Path(audit_csv)) if audit_csv else None

    # Save processed tables
    summary_df.to_csv(out / "summary.csv", index=False)
    pairwise_df.to_csv(out / "pairwise.csv", index=False)
    passk_df.to_csv(out / "passk.csv", index=False)
    budget_df.to_csv(out / "budget_curve.csv", index=False)
    category_df.to_csv(out / "category_breakdown.csv", index=False)
    variance_df.to_csv(out / "variance.csv", index=False)

    analysis_payload: dict[str, Any] = {
        "experiment_id": str(df["experiment_id"].iloc[0]),
        "n_tasks": len(all_tasks),
        "runs_per_task": int(df["attempt"].nunique()),
        "max_k": max_k,
        "alpha": alpha,
        "n_boot": n_boot,
        "n_perm": n_perm,
        "resample_runs": resample_runs,
        "total_records": len(df),
        "total_infra_errors": int(df["infra_error"].sum()),
        "models": sorted(df["model"].unique().tolist()),
        "tiers": tier_groups,
        "sample_size_estimate": sample_size_est,
        "audit": audit_info,
        "summary": summary_df.to_dict(orient="records"),
        "pairwise": pairwise_df.to_dict(orient="records"),
        "variance": variance_df.to_dict(orient="records"),
    }
    (out / "analysis.json").write_text(json.dumps(analysis_payload, indent=2), encoding="utf-8")
    return analysis_payload
