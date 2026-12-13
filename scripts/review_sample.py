"""Generate or summarize a stratified 10% human-review sheet for verifier audit.

Usage:
    python scripts/review_sample.py --results results/raw/exp_sim --out results/processed/exp_sim/audit_sheet.csv --sample 0.1
    python scripts/review_sample.py --summarize results/processed/exp_sim/audit_sheet.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stateval.reports.analyzer import compute_audit_summary
from stateval.store import load_run_records, records_to_dataframe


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

    # Proportional stratified sample by agent_id + passed outcome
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate or summarize a verifier human-audit sheet."
    )
    parser.add_argument("--results", type=Path, default=Path("results/raw/exp_sim"))
    parser.add_argument(
        "--out", type=Path, default=Path("results/processed/exp_sim/audit_sheet.csv")
    )
    parser.add_argument("--sample", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument("--summarize", type=Path, default=None)
    args = parser.parse_args()

    if args.summarize is not None:
        print(compute_audit_summary(args.summarize))
    else:
        path = generate_review_sheet(
            args.results, args.out, sample_frac=args.sample, seed=args.seed
        )
        print(f"Wrote audit review sheet to {path}")


if __name__ == "__main__":
    main()
