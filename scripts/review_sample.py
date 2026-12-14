"""Generate or summarize a stratified 10% human-review sheet for verifier audit.

Usage:
    python scripts/review_sample.py --results results/raw/exp_sim --out results/processed/exp_sim/audit_sheet.csv --sample 0.1
    python scripts/review_sample.py --summarize results/processed/exp_sim/audit_sheet.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from stateval.reports import compute_audit_summary, generate_review_sheet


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
