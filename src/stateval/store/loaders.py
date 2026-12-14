"""Load raw JSONL RunRecords into typed objects, pandas DataFrames, and task-by-run matrices."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from stateval.schemas import RunRecord


def resolve_records_path(path: str | Path) -> Path:
    """Resolve either an experiment directory (containing records.jsonl) or a .jsonl file."""
    p = Path(path)
    if p.is_dir():
        candidate = p / "records.jsonl"
        if candidate.exists():
            return candidate
        jsonl_files = sorted(p.glob("*.jsonl"))
        if jsonl_files:
            return jsonl_files[0]
        raise FileNotFoundError(f"No records.jsonl found inside {p}")
    if not p.exists():
        raise FileNotFoundError(f"Records file not found: {p}")
    return p


def load_run_records(path: str | Path) -> list[RunRecord]:
    """Read all RunRecords from a JSONL file or experiment directory."""
    records_file = resolve_records_path(path)
    records: list[RunRecord] = []
    with records_file.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(RunRecord.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Invalid RunRecord at {records_file}:{line_no}: {exc}") from exc
    return records


def records_to_dataframe(records: list[RunRecord]) -> pd.DataFrame:
    """Convert RunRecords to a flat pandas DataFrame (keeping latest record if retried)."""
    if not records:
        return pd.DataFrame()
    rows = [json.loads(r.model_dump_json()) for r in records]
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(
        subset=["experiment_id", "task_id", "agent_id", "attempt"], keep="last"
    ).reset_index(drop=True)
    df["passed_num"] = df["passed"].map(
        lambda v: np.nan if v is None or pd.isna(v) else float(bool(v))
    )
    return df


def build_outcome_matrix(
    df: pd.DataFrame,
    agent_id: str,
    task_order: list[str] | None = None,
) -> tuple[np.ndarray, list[str], int]:
    """Build a (n_tasks x n_attempts) float matrix of 0/1/NaN for an agent.

    Returns (matrix, task_ids, excluded_all_nan_tasks_count).
    """
    sub = df[df["agent_id"] == agent_id].copy()
    if sub.empty:
        raise ValueError(f"No records found for agent_id={agent_id!r}")

    tasks = sorted(sub["task_id"].unique().tolist()) if task_order is None else list(task_order)
    attempts = sorted(sub["attempt"].unique().tolist())

    pivot = sub.pivot_table(
        index="task_id",
        columns="attempt",
        values="passed_num",
        aggfunc="first",
        dropna=False,
    )
    pivot = pivot.reindex(index=tasks, columns=attempts)
    mat = pivot.to_numpy(dtype=float)

    # Identify tasks with zero valid (non-NaN) runs
    valid_mask = ~np.all(np.isnan(mat), axis=1)
    excluded = int(np.sum(~valid_mask))
    if excluded > 0:
        mat = mat[valid_mask]
        tasks = [t for t, keep in zip(tasks, valid_mask, strict=True) if keep]

    return mat, tasks, excluded
