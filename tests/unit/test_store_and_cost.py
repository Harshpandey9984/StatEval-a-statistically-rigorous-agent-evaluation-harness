"""Unit tests for append-only store, cost/Pareto, budget guard, and read-only SQL."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from stateval.agents import execute_readonly_sql
from stateval.cost import compute_cost_usd, pareto_frontier
from stateval.runners import BudgetGuard
from stateval.schemas import Difficulty, RunRecord, Split, TaskCategory
from stateval.store import JsonlStore, load_run_records


def test_append_only_store_and_resume(tmp_path: Path) -> None:
    store = JsonlStore(tmp_path / "exp_x")
    r1 = RunRecord(
        experiment_id="exp_x",
        task_id="t1",
        suite="s",
        split=Split.TEST,
        category=TaskCategory.LOOKUP,
        difficulty=Difficulty.EASY,
        agent_id="a1",
        model="m1",
        attempt=1,
        passed=True,
    )
    r2 = RunRecord(
        experiment_id="exp_x",
        task_id="t1",
        suite="s",
        split=Split.TEST,
        category=TaskCategory.LOOKUP,
        difficulty=Difficulty.EASY,
        agent_id="a1",
        model="m1",
        attempt=2,
        passed=False,
    )
    store.append(r1)
    store.append(r2)

    keys = store.completed_keys()
    assert keys == {("t1", "a1", 1), ("t1", "a1", 2)}
    loaded = load_run_records(tmp_path / "exp_x")
    assert len(loaded) == 2
    assert loaded[0].run_id == r1.run_id


def test_cost_and_pareto_frontier() -> None:
    pricing = {"m-fast": {"input_per_1m_usd": 1.0, "output_per_1m_usd": 4.0}}
    cost = compute_cost_usd("m-fast", 100_000, 25_000, pricing)
    assert cost == pytest.approx(0.20, abs=1e-6)

    df = pd.DataFrame(
        [
            {"agent_id": "cheap_low", "mean_cost_usd": 0.01, "mean_pass_rate": 0.40},
            {"agent_id": "dominated", "mean_cost_usd": 0.05, "mean_pass_rate": 0.35},
            {"agent_id": "best_high", "mean_cost_usd": 0.04, "mean_pass_rate": 0.82},
        ]
    )
    out = pareto_frontier(df)
    flags = dict(zip(out["agent_id"], out["is_pareto_optimal"], strict=True))
    assert flags == {"cheap_low": True, "dominated": False, "best_high": True}


@pytest.mark.asyncio
async def test_budget_guard_stops_at_cap() -> None:
    guard = BudgetGuard(budget_usd=0.10)
    assert await guard.can_proceed() is True
    await guard.record_cost(0.06)
    assert await guard.can_proceed() is True
    await guard.record_cost(0.05)
    assert await guard.can_proceed() is False


def test_readonly_sql_blocks_mutations(data_analysis_suite: Path) -> None:
    db = str(data_analysis_suite / "dbs" / "sales_v1.sqlite")
    ok_res = json.loads(execute_readonly_sql(db, "SELECT COUNT(*) AS n FROM regions"))
    assert ok_res["rows"] == [[5]]

    for bad_sql in [
        "DELETE FROM orders WHERE order_id = 1",
        "DROP TABLE customers",
        "UPDATE orders SET net_amount = 0",
        "INSERT INTO regions VALUES (9, 'X', 'Y', 'Z', 1)",
    ]:
        err_res = json.loads(execute_readonly_sql(db, bad_sql))
        assert "error" in err_res

    # Empty path or directory path must return clean JSON error instead of opening '.'
    assert "error" in json.loads(execute_readonly_sql("", "SELECT 1"))
    assert "error" in json.loads(execute_readonly_sql(str(data_analysis_suite), "SELECT 1"))
