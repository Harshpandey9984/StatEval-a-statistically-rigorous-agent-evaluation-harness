"""End-to-end integration test with MockAgent: run -> resume -> analyze -> report -> audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stateval.agents import build_agent
from stateval.config import load_pricing
from stateval.reports import analyze_experiment, render_report
from stateval.runners import ExperimentExecutor
from stateval.schemas import AgentConfig, ExperimentConfig, Split
from stateval.tasks import load_suite


@pytest.mark.asyncio
async def test_end_to_end_pipeline_and_resume(data_analysis_suite: Path, tmp_path: Path) -> None:
    tasks = load_suite(data_analysis_suite, split=Split.DEV)
    oracle_map = {
        t.id: {
            "category": t.category.value,
            "difficulty": t.difficulty.value,
            "expected": t.expected
            if t.expected is not None
            else (t.acceptable_answers[0] if t.acceptable_answers else None),
        }
        for t in tasks
    }

    a_cfg = AgentConfig(
        id="agent-strong",
        type="mock",
        model="sim-sonnet-4",
        base_success_rate=0.85,
        seed_offset=1,
        simulated_latency_s=0.01,
    )
    b_cfg = AgentConfig(
        id="agent-weak",
        type="mock",
        model="sim-haiku-3-5",
        base_success_rate=0.35,
        seed_offset=2,
        simulated_latency_s=0.01,
    )

    exp_cfg = ExperimentConfig(
        experiment_id="int_test",
        suite=str(data_analysis_suite),
        split=Split.DEV,
        runs_per_task=3,
        seed=20260101,
        concurrency=4,
        budget_usd=20.0,
        output_dir=str(tmp_path / "raw"),
        save_traces=False,
        agents=["a", "b"],
    )
    pricing = load_pricing("configs/pricing.yaml")
    agents = [
        build_agent(a_cfg, oracle_answers=oracle_map),
        build_agent(b_cfg, oracle_answers=oracle_map),
    ]

    executor = ExperimentExecutor(exp_cfg, agents, tasks, pricing)
    summary = await executor.run_all()
    assert summary.executed_runs == len(tasks) * 2 * 3
    assert summary.skipped_resumed == 0

    # Resume check: re-running skips every already-persisted (task, agent, attempt)
    executor2 = ExperimentExecutor(exp_cfg, agents, tasks, pricing)
    summary2 = await executor2.run_all()
    assert summary2.executed_runs == 0
    assert summary2.skipped_resumed == len(tasks) * 2 * 3

    # Analyze & render report
    proc_dir = tmp_path / "processed"
    payload = analyze_experiment(
        tmp_path / "raw" / "int_test",
        proc_dir,
        n_boot=500,
        n_perm=500,
        budget_reps=50,
    )
    assert payload["n_tasks"] == len(tasks)
    assert len(payload["summary"]) == 2
    assert len(payload["pairwise"]) == 1

    md_path, html_path = render_report(proc_dir, tmp_path / "report.md")
    assert md_path.exists() and md_path.stat().st_size > 500
    assert html_path.exists() and html_path.stat().st_size > 500
    fig_dir = tmp_path / "figures" / "int_test"
    for stem in (
        "tier_dot_whisker",
        "passk_curves",
        "budget_curve",
        "cost_vs_accuracy",
        "variance_decomposition",
        "category_heatmap",
    ):
        assert (fig_dir / f"{stem}.png").exists()
        assert (fig_dir / f"{stem}.svg").exists()

    # Check analysis.json is valid JSON
    parsed = json.loads((proc_dir / "analysis.json").read_text(encoding="utf-8"))
    assert parsed["experiment_id"] == "int_test"
