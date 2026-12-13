"""Unit tests for Pydantic schemas, leakage prevention, and suite validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from stateval.schemas import AnswerType, Difficulty, Split, Task, TaskCategory
from stateval.tasks import load_suite, validate_suite


def test_task_to_public_strips_ground_truth() -> None:
    task = Task(
        id="t-1",
        suite="data_analysis",
        split=Split.TEST,
        category=TaskCategory.AGGREGATION,
        difficulty=Difficulty.MEDIUM,
        question="What is total revenue?",
        database="dbs/sales_v1.sqlite",
        reference_sql="SELECT SUM(net_amount) FROM orders",
        answer_type=AnswerType.NUMERIC,
        expected=12345.67,
        acceptable_answers=[12345.67],
        tolerance=0.01,
    )
    pub = task.to_public()
    dumped = pub.model_dump()
    assert set(dumped.keys()) == {
        "id",
        "suite",
        "question",
        "database",
        "answer_type",
        "timeout_s",
        "workspace_path",
    }
    assert "reference_sql" not in dumped
    assert "expected" not in dumped
    assert "acceptable_answers" not in dumped


def test_task_requires_expected_for_non_refusal() -> None:
    with pytest.raises(ValueError):
        Task(
            id="t-bad",
            suite="data_analysis",
            category=TaskCategory.LOOKUP,
            difficulty=Difficulty.EASY,
            question="Missing expected value",
            answer_type=AnswerType.NUMERIC,
        )


def test_validate_data_analysis_suite(data_analysis_suite: Path) -> None:
    tasks_all = load_suite(data_analysis_suite, split=None)
    tasks_test = load_suite(data_analysis_suite, split=Split.TEST)
    tasks_dev = load_suite(data_analysis_suite, split=Split.DEV)

    assert len(tasks_all) == 52
    assert len(tasks_dev) == 15
    assert len(tasks_test) == 37

    report = validate_suite(data_analysis_suite)
    assert report.ok, [r.errors for r in report.results if not r.ok]
    assert report.passed_tasks == 52


def test_validate_code_fix_suite(code_fix_suite: Path) -> None:
    report = validate_suite(code_fix_suite)
    assert report.ok, [r.errors for r in report.results if not r.ok]
