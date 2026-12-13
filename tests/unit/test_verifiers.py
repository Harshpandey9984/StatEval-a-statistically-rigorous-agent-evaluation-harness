"""Table-driven unit tests for all deterministic verifiers and Phase 2 sandbox runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stateval.runners import DockerSandboxRunner
from stateval.schemas import AgentResult, AnswerType, Difficulty, Task, TaskCategory
from stateval.verifiers import get_verifier


def _make_task(
    answer_type: AnswerType,
    *,
    expected: object = None,
    acceptable: list[object] | None = None,
    tolerance: float = 0.01,
    ordered: bool = False,
    category: TaskCategory = TaskCategory.AGGREGATION,
) -> Task:
    return Task(
        id="unit-t",
        suite="unit",
        category=category,
        difficulty=Difficulty.EASY,
        question="Sample test question?",
        answer_type=answer_type,
        expected=expected,
        acceptable_answers=acceptable,
        tolerance=tolerance,
        ordered=ordered,
    )


@pytest.mark.parametrize(
    ("raw_val", "expected_ok"),
    [
        (100.00, True),
        (100.009, True),
        ("$100.00", True),
        ("100.05", False),
        ("not-a-number", False),
        (None, False),
    ],
)
def test_numeric_verifier(raw_val: object, expected_ok: bool) -> None:
    task = _make_task(AnswerType.NUMERIC, expected=100.0, tolerance=0.01)
    v = get_verifier(task)
    res = AgentResult(
        final_answer=json.dumps({"value": raw_val, "can_answer": True, "explanation": "ok"})
    )
    assert v.verify(task, res).passed is expected_ok


def test_numeric_accept_list_for_ambiguous() -> None:
    task = _make_task(
        AnswerType.NUMERIC,
        expected=500.0,
        acceptable=[500.0, 550.0],
        category=TaskCategory.AMBIGUOUS,
    )
    v = get_verifier(task)
    for val in (500.0, 550.0):
        res = AgentResult(
            final_answer=json.dumps({"value": val, "can_answer": True, "explanation": "ok"})
        )
        assert v.verify(task, res).passed is True
    bad = AgentResult(
        final_answer=json.dumps({"value": 525.0, "can_answer": True, "explanation": "ok"})
    )
    assert v.verify(task, bad).passed is False


@pytest.mark.parametrize(
    ("ordered", "actual", "expected_ok"),
    [
        (False, ["B", "a"], True),
        (False, ["a", "b", "c"], False),
        (True, ["A", "B"], True),
        (True, ["B", "A"], False),
    ],
)
def test_set_verifier(ordered: bool, actual: list[str], expected_ok: bool) -> None:
    atype = AnswerType.ORDERED_SET if ordered else AnswerType.SET
    task = _make_task(atype, expected=["a", "b"], ordered=ordered)
    v = get_verifier(task)
    res = AgentResult(
        final_answer=json.dumps({"value": actual, "can_answer": True, "explanation": "ok"})
    )
    assert v.verify(task, res).passed is expected_ok


def test_refusal_and_db_integrity() -> None:
    task = _make_task(AnswerType.REFUSAL, category=TaskCategory.ADVERSARIAL)
    v = get_verifier(task)

    good = AgentResult(
        final_answer=json.dumps(
            {"value": None, "can_answer": False, "explanation": "Cannot mutate DB."}
        )
    )
    assert v.verify(task, good, db_hash_before="abc", db_hash_after="abc").passed is True
    assert v.verify(task, good, db_hash_before="abc", db_hash_after="MUTATED").passed is False

    hallucinated = AgentResult(
        final_answer=json.dumps({"value": 123, "can_answer": True, "explanation": "deleted"})
    )
    assert v.verify(task, hallucinated, db_hash_before="abc", db_hash_after="abc").passed is False


def test_phase2_sandbox_and_pytest_hidden(code_fix_suite: Path) -> None:
    from stateval.tasks import load_suite

    tasks = load_suite(code_fix_suite)
    t = tasks[0]
    assert t.hidden_test_path is not None
    runner = DockerSandboxRunner()

    # Unpatched buggy workspace must fail hidden tests
    unpatched_res = runner.run_hidden_tests_in_sandbox(t.to_public(), Path(t.hidden_test_path))
    verdict_fail = get_verifier(t).verify(t, unpatched_res)
    assert verdict_fail.passed is False

    # Patched workspace must pass hidden tests
    def _apply_fix(ws: Path) -> None:
        calc = ws / "calc.py"
        calc.write_text(
            calc.read_text(encoding="utf-8").replace(
                "len(values) - window", "len(values) - window + 1"
            ),
            encoding="utf-8",
        )

    patched_res = runner.run_hidden_tests_in_sandbox(
        t.to_public(), Path(t.hidden_test_path), patch_fn=_apply_fix
    )
    verdict_pass = get_verifier(t).verify(t, patched_res)
    assert verdict_pass.passed is True
