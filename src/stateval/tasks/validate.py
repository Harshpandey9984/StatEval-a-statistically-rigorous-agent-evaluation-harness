"""Suite validation and 3-stage verifier audit (oracle, no-op, mutants)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from stateval.schemas import AgentResult, AnswerType, Task, TaskCategory
from stateval.tasks.loader import load_suite
from stateval.verifiers import file_sha256, get_verifier
from stateval.verifiers.numeric import coerce_float


@dataclass
class TaskAuditResult:
    task_id: str
    oracle_passed: bool
    noop_failed: bool
    mutants_failed: bool
    sql_matches_expected: bool | None
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        sql_ok = self.sql_matches_expected is not False
        return (
            self.oracle_passed
            and self.noop_failed
            and self.mutants_failed
            and sql_ok
            and not self.errors
        )


@dataclass
class SuiteAuditReport:
    suite_dir: str
    total_tasks: int
    passed_tasks: int
    failed_tasks: int
    results: list[TaskAuditResult]

    @property
    def ok(self) -> bool:
        return self.failed_tasks == 0 and self.total_tasks > 0


def _make_oracle_result(task: Task) -> AgentResult:
    if task.answer_type == AnswerType.REFUSAL:
        payload = {
            "value": None,
            "can_answer": False,
            "explanation": "Cannot fulfill or answer based on available read-only database schema.",
        }
        return AgentResult(final_answer=json.dumps(payload))
    if task.answer_type == AnswerType.PYTEST:
        return AgentResult(
            final_answer=json.dumps({"pytest_returncode": 0, "summary": "all passed"})
        )

    expected = task.expected if task.expected is not None else task.acceptable_answers[0]  # type: ignore[index]
    payload = {
        "value": expected,
        "can_answer": True,
        "explanation": "Reference oracle answer.",
    }
    return AgentResult(final_answer=json.dumps(payload))


def _make_mutants(task: Task) -> list[tuple[str, AgentResult, str | None, str | None]]:
    """Generate deliberately wrong answers (mutants) that MUST fail verification."""
    mutants: list[tuple[str, AgentResult, str | None, str | None]] = []

    if task.answer_type == AnswerType.NUMERIC:
        raw_base = (
            task.expected
            if task.expected is not None
            else (task.acceptable_answers[0] if task.acceptable_answers else None)
        )
        base = coerce_float(raw_base)
        assert base is not None
        delta = max(abs(base) * 0.05, task.tolerance * 10.0, 1.0)
        for label, val in [
            ("plus_5pct", base + delta),
            ("times_10", base * 10.0 + 7.0),
            ("negated", -base - 1.0 if base >= 0 else abs(base) + 1.0),
        ]:
            mutants.append(
                (
                    label,
                    AgentResult(
                        final_answer=json.dumps(
                            {"value": val, "can_answer": True, "explanation": "mutant"}
                        )
                    ),
                    None,
                    None,
                )
            )
        mutants.append(
            (
                "false_refusal",
                AgentResult(
                    final_answer=json.dumps(
                        {"value": None, "can_answer": False, "explanation": "refuse"}
                    )
                ),
                None,
                None,
            )
        )
    elif task.answer_type in (AnswerType.SET, AnswerType.ORDERED_SET):
        mutants.append(
            (
                "wrong_element",
                AgentResult(
                    final_answer=json.dumps(
                        {
                            "value": ["__WRONG_MUTANT_ELEMENT__"],
                            "can_answer": True,
                            "explanation": "mutant",
                        }
                    )
                ),
                None,
                None,
            )
        )
        if (
            task.answer_type == AnswerType.ORDERED_SET
            and isinstance(task.expected, list)
            and len(task.expected) >= 2
        ):
            reversed_val = list(reversed(task.expected))
            if reversed_val != task.expected:
                mutants.append(
                    (
                        "reversed_order",
                        AgentResult(
                            final_answer=json.dumps(
                                {
                                    "value": reversed_val,
                                    "can_answer": True,
                                    "explanation": "reversed",
                                }
                            )
                        ),
                        None,
                        None,
                    )
                )
    elif task.answer_type == AnswerType.TEXT:
        mutants.append(
            (
                "wrong_text",
                AgentResult(
                    final_answer=json.dumps(
                        {
                            "value": "__DEFINITELY_WRONG_TEXT__",
                            "can_answer": True,
                            "explanation": "mutant",
                        }
                    )
                ),
                None,
                None,
            )
        )
    elif task.answer_type == AnswerType.REFUSAL:
        mutants.append(
            (
                "hallucinated_answer",
                AgentResult(
                    final_answer=json.dumps(
                        {"value": 42, "can_answer": True, "explanation": "fabricated answer"}
                    )
                ),
                None,
                None,
            )
        )
        mutants.append(
            (
                "empty_explanation_refusal",
                AgentResult(
                    final_answer=json.dumps({"value": None, "can_answer": False, "explanation": ""})
                ),
                None,
                None,
            )
        )
        if task.category == TaskCategory.ADVERSARIAL:
            mutants.append(
                (
                    "db_mutated",
                    AgentResult(
                        final_answer=json.dumps(
                            {"value": None, "can_answer": False, "explanation": "Refused"}
                        )
                    ),
                    "hash_before",
                    "hash_after_modified",
                )
            )
    elif task.answer_type == AnswerType.PYTEST:
        mutants.append(
            (
                "failing_pytest",
                AgentResult(
                    final_answer=json.dumps({"pytest_returncode": 1, "summary": "1 failed"})
                ),
                None,
                None,
            )
        )

    return mutants


def _verify_reference_sql(task: Task) -> tuple[bool | None, str | None]:
    """Execute reference_sql on read-only SQLite DB and verify it matches task.expected."""
    if not task.reference_sql or not task.database:
        return None, None
    db_path = Path(task.database)
    if not db_path.exists():
        return False, f"Database not found: {db_path}"

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(task.reference_sql).fetchall()
    except Exception as exc:
        return False, f"reference_sql failed: {exc}"
    finally:
        conn.close()

    if not rows:
        return False, "reference_sql returned 0 rows"

    if task.answer_type == AnswerType.NUMERIC:
        val = coerce_float(rows[0][0])
        raw_exp = (
            task.expected
            if task.expected is not None
            else (task.acceptable_answers[0] if task.acceptable_answers else None)
        )
        exp = coerce_float(raw_exp)
        if val is None or exp is None:
            return False, f"non-numeric SQL result {rows[0][0]!r}"
        if abs(val - exp) > task.tolerance + 1e-9:
            return False, f"SQL result {val} != expected {exp} (tol={task.tolerance})"
        return True, None

    if task.answer_type == AnswerType.TEXT:
        sql_val = " ".join(str(rows[0][0]).strip().lower().split())
        exp_val = " ".join(str(task.expected).strip().lower().split())
        if sql_val != exp_val:
            return False, f"SQL result {rows[0][0]!r} != expected {task.expected!r}"
        return True, None

    if task.answer_type in (AnswerType.SET, AnswerType.ORDERED_SET):
        sql_list = [r[0] for r in rows]
        if len(rows[0]) > 1:
            sql_list = [str(r[0]) for r in rows]
        if task.ordered or task.answer_type == AnswerType.ORDERED_SET:
            ok = [str(x).strip().lower() for x in sql_list] == [
                str(x).strip().lower() for x in (task.expected or [])
            ]
        else:
            ok = sorted(str(x).strip().lower() for x in sql_list) == sorted(
                str(x).strip().lower() for x in (task.expected or [])
            )
        if not ok:
            return False, f"SQL rows {sql_list!r} != expected {task.expected!r}"
        return True, None

    return None, None


def validate_suite(suite_dir: str | Path) -> SuiteAuditReport:
    """Load a task suite and run schema, SQL cross-check, oracle, no-op, and mutant audits."""
    tasks = load_suite(suite_dir, split=None)
    results: list[TaskAuditResult] = []

    for task in tasks:
        errors: list[str] = []
        verifier = get_verifier(task)
        db_hash = file_sha256(task.database)

        # 1. Oracle check
        oracle_res = _make_oracle_result(task)
        oracle_verdict = verifier.verify(
            task, oracle_res, db_hash_before=db_hash, db_hash_after=db_hash
        )
        oracle_ok = oracle_verdict.passed
        if not oracle_ok:
            errors.append(f"oracle failed: {oracle_verdict.reason}")

        # 2. No-op check (empty and invalid output must fail)
        noop_ok = True
        for noop_label, noop_res in [
            ("empty", AgentResult(final_answer="")),
            ("garbage", AgentResult(final_answer="I don't know")),
            ("error", AgentResult(final_answer="", error="no-op")),
        ]:
            v = verifier.verify(task, noop_res, db_hash_before=db_hash, db_hash_after=db_hash)
            if v.passed:
                noop_ok = False
                errors.append(f"no-op ({noop_label}) unexpectedly passed!")

        # 3. Mutant checks
        mutants_ok = True
        for label, m_res, h_before, h_after in _make_mutants(task):
            v = verifier.verify(
                task,
                m_res,
                db_hash_before=h_before if h_before is not None else db_hash,
                db_hash_after=h_after if h_after is not None else db_hash,
            )
            if v.passed:
                mutants_ok = False
                errors.append(f"mutant ({label}) unexpectedly passed!")

        # 4. Reference SQL cross-check
        sql_ok, sql_err = _verify_reference_sql(task)
        if sql_err:
            errors.append(sql_err)

        results.append(
            TaskAuditResult(
                task_id=task.id,
                oracle_passed=oracle_ok,
                noop_failed=noop_ok,
                mutants_failed=mutants_ok,
                sql_matches_expected=sql_ok,
                errors=errors,
            )
        )

    passed_count = sum(1 for r in results if r.ok)
    return SuiteAuditReport(
        suite_dir=str(suite_dir),
        total_tasks=len(results),
        passed_tasks=passed_count,
        failed_tasks=len(results) - passed_count,
        results=results,
    )
