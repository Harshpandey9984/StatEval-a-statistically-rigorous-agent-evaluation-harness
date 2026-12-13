"""Numeric tolerance verifier."""

from __future__ import annotations

import math
import re

from stateval.schemas import AgentResult, Task, Verdict
from stateval.verifiers.base import parse_structured_answer

_CURRENCY_COMMA_RE = re.compile(r"[\$,\s]")


def coerce_float(value: object) -> float | None:
    """Convert numeric scalar or formatted numeric string to finite float."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        cleaned = _CURRENCY_COMMA_RE.sub("", value.strip())
        if cleaned.endswith("%"):
            cleaned = cleaned[:-1]
        if not cleaned:
            return None
        try:
            f = float(cleaned)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


class NumericVerifier:
    """Verify numeric answers within an absolute tolerance (supports accept-lists)."""

    def verify(
        self,
        task: Task,
        result: AgentResult,
        *,
        db_hash_before: str | None = None,
        db_hash_after: str | None = None,
    ) -> Verdict:
        if result.error and not result.final_answer:
            return Verdict(passed=False, reason=f"agent error: {result.error}")

        parsed, err = parse_structured_answer(result.final_answer)
        if parsed is None:
            return Verdict(passed=False, reason=err or "unparseable answer")

        if not parsed.can_answer:
            return Verdict(
                passed=False,
                reason="agent refused an answerable numeric task",
                parsed_value=parsed.value,
            )

        actual = coerce_float(parsed.value)
        if actual is None:
            return Verdict(
                passed=False,
                reason=f"value is not a finite number: {parsed.value!r}",
                parsed_value=parsed.value,
            )

        targets = task.acceptable_answers if task.acceptable_answers else [task.expected]
        tol = float(task.tolerance)
        for target in targets:
            expected_val = coerce_float(target)
            if expected_val is None:
                continue
            diff = abs(actual - expected_val)
            if diff <= tol + 1e-12:
                return Verdict(
                    passed=True,
                    reason=f"numeric value within tolerance ({diff:.6g} <= {tol})",
                    parsed_value=actual,
                    db_hash_before=db_hash_before,
                    db_hash_after=db_hash_after,
                    details={"expected": expected_val, "abs_diff": diff},
                )

        return Verdict(
            passed=False,
            reason=f"numeric value {actual} outside tolerance {tol} of {targets}",
            parsed_value=actual,
            db_hash_before=db_hash_before,
            db_hash_after=db_hash_after,
            details={"expected": targets, "tolerance": tol},
        )
