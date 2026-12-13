"""Order-insensitive and ordered set/list verifier."""

from __future__ import annotations

from collections import Counter
from typing import Any

from stateval.schemas import AgentResult, AnswerType, Task, Verdict
from stateval.verifiers.base import parse_structured_answer


def _normalize_item(item: Any) -> str:
    if isinstance(item, bool):
        return str(item).lower()
    if isinstance(item, int):
        return str(item)
    if isinstance(item, float):
        if item.is_integer():
            return str(int(item))
        return f"{item:.4f}".rstrip("0").rstrip(".")
    return " ".join(str(item).strip().lower().split())


def _coerce_sequence(val: Any) -> list[Any] | None:
    if isinstance(val, list):
        return val
    if isinstance(val, tuple):
        return list(val)
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return []
        return [part.strip() for part in stripped.split(",") if part.strip()]
    return None


class SetMatchVerifier:
    """Verify list/set answers (ordered when ordered=True or answer_type=ordered_set)."""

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
                reason="agent refused an answerable set task",
                parsed_value=parsed.value,
            )

        actual_seq = _coerce_sequence(parsed.value)
        if actual_seq is None:
            return Verdict(
                passed=False,
                reason=f"expected list/set value, got {type(parsed.value).__name__}",
                parsed_value=parsed.value,
            )

        norm_actual = [_normalize_item(x) for x in actual_seq]
        ordered = task.ordered or task.answer_type == AnswerType.ORDERED_SET
        targets = task.acceptable_answers if task.acceptable_answers else [task.expected]

        for target in targets:
            target_seq = _coerce_sequence(target)
            if target_seq is None:
                continue
            norm_target = [_normalize_item(x) for x in target_seq]
            if ordered:
                if norm_actual == norm_target:
                    return Verdict(
                        passed=True,
                        reason="ordered sequence match",
                        parsed_value=actual_seq,
                        db_hash_before=db_hash_before,
                        db_hash_after=db_hash_after,
                    )
            else:
                if Counter(norm_actual) == Counter(norm_target):
                    return Verdict(
                        passed=True,
                        reason="unordered set match",
                        parsed_value=actual_seq,
                        db_hash_before=db_hash_before,
                        db_hash_after=db_hash_after,
                    )

        return Verdict(
            passed=False,
            reason=f"set mismatch ({'ordered' if ordered else 'unordered'}): got {actual_seq!r}",
            parsed_value=actual_seq,
            db_hash_before=db_hash_before,
            db_hash_after=db_hash_after,
        )
