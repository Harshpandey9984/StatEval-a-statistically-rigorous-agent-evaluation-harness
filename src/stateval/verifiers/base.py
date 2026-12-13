"""Base verifier protocol, structured answer parser, and verifier registry."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Protocol

from stateval.schemas import AgentResult, StructuredAnswer, Task, Verdict

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_BRACE_RE = re.compile(r"(\{.*\})", re.DOTALL)


class Verifier(Protocol):
    """Protocol implemented by all deterministic task verifiers."""

    def verify(
        self,
        task: Task,
        result: AgentResult,
        *,
        db_hash_before: str | None = None,
        db_hash_after: str | None = None,
    ) -> Verdict: ...


def file_sha256(path: Path | str | None) -> str | None:
    """Compute SHA-256 hex digest of a file if it exists."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_structured_answer(raw_text: str) -> tuple[StructuredAnswer | None, str | None]:
    """Parse an agent's final_answer string into a StructuredAnswer JSON payload."""
    text = (raw_text or "").strip()
    if not text:
        return None, "empty agent output"

    candidates = [text]
    fence_match = _FENCE_RE.search(text)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())
    else:
        brace_match = _BRACE_RE.search(text)
        if brace_match:
            candidates.append(brace_match.group(1).strip())

    for cand in candidates:
        try:
            payload = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and (
            "value" in payload or "can_answer" in payload or "explanation" in payload
        ):
            try:
                return StructuredAnswer.model_validate(payload), None
            except Exception as exc:
                return None, f"schema validation failed: {exc}"

    return None, "final_answer is not valid StructuredAnswer JSON"


class TextVerifier:
    """Case- and whitespace-normalized text equality verifier."""

    @staticmethod
    def _norm(val: object) -> str:
        return " ".join(str(val).strip().lower().split())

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
                reason="agent refused an answerable task",
                parsed_value=parsed.value,
            )
        if parsed.value is None:
            return Verdict(passed=False, reason="missing value field")

        actual = self._norm(parsed.value)
        targets = task.acceptable_answers if task.acceptable_answers else [task.expected]
        norm_targets = [self._norm(t) for t in targets]
        passed = actual in norm_targets
        return Verdict(
            passed=passed,
            reason="text match" if passed else f"text mismatch: got {parsed.value!r}",
            parsed_value=parsed.value,
            db_hash_before=db_hash_before,
            db_hash_after=db_hash_after,
        )
