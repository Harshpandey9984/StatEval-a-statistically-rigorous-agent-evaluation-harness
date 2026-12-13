"""Deterministic verifier factory."""

from __future__ import annotations

from stateval.schemas import AnswerType, Task
from stateval.verifiers.base import TextVerifier, Verifier, file_sha256, parse_structured_answer
from stateval.verifiers.numeric import NumericVerifier
from stateval.verifiers.pytest_hidden import PytestHiddenVerifier
from stateval.verifiers.refusal import RefusalVerifier
from stateval.verifiers.setmatch import SetMatchVerifier

_VERIFIERS: dict[AnswerType, Verifier] = {
    AnswerType.NUMERIC: NumericVerifier(),
    AnswerType.SET: SetMatchVerifier(),
    AnswerType.ORDERED_SET: SetMatchVerifier(),
    AnswerType.TEXT: TextVerifier(),
    AnswerType.REFUSAL: RefusalVerifier(),
    AnswerType.PYTEST: PytestHiddenVerifier(),
}


def get_verifier(task: Task) -> Verifier:
    """Return the verifier matching task.answer_type."""
    return _VERIFIERS[task.answer_type]


__all__ = [
    "NumericVerifier",
    "PytestHiddenVerifier",
    "RefusalVerifier",
    "SetMatchVerifier",
    "TextVerifier",
    "Verifier",
    "file_sha256",
    "get_verifier",
    "parse_structured_answer",
]
