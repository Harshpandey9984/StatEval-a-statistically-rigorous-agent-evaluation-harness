"""Base Agent protocol, RunContext, and prompt hashing utilities."""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from stateval.schemas import AgentResult, TaskPublic


@dataclass
class RunContext:
    """Per-run execution context passed to every agent."""

    experiment_id: str
    attempt: int
    seed: int
    max_retries: int = 3
    extra: dict[str, Any] = field(default_factory=dict)


class Agent(Protocol):
    """Protocol implemented by all evaluated LLM and mock agents."""

    id: str
    model: str
    prompt_hash: str
    params: dict[str, Any]

    async def run(self, task: TaskPublic, ctx: RunContext) -> AgentResult: ...


def hash_prompt(text: str | None) -> str:
    """Return short SHA-256 hash of a prompt string for reproducibility tracking."""
    if not text:
        return "none"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def inspect_sqlite_schema(db_path: str | None) -> str:
    """Return read-only CREATE TABLE DDL statements for a SQLite database (no data rows)."""
    if not db_path:
        return ""
    p = Path(db_path)
    if not p.exists():
        return ""
    uri = f"file:{p.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type IN ('table', 'view') AND sql IS NOT NULL ORDER BY name"
        ).fetchall()
        return "\n\n".join(r[0] for r in rows if r[0])
    finally:
        conn.close()
