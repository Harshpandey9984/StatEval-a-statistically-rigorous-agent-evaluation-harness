"""Append-only JSONL store for raw experiment RunRecords and execution traces."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from stateval.schemas import RunRecord


class JsonlStore:
    """Thread-safe, append-only JSONL store with resume support."""

    def __init__(self, experiment_dir: str | Path) -> None:
        self.experiment_dir = Path(experiment_dir)
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.records_path = self.experiment_dir / "records.jsonl"
        self.traces_dir = self.experiment_dir / "traces"
        self._lock = threading.Lock()

    def completed_keys(self) -> set[tuple[str, str, int]]:
        """Return (task_id, agent_id, attempt) keys already persisted on disk for resume."""
        keys: set[tuple[str, str, int]] = set()
        if not self.records_path.exists():
            return keys
        with self.records_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                keys.add((str(rec["task_id"]), str(rec["agent_id"]), int(rec["attempt"])))
        return keys

    def write_trace(self, run_id: str, trace: list[dict[str, Any]]) -> str | None:
        """Persist per-run trace events to traces/<run_id>.jsonl and return relative path."""
        if not trace:
            return None
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        tpath = self.traces_dir / f"{run_id}.jsonl"
        with tpath.open("w", encoding="utf-8") as f:
            for item in trace:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return tpath.as_posix()

    def append(self, record: RunRecord) -> None:
        """Append a single RunRecord as one JSON line (never modifies prior records)."""
        payload = record.model_dump_json() + "\n"
        with self._lock, self.records_path.open("a", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
