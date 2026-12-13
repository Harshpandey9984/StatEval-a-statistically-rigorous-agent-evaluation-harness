"""Task suite YAML loader."""

from __future__ import annotations

from pathlib import Path

import yaml

from stateval.schemas import Split, Task


def load_task_file(path: Path, suite_dir: Path) -> Task:
    """Load and validate a single task YAML file."""
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in task file {path}")

    # Resolve relative database / workspace / hidden_test paths relative to suite_dir
    for key in ("database", "workspace_path", "hidden_test_path"):
        val = data.get(key)
        if isinstance(val, str) and val:
            p = Path(val)
            if not p.is_absolute():
                candidate = suite_dir / p
                if candidate.exists():
                    data[key] = str(candidate)

    return Task.model_validate(data)


def load_suite(suite_dir: str | Path, split: Split | None = None) -> list[Task]:
    """Load all task YAML files from <suite_dir>/tasks/*.yaml, optionally filtered by split."""
    sdir = Path(suite_dir)
    tasks_dir = sdir / "tasks"
    if not tasks_dir.exists():
        raise FileNotFoundError(f"Tasks directory not found: {tasks_dir}")

    yaml_files = sorted(list(tasks_dir.glob("*.yaml")) + list(tasks_dir.glob("*.yml")))
    if not yaml_files:
        raise ValueError(f"No task YAML files found in {tasks_dir}")

    tasks: list[Task] = []
    seen_ids: set[str] = set()
    for yf in yaml_files:
        task = load_task_file(yf, sdir)
        if task.id in seen_ids:
            raise ValueError(f"Duplicate task id {task.id!r} in {yf}")
        seen_ids.add(task.id)
        if split is None or task.split == split:
            tasks.append(task)

    return tasks
