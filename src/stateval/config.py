"""YAML configuration loaders for experiments, agents, and model pricing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from stateval.schemas import AgentConfig, ExperimentConfig


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file {path}, got {type(data).__name__}")
    return data


def resolve_path(raw_path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to cwd first, then relative to base_dir."""
    p = Path(raw_path)
    if p.is_absolute() or p.exists():
        return p
    if base_dir is not None:
        candidate = base_dir / p
        if candidate.exists():
            return candidate
    return p


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig YAML file."""
    cfg_path = Path(path)
    raw = _load_yaml(cfg_path)
    return ExperimentConfig.model_validate(raw)


def load_agent_config(path: str | Path, base_dir: Path | None = None) -> AgentConfig:
    """Load and validate an AgentConfig YAML file, reading system_prompt_file if specified."""
    resolved = resolve_path(path, base_dir=base_dir)
    raw = _load_yaml(resolved)
    cfg = AgentConfig.model_validate(raw)
    if cfg.system_prompt_file and not cfg.system_prompt:
        prompt_path = resolve_path(cfg.system_prompt_file, base_dir=resolved.parent)
        if prompt_path.exists():
            cfg.system_prompt = prompt_path.read_text(encoding="utf-8")
    return cfg


def load_pricing(path: str | Path) -> dict[str, dict[str, float]]:
    """Load per-model token pricing (USD per 1M tokens) from YAML."""
    p = Path(path)
    if not p.exists():
        return {}
    raw = _load_yaml(p)
    models = raw.get("models", raw)
    pricing: dict[str, dict[str, float]] = {}
    for model_id, entry in models.items():
        if isinstance(entry, dict) and (
            "input_per_1m_usd" in entry or "output_per_1m_usd" in entry
        ):
            pricing[str(model_id)] = {
                "input_per_1m_usd": float(entry.get("input_per_1m_usd", 0.0)),
                "output_per_1m_usd": float(entry.get("output_per_1m_usd", 0.0)),
            }
    return pricing
