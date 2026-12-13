"""Agent factory and exports."""

from __future__ import annotations

from typing import Any

from stateval.agents.base import Agent, RunContext, hash_prompt, inspect_sqlite_schema
from stateval.agents.baseline_llm import BaselineLLMAgent
from stateval.agents.gemini_agent import GeminiBaselineAgent, GeminiToolAnalystAgent
from stateval.agents.langgraph_agent import LangGraphAnalystAgent, execute_readonly_sql
from stateval.agents.mock import MockAgent
from stateval.schemas import AgentConfig


def build_agent(
    config: AgentConfig,
    *,
    oracle_answers: dict[str, dict[str, Any]] | None = None,
) -> Agent:
    """Instantiate an Agent adapter from an AgentConfig."""
    kind = config.type.strip().lower()
    model_lower = config.model.strip().lower()

    if kind == "mock":
        return MockAgent(config, oracle_answers=oracle_answers)
    if kind in ("gemini_baseline",):
        return GeminiBaselineAgent(config)
    if kind in ("gemini_analyst", "gemini"):
        return GeminiToolAnalystAgent(config)
    if kind in ("baseline_llm", "baseline"):
        if model_lower.startswith("gemini"):
            return GeminiBaselineAgent(config)
        return BaselineLLMAgent(config)
    if kind == "langgraph":
        if model_lower.startswith("gemini"):
            return GeminiToolAnalystAgent(config)
        return LangGraphAnalystAgent(config)
    raise ValueError(f"Unknown agent type {config.type!r} in agent config {config.id!r}")


__all__ = [
    "Agent",
    "BaselineLLMAgent",
    "GeminiBaselineAgent",
    "GeminiToolAnalystAgent",
    "LangGraphAnalystAgent",
    "MockAgent",
    "RunContext",
    "build_agent",
    "execute_readonly_sql",
    "hash_prompt",
    "inspect_sqlite_schema",
]
