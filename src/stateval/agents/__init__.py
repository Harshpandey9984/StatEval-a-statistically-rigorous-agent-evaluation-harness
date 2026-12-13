"""Agent factory and exports."""

from __future__ import annotations

from typing import Any

from stateval.agents.base import Agent, RunContext, hash_prompt, inspect_sqlite_schema
from stateval.agents.baseline_llm import BaselineLLMAgent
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
    if kind == "mock":
        return MockAgent(config, oracle_answers=oracle_answers)
    if kind in ("baseline_llm", "baseline"):
        return BaselineLLMAgent(config)
    if kind == "langgraph":
        return LangGraphAnalystAgent(config)
    raise ValueError(f"Unknown agent type {config.type!r} in agent config {config.id!r}")


__all__ = [
    "Agent",
    "BaselineLLMAgent",
    "LangGraphAnalystAgent",
    "MockAgent",
    "RunContext",
    "build_agent",
    "execute_readonly_sql",
    "hash_prompt",
    "inspect_sqlite_schema",
]
