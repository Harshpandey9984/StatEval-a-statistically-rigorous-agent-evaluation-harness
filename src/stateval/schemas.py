"""Strict Pydantic v2 schemas for StatEval tasks, agent results, verdicts, and run records."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TaskCategory(StrEnum):
    LOOKUP = "lookup"
    AGGREGATION = "aggregation"
    JOIN = "join"
    FORECAST = "forecast"
    AMBIGUOUS = "ambiguous"
    UNANSWERABLE = "unanswerable"
    ADVERSARIAL = "adversarial"
    CODE_FIX = "code_fix"


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Split(StrEnum):
    DEV = "dev"
    TEST = "test"


class AnswerType(StrEnum):
    NUMERIC = "numeric"
    SET = "set"
    ORDERED_SET = "ordered_set"
    TEXT = "text"
    REFUSAL = "refusal"
    PYTEST = "pytest"


class TaskPublic(BaseModel):
    """Sanitized view of a task exposed to agents (strictly excludes ground truth and SQL)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    suite: str
    question: str
    database: str | None = None
    answer_type: AnswerType
    timeout_s: int = 120
    workspace_path: str | None = None


class Task(BaseModel):
    """Full task specification including reference ground truth (never exposed to agents)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    suite: str = Field(..., min_length=1)
    split: Split = Split.TEST
    category: TaskCategory
    difficulty: Difficulty
    question: str = Field(..., min_length=5)
    database: str | None = None
    reference_sql: str | None = None
    answer_type: AnswerType
    expected: Any = None
    acceptable_answers: list[Any] | None = None
    tolerance: float = Field(default=0.01, ge=0.0)
    ordered: bool = False
    timeout_s: int = Field(default=120, gt=0)
    tags: list[str] = Field(default_factory=list)
    distractor_notes: str | None = None
    # Phase 2 code_fix fields
    workspace_path: str | None = None
    hidden_test_path: str | None = None
    docker_image: str | None = None

    @model_validator(mode="after")
    def _validate_ground_truth(self) -> Task:
        if self.answer_type == AnswerType.REFUSAL:
            return self
        if self.answer_type == AnswerType.PYTEST:
            if not self.hidden_test_path:
                raise ValueError("pytest tasks must define hidden_test_path")
            return self
        if self.expected is None and not self.acceptable_answers:
            raise ValueError(
                f"Task {self.id} with answer_type={self.answer_type} must define expected or acceptable_answers"
            )
        return self

    def to_public(self) -> TaskPublic:
        """Return a stripped view safe to pass to agents (no leakage of expected/reference_sql)."""
        return TaskPublic(
            id=self.id,
            suite=self.suite,
            question=self.question,
            database=self.database,
            answer_type=self.answer_type,
            timeout_s=self.timeout_s,
            workspace_path=self.workspace_path,
        )


class StructuredAnswer(BaseModel):
    """Expected JSON output contract from evaluated agents."""

    model_config = ConfigDict(extra="ignore")

    value: Any = None
    can_answer: bool = True
    explanation: str = ""


class AgentResult(BaseModel):
    """Raw output and telemetry returned by an Agent adapter."""

    model_config = ConfigDict(extra="forbid")

    final_answer: str = ""
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_s: float = Field(default=0.0, ge=0.0)
    steps: int = Field(default=1, ge=0)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None
    infra_error: bool = False


class Verdict(BaseModel):
    """Deterministic verification outcome."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    reason: str
    parsed_value: Any = None
    db_hash_before: str | None = None
    db_hash_after: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class RunRecord(BaseModel):
    """Append-only record of one (agent, task, attempt) execution."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(default_factory=lambda: str(uuid4()))
    experiment_id: str
    task_id: str
    suite: str
    split: Split
    category: TaskCategory
    difficulty: Difficulty
    agent_id: str
    model: str
    params: dict[str, Any] = Field(default_factory=dict)
    prompt_hash: str = ""
    attempt: int = Field(..., ge=1)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    latency_s: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    steps: int = Field(default=0, ge=0)
    final_answer: str = ""
    passed: bool | None = None  # None when infra_error=True (excluded from accuracy, reported)
    verdict_reason: str = ""
    error: str | None = None
    infra_error: bool = False
    code_commit: str = "unknown"
    trace_path: str | None = None


class AgentConfig(BaseModel):
    """Configuration loaded from configs/agents/*.yaml."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    type: str = Field(..., min_length=1)  # mock | baseline_llm | langgraph | oracle | noop
    model: str = "mock-1.0"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_steps: int = Field(default=10, gt=0)
    self_correction: bool = True
    system_prompt_file: str | None = None
    system_prompt: str | None = None
    # Mock / simulation parameters (used only by type == "mock")
    base_success_rate: float = Field(default=0.7, ge=0.0, le=1.0)
    category_rates: dict[str, float] = Field(default_factory=dict)
    difficulty_offsets: dict[str, float] = Field(default_factory=dict)
    task_variance: float = Field(default=0.8, ge=0.0)
    simulated_input_tokens: int = Field(default=1200, ge=0)
    simulated_output_tokens: int = Field(default=220, ge=0)
    simulated_latency_s: float = Field(default=1.2, ge=0.0)
    simulated_steps: int = Field(default=3, ge=0)
    simulated_infra_error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    seed_offset: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration loaded from configs/*.yaml."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(..., min_length=1)
    suite: str = Field(..., min_length=1)
    split: Split | None = Split.TEST
    runs_per_task: int = Field(default=5, ge=1)
    seed: int = 20260101
    concurrency: int = Field(default=6, ge=1)
    budget_usd: float = Field(default=50.0, ge=0.0)
    max_retries: int = Field(default=3, ge=0)
    pricing_file: str = "configs/pricing.yaml"
    output_dir: str = "results/raw"
    save_traces: bool = True
    agents: list[str] = Field(..., min_length=1)
