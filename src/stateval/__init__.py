"""StatEval: A statistically rigorous evaluation harness for LLM agents."""

from stateval.schemas import (
    AgentConfig,
    AgentResult,
    AnswerType,
    Difficulty,
    ExperimentConfig,
    RunRecord,
    Split,
    StructuredAnswer,
    Task,
    TaskCategory,
    TaskPublic,
    Verdict,
)

__version__ = "0.1.0"

__all__ = [
    "AgentConfig",
    "AgentResult",
    "AnswerType",
    "Difficulty",
    "ExperimentConfig",
    "RunRecord",
    "Split",
    "StructuredAnswer",
    "Task",
    "TaskCategory",
    "TaskPublic",
    "Verdict",
    "__version__",
]
