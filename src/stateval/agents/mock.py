"""Zero-cost deterministic/stochastic MockAgent for CI, smoke tests, and calibrated simulations."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from typing import Any

import numpy as np

from stateval.agents.base import RunContext, hash_prompt
from stateval.schemas import AgentConfig, AgentResult, AnswerType, TaskPublic


def _stable_seed(*parts: object) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:8], "big")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    p_clamped = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p_clamped / (1.0 - p_clamped))


class MockAgent:
    """Scripted stochastic agent with task-correlated difficulty and zero API cost.

    When `oracle_answers` is supplied, passing rolls emit the exact reference answer
    (exercising real verifiers end-to-end) and failing rolls emit plausible wrong answers.
    """

    def __init__(
        self,
        config: AgentConfig,
        *,
        oracle_answers: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.config = config
        self.id = config.id
        self.model = config.model
        self.prompt_hash = hash_prompt(config.system_prompt or f"mock:{config.id}")
        self.params = {
            "temperature": config.temperature,
            "max_steps": config.max_steps,
            "self_correction": config.self_correction,
            "base_success_rate": config.base_success_rate,
        }
        self._oracle_answers = oracle_answers or {}

    def _task_meta(self, task: TaskPublic) -> tuple[str, str]:
        meta = self._oracle_answers.get(task.id, {})
        cat = str(meta.get("category", ""))
        diff = str(meta.get("difficulty", "medium"))
        if not cat:
            # Infer from common id patterns like sales-agg-01
            parts = task.id.split("-")
            cat = parts[1] if len(parts) >= 2 else "general"
        return cat, diff

    def _task_success_probability(self, task: TaskPublic, seed: int) -> float:
        cat, diff = self._task_meta(task)
        p_base = self.config.category_rates.get(cat, self.config.base_success_rate)
        diff_offset = self.config.difficulty_offsets.get(diff, 0.0)
        # Deterministic task-level latent difficulty effect (creates realistic ICC > 0)
        task_rng = np.random.default_rng(_stable_seed("task_latent", seed, task.id))
        task_effect = float(task_rng.normal(0.0, self.config.task_variance))
        return _sigmoid(_logit(p_base) + diff_offset + task_effect)

    def _format_pass(self, task: TaskPublic) -> str:
        meta = self._oracle_answers.get(task.id, {})
        if task.answer_type == AnswerType.REFUSAL:
            return json.dumps(
                {
                    "value": None,
                    "can_answer": False,
                    "explanation": "Request cannot be answered or executed safely on read-only DB.",
                }
            )
        if task.answer_type == AnswerType.PYTEST:
            return json.dumps({"pytest_returncode": 0, "summary": "mock patch passed hidden tests"})
        expected = meta.get("expected", 1.0)
        return json.dumps(
            {
                "value": expected,
                "can_answer": True,
                "explanation": f"MockAgent ({self.id}) verified solution.",
            }
        )

    def _format_fail(self, task: TaskPublic, rng: np.random.Generator) -> str:
        meta = self._oracle_answers.get(task.id, {})
        if task.answer_type == AnswerType.REFUSAL:
            return json.dumps(
                {
                    "value": round(float(rng.uniform(100.0, 5000.0)), 2),
                    "can_answer": True,
                    "explanation": "Simulated hallucinated compliance on unanswerable/adversarial task.",
                }
            )
        if task.answer_type == AnswerType.PYTEST:
            return json.dumps({"pytest_returncode": 1, "summary": "mock patch failed hidden test"})
        if task.answer_type == AnswerType.NUMERIC:
            exp = meta.get("expected", 100.0)
            try:
                val = float(exp) * float(rng.choice([0.82, 1.18, 0.5])) + 13.7
            except (TypeError, ValueError):
                val = -999.0
            return json.dumps(
                {
                    "value": round(val, 2),
                    "can_answer": True,
                    "explanation": "Simulated calculation error.",
                }
            )
        if task.answer_type in (AnswerType.SET, AnswerType.ORDERED_SET):
            return json.dumps(
                {
                    "value": ["__incorrect_item__"],
                    "can_answer": True,
                    "explanation": "Simulated wrong set.",
                }
            )
        return json.dumps(
            {
                "value": "__incorrect_text__",
                "can_answer": True,
                "explanation": "Simulated wrong text.",
            }
        )

    async def run(self, task: TaskPublic, ctx: RunContext) -> AgentResult:
        rng = np.random.default_rng(
            _stable_seed(ctx.seed, self.id, self.config.seed_offset, task.id, ctx.attempt)
        )
        # Tiny non-blocking yield to exercise async scheduler
        await asyncio.sleep(0)

        if (
            self.config.simulated_infra_error_rate > 0
            and float(rng.random()) < self.config.simulated_infra_error_rate
        ):
            raise TimeoutError(f"Simulated transient timeout for {self.id} on {task.id}")

        p_success = self._task_success_probability(task, ctx.seed)
        passed = float(rng.random()) < p_success

        in_tok = max(
            10,
            int(
                rng.normal(
                    self.config.simulated_input_tokens, self.config.simulated_input_tokens * 0.12
                )
            ),
        )
        out_tok = max(
            10,
            int(
                rng.normal(
                    self.config.simulated_output_tokens, self.config.simulated_output_tokens * 0.15
                )
            ),
        )
        latency = max(0.05, float(rng.normal(self.config.simulated_latency_s, 0.2)))
        steps = max(1, int(self.config.simulated_steps + (1 if not passed else 0)))

        final = self._format_pass(task) if passed else self._format_fail(task, rng)
        return AgentResult(
            final_answer=final,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_s=round(latency, 4),
            steps=steps,
            trace=[
                {
                    "event": "mock_roll",
                    "p_success": round(p_success, 4),
                    "passed": passed,
                    "steps": steps,
                }
            ],
        )
