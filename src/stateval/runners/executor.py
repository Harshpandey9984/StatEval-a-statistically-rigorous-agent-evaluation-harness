"""Async experiment executor with concurrency limit, interleaved schedule, resume, and budget guard."""

from __future__ import annotations

import asyncio
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from stateval.agents import Agent, RunContext
from stateval.cost import compute_cost_usd
from stateval.runners.budget import BudgetGuard
from stateval.runners.retry import is_daily_quota_error, is_transient_error, run_with_retry
from stateval.schemas import ExperimentConfig, RunRecord, Task
from stateval.store import JsonlStore
from stateval.verifiers import file_sha256, get_verifier


def current_git_sha() -> str:
    """Return short git HEAD commit SHA if inside a git repository."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
        sha = proc.stdout.strip()
        return sha if proc.returncode == 0 and sha else "unknown"
    except Exception:
        return "unknown"


@dataclass
class ExecutionSummary:
    experiment_id: str
    scheduled_runs: int
    skipped_resumed: int
    executed_runs: int
    infra_errors: int
    total_cost_usd: float
    stopped_by_budget: bool
    records_path: str


class ExperimentExecutor:
    """Run (agents x tasks x runs_per_task) asynchronously with resume and budget safety."""

    def __init__(
        self,
        config: ExperimentConfig,
        agents: list[Agent],
        tasks: list[Task],
        pricing: dict[str, dict[str, float]],
        *,
        store: JsonlStore | None = None,
    ) -> None:
        self.config = config
        self.agents = agents
        self.tasks = tasks
        self.pricing = pricing
        exp_dir = Path(config.output_dir) / config.experiment_id
        self.store = store or JsonlStore(exp_dir)
        self.budget_guard = BudgetGuard(budget_usd=config.budget_usd)
        self.code_commit = current_git_sha()

    def build_schedule(
        self, *, retry_infra: bool = False
    ) -> tuple[list[tuple[Task, Agent, int]], int]:
        """Build shuffled, interleaved (task, agent, attempt) work queue minus already-stored keys."""
        completed = self.store.completed_keys(retry_infra=retry_infra)
        work: list[tuple[Task, Agent, int]] = []
        skipped = 0

        for attempt in range(1, self.config.runs_per_task + 1):
            for task in self.tasks:
                for agent in self.agents:
                    if (task.id, agent.id, attempt) in completed:
                        skipped += 1
                    else:
                        work.append((task, agent, attempt))

        rng = np.random.default_rng(self.config.seed)
        if work:
            order = rng.permutation(len(work))
            work = [work[int(i)] for i in order]
        return work, skipped

    async def run_all(self, *, retry_infra: bool = False) -> ExecutionSummary:
        """Execute all pending runs concurrently up to concurrency & budget limits."""
        work, skipped = self.build_schedule(retry_infra=retry_infra)
        sem = asyncio.Semaphore(self.config.concurrency)
        rng = np.random.default_rng(self.config.seed + 1)

        executed = 0
        infra_errors = 0
        stopped_by_budget = False
        exhausted_models: set[str] = set()

        async def _execute_one(task: Task, agent: Agent, attempt: int) -> None:
            nonlocal executed, infra_errors, stopped_by_budget
            async with sem:
                if agent.model in exhausted_models:
                    return
                if not await self.budget_guard.can_proceed():
                    stopped_by_budget = True
                    return

                started_at = datetime.now(UTC)
                public_task = task.to_public()
                db_hash_before = file_sha256(task.database)
                ctx = RunContext(
                    experiment_id=self.config.experiment_id,
                    attempt=attempt,
                    seed=self.config.seed,
                    max_retries=self.config.max_retries,
                )

                try:
                    result = await run_with_retry(
                        lambda: asyncio.wait_for(
                            agent.run(public_task, ctx), timeout=float(task.timeout_s)
                        ),
                        max_retries=self.config.max_retries,
                        rng=rng,
                    )
                    db_hash_after = file_sha256(task.database)
                    if result.infra_error:
                        infra_errors += 1
                        record = RunRecord(
                            experiment_id=self.config.experiment_id,
                            task_id=task.id,
                            suite=task.suite,
                            split=task.split,
                            category=task.category,
                            difficulty=task.difficulty,
                            agent_id=agent.id,
                            model=agent.model,
                            params=agent.params,
                            prompt_hash=agent.prompt_hash,
                            attempt=attempt,
                            started_at=started_at,
                            latency_s=result.latency_s,
                            input_tokens=result.input_tokens,
                            output_tokens=result.output_tokens,
                            cost_usd=0.0,
                            steps=result.steps,
                            final_answer="",
                            passed=None,
                            verdict_reason="infra_error: excluded from accuracy",
                            error=result.error,
                            infra_error=True,
                            code_commit=self.code_commit,
                        )
                    else:
                        verifier = get_verifier(task)
                        verdict = verifier.verify(
                            task,
                            result,
                            db_hash_before=db_hash_before,
                            db_hash_after=db_hash_after,
                        )
                        cost = compute_cost_usd(
                            agent.model, result.input_tokens, result.output_tokens, self.pricing
                        )
                        await self.budget_guard.record_cost(cost)
                        record = RunRecord(
                            experiment_id=self.config.experiment_id,
                            task_id=task.id,
                            suite=task.suite,
                            split=task.split,
                            category=task.category,
                            difficulty=task.difficulty,
                            agent_id=agent.id,
                            model=agent.model,
                            params=agent.params,
                            prompt_hash=agent.prompt_hash,
                            attempt=attempt,
                            started_at=started_at,
                            latency_s=result.latency_s,
                            input_tokens=result.input_tokens,
                            output_tokens=result.output_tokens,
                            cost_usd=cost,
                            steps=result.steps,
                            final_answer=result.final_answer,
                            passed=verdict.passed,
                            verdict_reason=verdict.reason,
                            error=result.error,
                            infra_error=False,
                            code_commit=self.code_commit,
                        )
                        if self.config.save_traces and result.trace:
                            record.trace_path = self.store.write_trace(record.run_id, result.trace)

                except Exception as exc:
                    status_code = getattr(exc, "status_code", None)
                    msg_lower = str(exc).lower()
                    if status_code in (401, 403, 404) or (
                        status_code == 400
                        and ("api key not valid" in msg_lower or "api_key_invalid" in msg_lower)
                    ):
                        raise RuntimeError(
                            f"Fatal API configuration error for agent={agent.id} model={agent.model}: {exc}"
                        ) from exc
                    if is_daily_quota_error(exc):
                        exhausted_models.add(agent.model)
                    is_infra = is_transient_error(exc)
                    if is_infra:
                        infra_errors += 1
                    record = RunRecord(
                        experiment_id=self.config.experiment_id,
                        task_id=task.id,
                        suite=task.suite,
                        split=task.split,
                        category=task.category,
                        difficulty=task.difficulty,
                        agent_id=agent.id,
                        model=agent.model,
                        params=agent.params,
                        prompt_hash=agent.prompt_hash,
                        attempt=attempt,
                        started_at=started_at,
                        passed=None if is_infra else False,
                        verdict_reason="infra_error: excluded"
                        if is_infra
                        else f"execution_error: {exc}",
                        error=f"{type(exc).__name__}: {exc}",
                        infra_error=is_infra,
                        code_commit=self.code_commit,
                    )

                self.store.append(record)
                executed += 1

        await asyncio.gather(*(_execute_one(t, a, att) for t, a, att in work))

        return ExecutionSummary(
            experiment_id=self.config.experiment_id,
            scheduled_runs=len(work),
            skipped_resumed=skipped,
            executed_runs=executed,
            infra_errors=infra_errors,
            total_cost_usd=round(self.budget_guard.spent_usd, 6),
            stopped_by_budget=stopped_by_budget,
            records_path=str(self.store.records_path),
        )
