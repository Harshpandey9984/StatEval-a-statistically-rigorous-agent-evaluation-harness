"""Cost budget guard and dry-run cost estimator."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field


@dataclass
class BudgetGuard:
    """Async-safe budget cap tracker that halts new runs once budget_usd is reached."""

    budget_usd: float
    spent_usd: float = 0.0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    async def can_proceed(self) -> bool:
        if self.budget_usd <= 0:
            return True
        async with self._lock:
            return self.spent_usd < self.budget_usd

    async def record_cost(self, cost_usd: float) -> float:
        async with self._lock:
            self.spent_usd += max(0.0, float(cost_usd))
            return self.spent_usd

    async def budget_exhausted(self) -> bool:
        if self.budget_usd <= 0:
            return False
        async with self._lock:
            return self.spent_usd >= self.budget_usd


def estimate_run_cost_usd(
    total_runs: int,
    avg_input_tokens: float,
    avg_output_tokens: float,
    input_per_1m_usd: float,
    output_per_1m_usd: float,
    safety_margin: float = 1.30,
) -> float:
    """Estimate total experiment cost with safety margin (default +30%)."""
    raw = total_runs * (
        (avg_input_tokens / 1_000_000.0) * input_per_1m_usd
        + (avg_output_tokens / 1_000_000.0) * output_per_1m_usd
    )
    return round(raw * safety_margin, 4)
