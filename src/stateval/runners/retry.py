"""Exponential backoff with deterministic jitter for transient API/network errors."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

import numpy as np

T = TypeVar("T")


def is_transient_error(exc: Exception) -> bool:
    """Classify timeouts, rate limits (429), and 5xx server errors as transient."""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and (status_code == 429 or status_code >= 500):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    transient_markers = (
        "ratelimit",
        "rate_limit",
        "429",
        "timeout",
        "502",
        "503",
        "504",
        "overloaded",
    )
    return any(m in name or m in msg for m in transient_markers)


async def run_with_retry(
    fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay_s: float = 0.5,
    rng: np.random.Generator | None = None,
) -> T:
    """Execute an async callable with exponential backoff + jitter on transient errors."""
    local_rng = rng or np.random.default_rng()
    attempt = 0
    while True:
        try:
            return await fn()
        except Exception as exc:
            if not is_transient_error(exc) or attempt >= max_retries:
                raise
            retry_after = getattr(exc, "retry_after_s", None)
            jitter = float(local_rng.uniform(0.0, 0.25 * (2**attempt)))
            if isinstance(retry_after, (int, float)) and retry_after > 0:
                delay = min(75.0, float(retry_after) + min(2.0, jitter))
            else:
                delay = base_delay_s * (2**attempt) + jitter
            attempt += 1
            await asyncio.sleep(delay)
