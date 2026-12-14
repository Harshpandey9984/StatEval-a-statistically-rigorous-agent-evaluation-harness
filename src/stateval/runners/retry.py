"""Exponential backoff with deterministic jitter for transient API/network errors."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx
import numpy as np

T = TypeVar("T")


def is_transient_error(exc: Exception) -> bool:
    """Classify timeouts, network/DNS errors, rate limits (429), and 5xx errors as transient."""
    if isinstance(
        exc,
        (TimeoutError, asyncio.TimeoutError, ConnectionError, OSError, httpx.TransportError),
    ):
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
        "getaddrinfo",
        "connecterror",
        "connection reset",
        "temporarily unavailable",
    )
    return any(m in name or m in msg for m in transient_markers)


def is_daily_quota_error(exc: Exception) -> bool:
    """Return True if a 429 indicates an exhausted daily quota (no point sleeping 60s)."""
    msg = str(exc).lower()
    if "per day" in msg or "perday" in msg:
        return True
    retry_after = getattr(exc, "retry_after_s", None)
    return isinstance(retry_after, (int, float)) and retry_after > 180.0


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
            if not is_transient_error(exc) or is_daily_quota_error(exc) or attempt >= max_retries:
                raise
            retry_after = getattr(exc, "retry_after_s", None)
            jitter = float(local_rng.uniform(0.0, 0.25 * (2**attempt)))
            if isinstance(retry_after, (int, float)) and retry_after > 0:
                delay = min(75.0, float(retry_after) + min(2.0, jitter))
            else:
                delay = base_delay_s * (2**attempt) + jitter
            attempt += 1
            await asyncio.sleep(delay)
