"""Reusable async decorators: retry with exponential backoff + jitter, and latency timing."""

from __future__ import annotations

import asyncio
import functools
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import ParamSpec, TypeVar

from app.core.metrics import MetricsRegistry

P = ParamSpec("P")
R = TypeVar("R")

logger = logging.getLogger(__name__)


def retry_async(
    *,
    attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Retry an async callable on transient errors.

    Delay doubles each attempt (capped at ``max_delay``) and is multiplied by a random
    factor in [0.5, 1.0) so that many clients retrying at once don't stampede the provider.
    """
    if attempts < 1:
        raise ValueError("attempts must be >= 1")

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except retry_on as exc:
                    if attempt == attempts:
                        logger.error(
                            "giving up after retries",
                            extra={"func": fn.__qualname__, "attempts": attempts},
                        )
                        raise
                    delay = min(max_delay, base_delay * 2 ** (attempt - 1))
                    delay *= 0.5 + random.random() / 2
                    logger.warning(
                        "transient failure, retrying",
                        extra={
                            "func": fn.__qualname__,
                            "attempt": attempt,
                            "delay_s": round(delay, 3),
                            "error": repr(exc),
                        },
                    )
                    await asyncio.sleep(delay)
            raise AssertionError("unreachable")  # pragma: no cover

        return wrapper

    return decorator


def timed(
    metrics: MetricsRegistry, name: str
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Record the wall-clock latency of an async callable, success or failure."""

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = time.perf_counter()
            try:
                return await fn(*args, **kwargs)
            finally:
                metrics.observe_ms(name, (time.perf_counter() - start) * 1000)

        return wrapper

    return decorator
