"""Resilience wrapping for external provider calls (LLM, embeddings).

tenacity retries transient failures *within* a call (a handful of quick
attempts with backoff); the circuit breaker tracks failures *across* calls
and, once a provider looks sustainedly down, opens and fails fast instead
of continuing to hammer it. Two mechanisms, two distinct jobs.
"""

from collections.abc import Awaitable, Callable
from typing import TypeVar

from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.circuit_breaker import AsyncCircuitBreaker

T = TypeVar("T")

llm_breaker = AsyncCircuitBreaker(fail_max=5, reset_timeout=30.0)
embedding_breaker = AsyncCircuitBreaker(fail_max=5, reset_timeout=30.0)

_with_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.2, min=0.2, max=2),
    reraise=True,
)


@_with_retry
async def _retrying_call(
    func: Callable[..., Awaitable[T]], *args: object, **kwargs: object
) -> T:
    return await func(*args, **kwargs)


async def call_llm_resilient(
    func: Callable[..., Awaitable[T]],
    *args: object,
    breaker: AsyncCircuitBreaker | None = None,
    **kwargs: object,
) -> T:
    return await (breaker or llm_breaker).call(_retrying_call, func, *args, **kwargs)


async def call_embedding_resilient(
    func: Callable[..., Awaitable[T]], *args: object, **kwargs: object
) -> T:
    return await embedding_breaker.call(_retrying_call, func, *args, **kwargs)
