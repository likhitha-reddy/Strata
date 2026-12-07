from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from typing import TypeVar

from anthropic import APIStatusError as AnthropicAPIStatusError
from openai import APIStatusError
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from app.adapters.llm.base import LLMProvider, LLMResponse, active_provider, open_chat_stream
from app.core.circuit_breaker import AsyncCircuitBreaker, CircuitBreakerOpenError
from app.core.logging_config import get_logger
from app.core.models import ChatCompletionRequest
from app.core.resilience import call_llm_resilient

logger = get_logger(__name__)
T = TypeVar("T")


class FallbackRouter(LLMProvider):
    """Retry each provider independently; never retry the entire failover chain."""

    handles_resilience = True

    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider | None = None,
        fallback_model: str | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.provider_name = primary.provider_name
        self._fallback_model = fallback_model
        self.primary_breaker = AsyncCircuitBreaker()
        self.fallback_breaker = AsyncCircuitBreaker()

    def validate_chat_request(self, request: ChatCompletionRequest) -> None:
        self.primary.validate_chat_request(request)

    async def _route(
        self, primary_call: Callable[[], Awaitable[T]], fallback_call: Callable[[], Awaitable[T]]
    ) -> T:
        try:
            result = await call_llm_resilient(primary_call, breaker=self.primary_breaker)
        except (CircuitBreakerOpenError, APIStatusError, AnthropicAPIStatusError) as exc:
            eligible = isinstance(exc, CircuitBreakerOpenError) or (
                exc.status_code == 429 or 500 <= exc.status_code <= 599
            )
            if not eligible or self.fallback is None:
                raise
            logger.warning(
                "llm_failover",
                primary=self.primary.provider_name,
                fallback=self.fallback.provider_name,
                reason=type(exc).__name__,
                status_code=getattr(exc, "status_code", None),
            )
            # Fallback errors propagate; there is no recursive routing or silent success.
            result = await call_llm_resilient(fallback_call, breaker=self.fallback_breaker)
            active_provider.set(self.fallback.provider_name)
            return result
        active_provider.set(self.primary.provider_name)
        return result

    async def generate(self, prompt: str) -> LLMResponse:
        async def fallback_call() -> LLMResponse:
            assert self.fallback is not None
            return await self.fallback.generate(prompt)

        return await self._route(lambda: self.primary.generate(prompt), fallback_call)

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletion:
        self.validate_chat_request(request)
        fallback_request = (
            request.model_copy(update={"model": self._fallback_model})
            if self._fallback_model is not None else request
        )

        async def fallback_call() -> ChatCompletion:
            assert self.fallback is not None
            self.fallback.validate_chat_request(fallback_request)
            return await self.fallback.chat(fallback_request)

        return await self._route(lambda: self.primary.chat(request), fallback_call)

    async def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        self.validate_chat_request(request)
        fallback_request = (
            request.model_copy(update={"model": self._fallback_model})
            if self._fallback_model is not None else request
        )

        async def fallback_call():
            assert self.fallback is not None
            self.fallback.validate_chat_request(fallback_request)
            return await open_chat_stream(lambda: self.fallback.stream(fallback_request))

        first, stream = await self._route(
            lambda: open_chat_stream(lambda: self.primary.stream(request)), fallback_call
        )
        # Once a chunk has been emitted, switching providers would splice different answers.
        async with aclosing(stream):
            yield first
            async for chunk in stream:
                yield chunk
