from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass

from openai.types.chat import ChatCompletion, ChatCompletionChunk

from app.core.chat_stream import IncompleteStreamError
from app.core.models import ChatCompletionRequest
from app.core.resilience import call_llm_resilient

active_provider: ContextVar[str] = ContextVar("strata_provider", default="unknown")


async def open_chat_stream(
    factory: Callable[[], AsyncGenerator[ChatCompletionChunk, None]],
) -> tuple[ChatCompletionChunk, AsyncGenerator[ChatCompletionChunk, None]]:
    stream = factory()
    opened = False
    try:
        first = await anext(stream, None)
        if first is None:
            raise IncompleteStreamError("Upstream returned an empty stream")
        opened = True
        return first, stream
    finally:
        if not opened:
            await stream.aclose()


class UnsupportedChatRequest(ValueError):
    """The configured provider cannot represent this chat request."""


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float


class LLMProvider(ABC):
    provider_name: str = "unknown"
    handles_resilience: bool = False

    @abstractmethod
    async def generate(self, prompt: str) -> LLMResponse: ...

    def validate_chat_request(self, request: ChatCompletionRequest) -> None:
        pass

    @abstractmethod
    async def chat(self, request: ChatCompletionRequest) -> ChatCompletion: ...

    async def generate_resilient(self, prompt: str) -> LLMResponse:
        if self.handles_resilience:
            return await self.generate(prompt)
        return await call_llm_resilient(self.generate, prompt)

    async def chat_resilient(self, request: ChatCompletionRequest) -> ChatCompletion:
        if self.handles_resilience:
            return await self.chat(request)
        return await call_llm_resilient(self.chat, request)

    def stream(self, request: ChatCompletionRequest) -> AsyncGenerator[ChatCompletionChunk, None]:
        raise UnsupportedChatRequest("This provider does not support streaming")

    async def stream_resilient(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        if self.handles_resilience:
            async with aclosing(self.stream(request)) as stream:
                async for chunk in stream:
                    yield chunk
            return

        async def open_stream():
            return await open_chat_stream(lambda: self.stream(request))

        first, stream = await call_llm_resilient(open_stream)
        async with aclosing(stream):
            yield first
            async for chunk in stream:
                yield chunk
