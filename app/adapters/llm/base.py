from abc import ABC, abstractmethod
from contextvars import ContextVar
from dataclasses import dataclass

from openai.types.chat import ChatCompletion

from app.core.models import ChatCompletionRequest
from app.core.resilience import call_llm_resilient

active_provider: ContextVar[str] = ContextVar("strata_provider", default="unknown")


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
