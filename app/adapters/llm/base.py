from abc import ABC, abstractmethod
from dataclasses import dataclass

from openai.types.chat import ChatCompletion

from app.core.models import ChatCompletionRequest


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
    @abstractmethod
    async def generate(self, prompt: str) -> LLMResponse: ...

    def validate_chat_request(self, request: ChatCompletionRequest) -> None:
        pass

    @abstractmethod
    async def chat(self, request: ChatCompletionRequest) -> ChatCompletion: ...
