import time

from anthropic import AsyncAnthropic
from anthropic.types import Message
from openai.types.chat import ChatCompletion

from app.adapters.llm.base import LLMProvider, LLMResponse, UnsupportedChatRequest
from app.core.models import ChatCompletionRequest, make_chat_completion


class AnthropicLLMProvider(LLMProvider):
    provider_name = "anthropic"

    def __init__(self, api_key: str | None, model: str, max_tokens: int = 1024) -> None:
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic")
        self._client = AsyncAnthropic(api_key=api_key, max_retries=0)
        self._model = model
        self._max_tokens = max_tokens

    async def generate(self, prompt: str) -> LLMResponse:
        start = time.perf_counter()
        message = await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = (time.perf_counter() - start) * 1000
        text = "".join(block.text for block in message.content if block.type == "text")
        return LLMResponse(
            text=text,
            model=message.model,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            latency_ms=latency_ms,
        )

    def validate_chat_request(self, request: ChatCompletionRequest) -> None:
        if request.n != 1 or request.max_completion_tokens is not None:
            raise UnsupportedChatRequest(
                "Anthropic chat supports n=1 and max_tokens, not max_completion_tokens"
            )
        if "tools" in request.model_fields_set:
            raise UnsupportedChatRequest("Use LLM_PROVIDER=openai for OpenAI tool requests")
        unsupported = set(request.model_extra or {}) - {
            "max_tokens", "temperature", "top_p", "stop"
        }
        if unsupported:
            raise UnsupportedChatRequest(
                f"Anthropic chat does not support these options: {', '.join(sorted(unsupported))}"
            )
        for message in request.messages:
            if (
                message.role not in {"system", "user", "assistant"}
                or not isinstance(message.content, str)
                or message.model_extra
            ):
                raise UnsupportedChatRequest(
                    "Anthropic chat currently supports text system/user/assistant messages only"
                )
        if not any(message.role != "system" for message in request.messages):
            raise UnsupportedChatRequest("Anthropic chat requires a user or assistant message")

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletion:
        self.validate_chat_request(request)
        body = request.model_dump(mode="json", exclude_unset=True)
        messages = body.pop("messages")
        body.pop("stream", None)
        body.pop("n", None)
        body.pop("max_completion_tokens", None)
        body.setdefault("max_tokens", self._max_tokens)
        body["system"] = "\n\n".join(
            message["content"] for message in messages if message["role"] == "system"
        )
        body["messages"] = [message for message in messages if message["role"] != "system"]
        if "stop" in body:
            stop = body.pop("stop")
            if stop is not None:
                body["stop_sequences"] = [stop] if isinstance(stop, str) else stop
        message = await self._client.post("/v1/messages", body=body, cast_to=Message)
        text = "".join(block.text for block in message.content if block.type == "text")
        return make_chat_completion(
            message.model,
            text,
            message.usage.input_tokens,
            message.usage.output_tokens,
            "length" if message.stop_reason == "max_tokens" else "stop",
        )
