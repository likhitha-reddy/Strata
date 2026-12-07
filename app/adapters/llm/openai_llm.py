import time
from collections.abc import AsyncGenerator

from openai import AsyncOpenAI, AsyncStream
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from app.adapters.llm.base import LLMProvider, LLMResponse
from app.core.models import ChatCompletionRequest


class OpenAILLMProvider(LLMProvider):
    """Also works against any OpenAI-compatible gateway (OpenRouter, Azure
    OpenAI, local vLLM, etc.) by setting `base_url` -- e.g. OpenRouter is
    `https://openrouter.ai/api/v1` with an OpenRouter API key and a
    provider-prefixed model id like `anthropic/claude-3.5-sonnet`.

    Uses `max_tokens` rather than the newer `max_completion_tokens`: it's
    the field virtually every OpenAI-compatible gateway supports, whereas
    `max_completion_tokens` is a real-OpenAI-only addition for reasoning
    models (o1/o3) that most proxies don't recognize yet.
    """

    provider_name = "openai"

    def __init__(
        self,
        api_key: str | None,
        model: str,
        base_url: str | None = None,
        max_tokens: int = 1024,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url or None, max_retries=0)
        self._model = model
        self._max_tokens = max_tokens

    async def generate(self, prompt: str) -> LLMResponse:
        start = time.perf_counter()
        completion = await self._client.chat.completions.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = (time.perf_counter() - start) * 1000
        text = completion.choices[0].message.content or ""
        usage = completion.usage
        return LLMResponse(
            text=text,
            model=completion.model,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
            latency_ms=latency_ms,
        )

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletion:
        # Raw SDK transport preserves standard options and tool messages without
        # narrowing them to a text-only prompt or discarding upstream choices.
        return await self._client.post(
            "/chat/completions",
            body=request.model_dump(mode="json", exclude_unset=True),
            cast_to=ChatCompletion,
        )

    async def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        body = request.model_dump(mode="json", exclude_unset=True)
        body["stream"] = True
        body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}
        stream = await self._client.post(
            "/chat/completions", body=body, cast_to=ChatCompletionChunk,
            stream=True, stream_cls=AsyncStream[ChatCompletionChunk],
        )
        async with stream:
            async for chunk in stream:
                yield chunk
