import asyncio
import hashlib
import json
import time
from collections.abc import AsyncGenerator

from openai.types.chat import ChatCompletion, ChatCompletionChunk

from app.adapters.llm.base import LLMProvider, LLMResponse
from app.core.chat_stream import replay_completion
from app.core.models import ChatCompletionRequest, make_chat_completion


class MockLLMProvider(LLMProvider):
    """Deterministic, zero-cost stand-in for a real LLM. Simulates realistic
    latency so cache-hit vs cache-miss behavior can be demoed without an API
    key or any spend, and results are reproducible for tests.

    `fail_times` optionally makes the first N calls raise a simulated
    transient error before succeeding -- set MOCK_LLM_FAIL_TIMES to watch
    the retry/circuit-breaker wrapping (app/core/resilience.py) kick in
    against this same zero-key provider, without needing a real outage."""

    provider_name = "mock"

    def __init__(self, latency_ms: int = 400, fail_times: int = 0) -> None:
        self._latency_ms = latency_ms
        self._fail_times = fail_times
        self._call_count = 0

    async def generate(self, prompt: str) -> LLMResponse:
        self._call_count += 1
        if self._call_count <= self._fail_times:
            raise ConnectionError(f"simulated transient mock-llm failure #{self._call_count}")

        start = time.perf_counter()
        await asyncio.sleep(self._latency_ms / 1000)
        prompt_digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
        text = f"[mock answer #{prompt_digest}] This is a simulated response to: {prompt.strip()}"
        elapsed_ms = (time.perf_counter() - start) * 1000
        return LLMResponse(
            text=text,
            model="mock-llm",
            input_tokens=len(prompt.split()),
            output_tokens=len(text.split()),
            latency_ms=elapsed_ms,
        )

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletion:
        response = await self.generate(
            json.dumps(request.model_dump(mode="json", exclude_unset=True), sort_keys=True)
        )
        completion = make_chat_completion(
            request.model, response.text, response.input_tokens or 0,
            (response.output_tokens or 0) * request.n,
        )
        completion.choices = [
            completion.choices[0].model_copy(update={"index": index}) for index in range(request.n)
        ]
        return completion

    async def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        completion = await self.chat(request)
        async for chunk in replay_completion(completion):
            yield chunk
