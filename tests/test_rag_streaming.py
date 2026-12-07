import asyncio
import hashlib
import importlib
import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from anthropic import AsyncAnthropic
from fakeredis.aioredis import FakeRedis
from fastapi import FastAPI
from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from openai.types.chat import ChatCompletion
from tenacity import wait_none

from app.adapters.embeddings.base import EmbeddingProvider
from app.adapters.llm.anthropic_llm import AnthropicLLMProvider
from app.adapters.llm.fallback_router import FallbackRouter
from app.adapters.llm.mock_llm import MockLLMProvider
from app.adapters.llm.openai_llm import OpenAILLMProvider
from app.adapters.vector_store.base import VectorMatch, VectorStoreAdapter
from app.api import routes_query
from app.config import Settings, get_settings
from app.core import resilience
from app.core.chat_stream import StreamAccumulator, make_chunk, replay_completion
from app.core.gateway_headers import GatewayHeadersMiddleware
from app.core.logging_config import RequestIDMiddleware
from app.core.models import ChatCompletionRequest, RagIngestRequest, make_chat_completion
from app.deps import get_cache_orchestrator
from app.services.cache_orchestrator import CacheOrchestrator
from app.services.coalescer import Coalescer
from app.services.rate_limiter import RateLimiter
from app.services.stats_service import StatsService


class MemoryVectors(VectorStoreAdapter):
    def __init__(self):
        self.entries = {}
        self.queries = []

    async def ensure_ready(self, dimension):
        return None

    async def upsert(self, id, embedding, metadata, namespace=None):
        self.entries.setdefault(namespace, {})[id] = (embedding, metadata)

    async def query(self, embedding, top_k=3, namespace=None):
        self.queries.append((embedding, top_k, namespace))
        return [
            VectorMatch(id, 0.99, metadata)
            for id, (_, metadata) in list(self.entries.get(namespace, {}).items())[:top_k]
        ]

    async def delete_batch(self, ids, namespace=None):
        for id in ids:
            self.entries.get(namespace, {}).pop(id, None)

    async def delete_older_than(self, cutoff):
        return 0

    async def health_check(self):
        return True


class StreamingProvider(MockLLMProvider):
    provider_name = "openai"

    def __init__(self):
        super().__init__(latency_ms=0)
        self.requests = []
        self.stream_calls = 0
        self.chat_calls = 0
        self.gate = None
        self.closed = False
        self.fail_before = False
        self.fail_after = False

    async def chat(self, request):
        self.chat_calls += 1
        self.requests.append(request)
        return make_chat_completion(request.model, "Hello world", 2, 3)

    async def stream(self, request):
        self.stream_calls += 1
        self.requests.append(request)
        if self.fail_before:
            response = httpx.Response(429, request=httpx.Request("POST", "https://primary.test/v1"))
            raise APIStatusError("rate limited", response=response, body={})
        completion = make_chat_completion(request.model, "Hello world", 2, 3)
        try:
            yield make_chunk(completion.id, completion.model, completion.created, [{
                "index": 0, "delta": {"role": "assistant"}, "finish_reason": None,
            }])
            yield make_chunk(completion.id, completion.model, completion.created, [{
                "index": 0, "delta": {"content": "Hello "}, "finish_reason": None,
            }])
            if self.gate is not None:
                await self.gate.wait()
            if self.fail_after:
                raise APIConnectionError(request=httpx.Request("POST", "https://primary.test/v1"))
            yield make_chunk(completion.id, completion.model, completion.created, [{
                "index": 0, "delta": {"content": "world"}, "finish_reason": "stop",
            }])
            yield make_chunk(
                completion.id, completion.model, completion.created, [], completion.usage
            )
        finally:
            self.closed = True


@pytest.fixture
async def gateway():
    redis = FakeRedis(decode_responses=True)
    vectors = MemoryVectors()
    embedder = Mock(spec=EmbeddingProvider)
    embedder.embed_text = AsyncMock(return_value=[1.0, 0.0])
    provider = StreamingProvider()
    router = FallbackRouter(provider)
    settings = Settings(
        _env_file=None, rate_limit_requests_per_minute=100,
        rate_limit_tokens_per_minute=100000, rate_limit_default_max_tokens=32,
        tenant_api_key_hashes={
            hashlib.sha256(b"rag-test-key-a").hexdigest(): "a",
            hashlib.sha256(b"rag-test-key-b").hexdigest(): "b",
        },
    )
    orchestrator = CacheOrchestrator(
        redis, vectors, embedder, router, StatsService(redis),
        Coalescer(redis, 20000, 1, 1.0), 0.85, 60, 120,
    )
    app = FastAPI()
    app.include_router(routes_query.router)
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(GatewayHeadersMiddleware)
    app.state.rate_limiter = RateLimiter(redis, 100, 100000)
    app.dependency_overrides[get_cache_orchestrator] = lambda: orchestrator
    app.dependency_overrides[get_settings] = lambda: settings
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://strata.test"
    ) as client:
        yield client, app, orchestrator, provider, vectors, embedder, redis
    await orchestrator.aclose()
    await redis.aclose()


def chat_body(prompt="hello", stream=False, **extra):
    return {
        "model": "test-model", "messages": [{"role": "user", "content": prompt}],
        "stream": stream, **extra,
    }


def events(response):
    return [
        json.loads(line[6:]) if line[6:] != "[DONE]" else "[DONE]"
        for line in response.text.splitlines() if line.startswith("data: ")
    ]


def text_from_events(parts):
    return "".join(
        choice.get("delta", {}).get("content", "")
        for event in parts if isinstance(event, dict) and "choices" in event
        for choice in event["choices"]
    )


async def test_rag_ingest_top_three_injection_and_fresh_cache_scope(gateway):
    client, _, _, provider, vectors, embedder, _ = gateway
    ingest = await client.post("/v1/rag/ingest", json={
        "collection": "manual", "chunks": ["Fact one", "Fact two", "Fact three", "Fact four"],
    })
    assert ingest.status_code == 201
    assert ingest.json()["ingested"] == 4
    assert len(set(ingest.json()["ids"])) == 4
    headers = {"X-Strata-Collection": "manual"}
    first = await client.post("/v1/chat/completions", json=chat_body(), headers=headers)
    assert first.status_code == 200
    assert first.headers["X-Strata-Cache-Status"] == "MISS"
    assert float(first.headers["X-Strata-Latency-Ms"]) >= 0
    forwarded = provider.requests[0]
    assert forwarded.messages[0].role == "system"
    assert all(f"Fact {word}" in forwarded.messages[0].content for word in ["one", "two", "three"])
    assert "Fact four" not in forwarded.messages[0].content
    assert forwarded.messages[-1].content == "hello"
    assert any(top_k == 3 and namespace is not None for _, top_k, namespace in vectors.queries)
    assert embedder.embed_text.await_count == 6  # Four documents, retrieval, semantic lookup.
    assert (await client.post(
        "/v1/chat/completions", json=chat_body(), headers=headers
    )).headers["X-Strata-Cache-Status"] == "L1-HIT"
    await client.post("/v1/rag/ingest", json={"collection": "manual", "chunks": ["New fact"]})
    third = await client.post("/v1/chat/completions", json=chat_body(), headers=headers)
    assert third.headers["X-Strata-Cache-Status"] == "MISS"
    assert provider.chat_calls == 2


async def test_rag_tenant_isolation_and_existing_system_prompt(gateway):
    client, _, _, provider, _, _, _ = gateway
    auth = {"Authorization": "Bearer rag-test-key-a"}
    assert (await client.post(
        "/v1/rag/ingest", json={"collection": "private", "chunks": ["Private fact"]}, headers=auth
    )).status_code == 201
    for key in [None, "rag-test-key-b"]:
        headers = {"X-Strata-Collection": "private"}
        if key is not None:
            headers["Authorization"] = f"Bearer {key}"
        assert (await client.post(
            "/v1/chat/completions", json=chat_body(), headers=headers
        )).status_code == 404
    body = chat_body(messages=[
        {"role": "system", "content": "Keep the original instruction"},
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "user", "content": "Latest question"},
    ])
    response = await client.post(
        "/v1/chat/completions", json=body, headers={**auth, "X-Strata-Collection": "private"}
    )
    assert response.status_code == 200
    assert provider.requests[-1].messages[0].content.startswith("Keep the original instruction")
    assert "Private fact" in provider.requests[-1].messages[0].content


async def test_rag_extra_tpm_is_reserved_before_llm(gateway):
    client, app, orchestrator, provider, _, _, redis = gateway
    await orchestrator.ingest_rag(RagIngestRequest(collection="large", chunks=["x" * 1000]))
    app.state.rate_limiter = RateLimiter(redis, 100, 300)
    response = await client.post(
        "/v1/chat/completions", json=chat_body(), headers={"X-Strata-Collection": "large"}
    )
    assert response.status_code == 429
    assert "Retry-After" in response.headers
    assert response.headers["X-Strata-Cache-Status"] == "MISS"
    assert provider.chat_calls == 0


async def test_rag_agentic_bypass_does_not_skip_document_retrieval(gateway):
    client, _, _, _, vectors, _, _ = gateway
    await client.post("/v1/rag/ingest", json={"collection": "manual", "chunks": ["Fact"]})
    response = await client.post(
        "/v1/chat/completions", json=chat_body(stream=True, tools=[]),
        headers={"X-Strata-Collection": "manual"},
    )
    assert response.status_code == 200
    assert text_from_events(events(response)) == "Hello world"
    assert len(vectors.queries) == 1
    assert vectors.queries[0][1] == 3 and vectors.queries[0][2] is not None
    assert not vectors.entries.get(None)


async def test_sse_miss_persists_both_layers_and_shares_l1_with_json(gateway):
    client, _, orchestrator, provider, vectors, _, redis = gateway
    response = await client.post("/v1/chat/completions", json=chat_body(
        stream=True, stream_options={"include_usage": True},
    ))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["X-Strata-Cache-Status"] == "MISS"
    assert response.headers["X-Strata-Provider"] == "openai"
    parts = events(response)
    assert parts[-1] == "[DONE]"
    assert text_from_events(parts) == "Hello world"
    assert parts[-2]["usage"]["total_tokens"] == 5
    assert await redis.keys("cache:exact:*")
    assert vectors.entries[None]
    assert not orchestrator._cache_write_tasks
    cached = await client.post("/v1/chat/completions", json=chat_body())
    assert cached.headers["X-Strata-Cache-Status"] == "L1-HIT"
    assert cached.json()["choices"][0]["message"]["content"] == "Hello world"
    again = await client.post("/v1/chat/completions", json=chat_body(stream=True))
    assert again.headers["X-Strata-Cache-Status"] == "L1-HIT"
    assert text_from_events(events(again)) == "Hello world"
    assert not any("usage" in part for part in events(again) if isinstance(part, dict))
    assert provider.stream_calls == 1
    assert provider.chat_calls == 0


async def test_sse_semantic_hit_promotes_and_replays_without_upstream(gateway):
    client, _, _, provider, _, _, _ = gateway
    await client.post("/v1/chat/completions", json=chat_body("Original question"))
    response = await client.post("/v1/chat/completions", json=chat_body("Paraphrase", stream=True))
    assert response.headers["X-Strata-Cache-Status"] == "L2-HIT"
    assert text_from_events(events(response)) == "Hello world"
    assert provider.chat_calls == 1
    assert provider.stream_calls == 0


async def test_partial_stream_error_is_not_cached_or_spliced_with_fallback(gateway):
    client, _, orchestrator, provider, vectors, _, redis = gateway
    backup = MockLLMProvider(latency_ms=0)
    orchestrator._llm.fallback = backup
    provider.fail_after = True
    response = await client.post("/v1/chat/completions", json=chat_body(stream=True))
    parts = events(response)
    assert text_from_events(parts) == "Hello "
    assert any("error" in part for part in parts if isinstance(part, dict))
    assert not await redis.keys("cache:exact:*")
    assert not await redis.keys("coalesce:*")
    assert not vectors.entries.get(None)
    assert provider.closed
    assert backup._call_count == 0


async def test_stream_open_failover_happens_before_response_headers(gateway, monkeypatch):
    client, _, orchestrator, provider, _, _, _ = gateway
    monkeypatch.setattr(resilience._retrying_call.retry, "wait", wait_none())
    provider.fail_before = True
    orchestrator._llm.fallback = MockLLMProvider(latency_ms=0)
    response = await client.post("/v1/chat/completions", json=chat_body(stream=True, tools=[]))
    assert response.status_code == 200
    assert response.headers["X-Strata-Provider"] == "mock"
    assert "[mock answer" in text_from_events(events(response))
    assert provider.stream_calls == 3


async def test_real_time_streaming_and_disconnect_cleanup(gateway):
    _, app, _, provider, vectors, _, redis = gateway
    provider.gate = asyncio.Event()
    disconnected = asyncio.Event()
    sent = asyncio.Queue()
    encoded = json.dumps(chat_body(stream=True)).encode()
    body_sent = False
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.0"},
        "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": "/v1/chat/completions", "root_path": "", "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "server": ("strata.test", 80), "client": ("192.0.2.1", 1234),
    }

    async def receive():
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": encoded, "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        await sent.put(message)

    task = asyncio.create_task(app(scope, receive, send))
    try:
        start = await asyncio.wait_for(sent.get(), timeout=1)
        assert start["type"] == "http.response.start"
        role = await asyncio.wait_for(sent.get(), timeout=1)
        first_text = await asyncio.wait_for(sent.get(), timeout=1)
        assert b"assistant" in role["body"]
        assert b"Hello " in first_text["body"]
        assert not provider.gate.is_set()  # The upstream has not produced its remaining answer.
        assert not await redis.keys("cache:exact:*")
        disconnected.set()
        await asyncio.wait_for(task, timeout=2)
        assert provider.closed
        assert not await redis.keys("coalesce:*")
        assert not vectors.entries.get(None)
        quota = await redis.hgetall(next(iter(await redis.keys("ratelimit:bucket:*"))))
        assert not any(key.startswith("reservation:") for key in quota)
    finally:
        provider.gate.set()
        disconnected.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_sse_quota_settles_actual_usage_and_error_headers(gateway):
    client, _, _, _, _, _, redis = gateway
    response = await client.post("/v1/chat/completions", json=chat_body(stream=True, tools=[]))
    assert response.status_code == 200
    quota = await redis.hgetall(next(iter(await redis.keys("ratelimit:bucket:*"))))
    assert float(quota["tokens"]) >= 100000 - 5
    assert not any(key.startswith("reservation:") for key in quota)
    unauthorized = await client.post(
        "/v1/chat/completions", json=chat_body(), headers={"Authorization": "Bearer unknown"}
    )
    assert unauthorized.status_code == 401
    assert unauthorized.headers["X-Strata-Cache-Status"] == "MISS"
    assert float(unauthorized.headers["X-Strata-Latency-Ms"]) >= 0


async def test_ingest_failure_rolls_back_new_document_ids(gateway):
    _, _, orchestrator, _, vectors, _, redis = gateway
    original = vectors.upsert
    calls = 0

    async def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ConnectionError("vector store unavailable")
        await original(*args, **kwargs)

    vectors.upsert = fail_second
    with pytest.raises(ConnectionError):
        await orchestrator.ingest_rag(RagIngestRequest(collection="failed", chunks=["One", "Two"]))
    assert not any(vectors.entries.values())
    assert not await redis.keys("rag:*:revision")


@pytest.mark.parametrize("body", [
    {"collection": "invalid/name", "chunks": ["Text"]},
    {"collection": "manual", "chunks": ["   "]},
    {"collection": "manual", "chunks": []},
])
async def test_invalid_ingestion_is_rejected_before_embedding(gateway, body):
    client, _, _, _, _, embedder, _ = gateway
    assert (await client.post("/v1/rag/ingest", json=body)).status_code == 422
    embedder.embed_text.assert_not_awaited()


async def test_unfinished_choices_do_not_poison_cache(gateway):
    client, _, _, provider, _, _, redis = gateway

    async def incomplete(request):
        yield make_chunk("chatcmpl-partial", request.model, 1, [{
            "index": 0, "delta": {"content": "unfinished"}, "finish_reason": None,
        }])

    provider.stream = incomplete
    response = await client.post("/v1/chat/completions", json=chat_body(stream=True))
    assert text_from_events(events(response)) == "unfinished"
    assert any(
        event.get("error", {}).get("code") == "IncompleteStreamError"
        for event in events(response) if isinstance(event, dict)
    )
    assert not await redis.keys("cache:exact:*")


async def test_streamed_multiple_choices_are_preserved_in_json_cache(gateway):
    client, _, _, provider, _, _, _ = gateway
    completion = make_chat_completion("test-model", "First answer", 3, 6)
    second = completion.choices[0].model_copy(deep=True, update={"index": 1})
    second.message.content = "Second answer"
    completion.choices.append(second)

    def source(request):
        return replay_completion(completion, delay_seconds=0)

    provider.stream = source
    response = await client.post("/v1/chat/completions", json=chat_body(stream=True, n=2))
    assert response.status_code == 200
    cached = await client.post("/v1/chat/completions", json=chat_body(n=2))
    assert cached.headers["X-Strata-Cache-Status"] == "L1-HIT"
    assert [choice["message"]["content"] for choice in cached.json()["choices"]] == [
        "First answer", "Second answer"
    ]


async def test_logprobs_and_provider_metadata_survive_stream_cache(gateway):
    client, _, _, provider, _, _, _ = gateway

    async def source(request):
        chunk = make_chunk("chatcmpl-logprobs", request.model, 1, [{
            "index": 0, "delta": {"content": "Hello"}, "finish_reason": "stop",
            "logprobs": {"content": [{
                "token": "Hello", "bytes": [72, 101, 108, 108, 111],
                "logprob": -0.1, "top_logprobs": [],
            }]},
        }])
        chunk.system_fingerprint = "fp_test"
        chunk.service_tier = "default"
        yield chunk

    provider.stream = source
    await client.post("/v1/chat/completions", json=chat_body(stream=True, logprobs=True))
    cached = await client.post("/v1/chat/completions", json=chat_body(logprobs=True))
    assert cached.headers["X-Strata-Cache-Status"] == "L1-HIT"
    assert cached.json()["choices"][0]["logprobs"]["content"][0]["token"] == "Hello"
    assert cached.json()["system_fingerprint"] == "fp_test"
    replay = await client.post("/v1/chat/completions", json=chat_body(stream=True, logprobs=True))
    assert any(
        choice.get("logprobs", {}).get("content")
        for event in events(replay) if isinstance(event, dict)
        for choice in event.get("choices", [])
    )


async def test_invalid_stored_document_is_not_silently_injected(gateway):
    client, _, _, provider, vectors, _, _ = gateway
    ingested = await client.post("/v1/rag/ingest", json={
        "collection": "manual", "chunks": ["Valid text"],
    })
    namespace = next(iter(vectors.entries))
    vectors.entries[namespace][ingested.json()["ids"][0]][1]["text"] = 42
    response = await client.post(
        "/v1/chat/completions", json=chat_body(), headers={"X-Strata-Collection": "manual"}
    )
    assert response.status_code == 502
    assert provider.chat_calls == 0


async def test_vendor_stream_extensions_are_forwarded_without_lossy_caching(gateway, monkeypatch):
    client, _, _, provider, _, _, redis = gateway
    logger = Mock()
    monkeypatch.setattr("app.services.cache_orchestrator.logger", logger)

    async def source(request):
        yield make_chunk("chatcmpl-vendor", request.model, 1, [{
            "index": 0, "delta": {"content": "Hello", "reasoning_content": "Vendor reasoning"},
            "finish_reason": "stop",
        }])

    provider.stream = source
    response = await client.post("/v1/chat/completions", json=chat_body(stream=True))
    assert any(
        choice["delta"].get("reasoning_content") == "Vendor reasoning"
        for event in events(response) if isinstance(event, dict)
        for choice in event.get("choices", [])
    )
    assert not await redis.keys("cache:exact:*")
    assert not await redis.keys("cache:valid:*")
    logger.warning.assert_called_once()
    assert logger.warning.call_args.kwargs["unsupported_fields"] == ["delta.reasoning_content"]


async def test_unhandled_server_error_also_has_gateway_headers(gateway):
    from app.main import app as production_app

    _, test_app, _, _, _, embedder, _ = gateway
    original_overrides = dict(production_app.dependency_overrides)
    had_limiter = hasattr(production_app.state, "rate_limiter")
    original_limiter = getattr(production_app.state, "rate_limiter", None)
    production_app.dependency_overrides.update(test_app.dependency_overrides)
    production_app.state.rate_limiter = test_app.state.rate_limiter
    embedder.embed_text.side_effect = RuntimeError("internal failure must not be exposed")
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=production_app, raise_app_exceptions=False),
            base_url="http://strata.test",
        ) as client:
            response = await client.post("/v1/chat/completions", json=chat_body())
        assert response.status_code == 500
        assert response.headers["X-Strata-Cache-Status"] == "MISS"
        assert float(response.headers["X-Strata-Latency-Ms"]) >= 0
        assert "internal failure" not in response.text
    finally:
        production_app.dependency_overrides.clear()
        production_app.dependency_overrides.update(original_overrides)
        if had_limiter:
            production_app.state.rate_limiter = original_limiter
        else:
            del production_app.state.rate_limiter


async def test_background_write_does_not_block_tokens_and_shutdown_drains_it(gateway):
    _, _, orchestrator, _, vectors, _, redis = gateway
    started = asyncio.Event()
    finish_write = asyncio.Event()
    original = vectors.upsert
    received = []

    async def delayed_write(*args, **kwargs):
        started.set()
        await finish_write.wait()
        await original(*args, **kwargs)

    vectors.upsert = delayed_write
    stream = await orchestrator.stream_chat_completion(
        ChatCompletionRequest.model_validate(chat_body(stream=True))
    )

    async def consume():
        async for chunk in stream.chunks:
            received.append(chunk)

    consumer = asyncio.create_task(consume())
    shutdown = None
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        assert "".join(
            choice.delta.content or "" for chunk in received for choice in chunk.choices
        ) == "Hello world"
        assert orchestrator._cache_write_tasks
        shutdown = asyncio.create_task(orchestrator.aclose())
        await asyncio.sleep(0)
        assert not shutdown.done()
        finish_write.set()
        await asyncio.wait_for(asyncio.gather(consumer, shutdown), timeout=2)
        assert await redis.keys("cache:exact:*")
        assert await redis.keys("cache:valid:*")
        assert not orchestrator._cache_write_tasks
    finally:
        finish_write.set()
        await stream.aclose()
        await asyncio.gather(
            *([consumer, shutdown] if shutdown is not None else [consumer]), return_exceptions=True
        )


class SseBytes(httpx.AsyncByteStream):
    def __init__(self, data):
        self.data = data
        self.closed = False

    async def __aiter__(self):
        for item in self.data:
            yield f"data: {json.dumps(item)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def aclose(self):
        self.closed = True


async def test_openai_sdk_stream_preserves_fragmented_tools_and_usage():
    expected = make_chat_completion("tool-model", "", 3, 4).model_dump(mode="json")
    expected["choices"][0]["message"]["content"] = None
    expected["choices"][0]["message"]["tool_calls"] = [{
        "id": "call_1", "type": "function",
        "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
    }]
    expected["choices"][0]["finish_reason"] = "tool_calls"
    completion = ChatCompletion.model_validate(expected)
    chunks = [
        make_chunk(completion.id, completion.model, completion.created, [{
            "index": 0, "delta": {"role": "assistant", "tool_calls": [{
                "index": 0, "id": "call_1", "type": "function",
                "function": {"name": "weather", "arguments": '{"city":'},
            }]}, "finish_reason": None,
        }]),
        make_chunk(completion.id, completion.model, completion.created, [{
            "index": 0, "delta": {"tool_calls": [{
                "index": 0, "function": {"arguments": '"Paris"}'},
            }]}, "finish_reason": "tool_calls",
        }]),
        make_chunk(completion.id, completion.model, completion.created, [], completion.usage),
    ]
    stream = SseBytes([chunk.model_dump(mode="json") for chunk in chunks])
    sent = []

    def upstream(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

    provider = OpenAILLMProvider("test-key", "tool-model")
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client,
        AsyncOpenAI(api_key="test-key", base_url="https://upstream.test/v1", http_client=client) as sdk,
    ):
        provider._client = sdk
        accumulator = StreamAccumulator(1)
        async for chunk in provider.stream(ChatCompletionRequest.model_validate(chat_body(
            stream=True, tools=[{"type": "function", "function": {"name": "weather"}}],
        ))):
            accumulator.add(chunk)
    assert accumulator.completion() == completion
    assert sent[0]["stream"] is True
    assert sent[0]["stream_options"]["include_usage"] is True
    assert stream.closed
    replayed = StreamAccumulator(1)
    async for chunk in replay_completion(completion, delay_seconds=0):
        replayed.add(chunk)
    assert replayed.completion() == completion


async def test_anthropic_sdk_stream_is_converted_to_openai_chunks():
    data = [
        {"type": "message_start", "message": {
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-test",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 3, "output_tokens": 0},
        }},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi!"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    ]
    sent = []
    provider = AnthropicLLMProvider("test-key", "claude-test")
    # SDK major versions use different HTTP client packages.
    http = importlib.import_module(next(
        base.__module__.split(".")[0]
        for base in type(provider._client._client).__mro__ if base.__name__ == "AsyncClient"
    ))
    encoded = "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in data
    ).encode()

    def upstream(request):
        sent.append(json.loads(request.content))
        return http.Response(200, headers={"content-type": "text/event-stream"}, content=encoded)

    async with (
        http.AsyncClient(transport=http.MockTransport(upstream)) as client,
        AsyncAnthropic(api_key="test-key", base_url="https://anthropic.test", http_client=client) as sdk,
    ):
        provider._client = sdk
        accumulator = StreamAccumulator(1)
        async for chunk in provider.stream(ChatCompletionRequest.model_validate(chat_body(stream=True))):
            accumulator.add(chunk)
    result = accumulator.completion()
    assert result.choices[0].message.content == "Hi!"
    assert result.usage.total_tokens == 5
    assert sent[0]["stream"] is True
    assert "stream_options" not in sent[0]
