import asyncio
import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from anthropic import APIStatusError as AnthropicAPIStatusError
from fakeredis.aioredis import FakeRedis
from fastapi.testclient import TestClient
from openai import APIStatusError, AsyncOpenAI
from openai.types.chat import ChatCompletion
from tenacity import wait_none

from app.adapters.embeddings.base import EmbeddingProvider
from app.adapters.llm.anthropic_llm import AnthropicLLMProvider
from app.adapters.llm.base import LLMProvider, LLMResponse, UnsupportedChatRequest, active_provider
from app.adapters.llm.factory import get_llm_provider
from app.adapters.llm.fallback_router import FallbackRouter
from app.adapters.llm.mock_llm import MockLLMProvider
from app.adapters.llm.ollama_llm import OllamaAdapter
from app.adapters.llm.openai_llm import OpenAILLMProvider
from app.adapters.vector_store.base import VectorMatch, VectorStoreAdapter
from app.config import Settings
from app.core import resilience
from app.core.circuit_breaker import AsyncCircuitBreaker, BreakerState, CircuitBreakerOpenError
from app.core.models import ChatCompletionRequest, make_chat_completion
from app.deps import enforce_rate_limit, get_cache_orchestrator
from app.main import app
from app.services.cache_orchestrator import CacheOrchestrator
from app.services.coalescer import Coalescer
from app.services.stats_service import StatsService


@pytest.fixture
async def gateway():
    redis = FakeRedis(decode_responses=True)
    vector = Mock(spec=VectorStoreAdapter)
    vector.query = AsyncMock(return_value=[])
    vector.upsert = AsyncMock()
    embedder = Mock(spec=EmbeddingProvider)
    embedder.embed_text = AsyncMock(return_value=[1.0, 0.0])
    llm = Mock(spec=LLMProvider)
    llm.provider_name = "mock"
    llm.chat = AsyncMock(return_value=make_chat_completion("test-model", "Paris", 5, 1))
    llm.generate = AsyncMock(wraps=MockLLMProvider(latency_ms=0).generate)
    llm.chat_resilient = AsyncMock(side_effect=llm.chat)
    llm.generate_resilient = AsyncMock(side_effect=llm.generate)
    stats = StatsService(redis)
    orchestrator = CacheOrchestrator(
        redis, vector, embedder, llm, stats,
        Coalescer(redis, 20000, 1, 1.0), 0.85, 60, 120,
    )
    yield orchestrator, redis, vector, embedder, llm, stats
    await redis.aclose()


def chat_request(**changes) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate({
        "model": "test-model",
        "messages": [{"role": "user", "content": "What is France's capital?"}],
        "stream": False,
        **changes,
    })


@pytest.mark.parametrize("changes", [
    {"messages": [
        {"role": "user", "content": "What is France's capital?"},
        {"role": "assistant", "content": "Paris"},
        {"role": "user", "content": "And Germany?"},
    ]},
    {"tools": []},
    {"tools": None},
    {"tools": [{
        "type": "function",
        "function": {"name": "weather", "parameters": {"type": "object"}},
    }]},
])
async def test_agentic_requests_only_use_l1(gateway, changes):
    orchestrator, redis, vector, embedder, llm, stats = gateway
    request = chat_request(**changes)
    first = await orchestrator.handle_chat_completion(request)
    second = await orchestrator.handle_chat_completion(request)
    assert first == second
    llm.chat.assert_awaited_once_with(request)
    embedder.embed_text.assert_not_awaited()
    vector.query.assert_not_awaited()
    vector.upsert.assert_not_awaited()
    assert not await redis.keys("cache:valid:*")
    summary = await stats.get_summary()
    assert (summary["misses"], summary["exact_hits"], summary["semantic_hits"]) == (1, 1, 0)


@pytest.mark.parametrize("changes", [
    {"model": "other-model"},
    {"temperature": 0.7},
    {"max_tokens": 200},
    {"tools": [{"type": "function", "function": {"name": "different_tool"}}]},
    {"messages": [
        {"role": "system", "content": "question"},
        {"role": "user", "content": "answer"},
    ]},
    {"messages": [
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "question"},
    ]},
    {"messages": [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "answer"},
    ]},
])
async def test_exact_hash_includes_complete_request(gateway, changes):
    orchestrator, _, vector, embedder, llm, _ = gateway
    original = {
        "messages": [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ]
    }
    await orchestrator.handle_chat_completion(chat_request(**original))
    await orchestrator.handle_chat_completion(chat_request(**{**original, **changes}))
    assert llm.chat.await_count == 2
    vector.query.assert_not_awaited()
    embedder.embed_text.assert_not_awaited()


async def test_single_turn_semantic_hit_and_l1_promotion(gateway):
    orchestrator, redis, vector, embedder, llm, stats = gateway
    first = await orchestrator.handle_chat_completion(chat_request())
    entry = vector.upsert.call_args.kwargs
    vector.query.return_value = [VectorMatch(entry["id"], 0.95, entry["metadata"])]
    paraphrase = chat_request(messages=[{"role": "user", "content": "France's capital city?"}])
    second = await orchestrator.handle_chat_completion(paraphrase)
    third = await orchestrator.handle_chat_completion(paraphrase)
    assert first == second == third
    assert await redis.exists(f"cache:valid:{entry['id']}")
    assert embedder.embed_text.await_count == 2
    llm.chat.assert_awaited_once()
    summary = await stats.get_summary()
    assert (summary["misses"], summary["semantic_hits"], summary["exact_hits"]) == (1, 1, 1)


@pytest.mark.parametrize("changes", [{"model": "other"}, {"temperature": 1.0}])
async def test_semantic_hits_cannot_cross_model_or_options(gateway, changes):
    orchestrator, _, vector, _, llm, _ = gateway
    await orchestrator.handle_chat_completion(chat_request())
    entry = vector.upsert.call_args.kwargs
    vector.query.return_value = [VectorMatch(entry["id"], 1.0, entry["metadata"])]
    await orchestrator.handle_chat_completion(chat_request(**changes))
    assert llm.chat.await_count == 2


async def test_stale_semantic_entry_is_not_served(gateway):
    orchestrator, redis, vector, _, llm, _ = gateway
    await orchestrator.handle_chat_completion(chat_request())
    entry = vector.upsert.call_args.kwargs
    await redis.delete(f"cache:valid:{entry['id']}")
    vector.query.return_value = [VectorMatch(entry["id"], 1.0, entry["metadata"])]
    await orchestrator.handle_chat_completion(
        chat_request(messages=[{"role": "user", "content": "France capital?"}])
    )
    assert llm.chat.await_count == 2
    assert await redis.sismember("cache:stale_candidates", entry["id"])


async def test_legacy_query_contract_and_chat_isolation(gateway):
    orchestrator, _, vector, _, llm, _ = gateway
    first = await orchestrator.handle_query("What is France's capital?")
    second = await orchestrator.handle_query("  WHAT is France's capital?! ")
    assert first.cache_hit == "none"
    assert second.cache_hit == "exact"
    assert second.answer == first.answer
    entry = vector.upsert.call_args.kwargs
    vector.query.return_value = [VectorMatch(entry["id"], 1.0, entry["metadata"])]
    await orchestrator.handle_chat_completion(chat_request())
    llm.chat.assert_awaited_once()
    llm.generate.assert_awaited_once()


async def test_legacy_semantic_hits_still_work(gateway):
    orchestrator, _, vector, _, llm, _ = gateway
    first = await orchestrator.handle_query("What is France's capital?")
    entry = vector.upsert.call_args.kwargs
    vector.query.return_value = [VectorMatch(entry["id"], 0.96, entry["metadata"])]
    second = await orchestrator.handle_query("France's capital city?")
    assert second.cache_hit == "semantic"
    assert second.similarity_score == 0.96
    assert second.answer == first.answer
    llm.generate.assert_awaited_once()


async def test_l1_preserves_complete_tool_response(gateway):
    orchestrator, _, vector, _, llm, _ = gateway
    payload = make_chat_completion("test-model", "", 10, 4).model_dump(mode="json")
    choice = payload["choices"][0]
    choice["message"]["content"] = None
    choice["message"]["tool_calls"] = [{
        "id": "call_1", "type": "function",
        "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
    }]
    choice["finish_reason"] = "tool_calls"
    payload["choices"].append({**choice, "index": 1})
    expected = ChatCompletion.model_validate(payload)
    llm.chat.return_value = expected
    request = chat_request(tools=[{"type": "function", "function": {"name": "weather"}}], n=2)
    assert await orchestrator.handle_chat_completion(request) == expected
    assert await orchestrator.handle_chat_completion(request) == expected
    llm.chat.assert_awaited_once()
    vector.upsert.assert_not_awaited()


def test_anthropic_rejects_unrepresentable_requests():
    provider = AnthropicLLMProvider("test-key", "default-model")
    for request in [
        chat_request(tools=[]),
        chat_request(n=2),
        chat_request(messages=[{"role": "tool", "content": "result", "tool_call_id": "call_1"}]),
    ]:
        with pytest.raises(UnsupportedChatRequest):
            provider.validate_chat_request(request)
    provider.validate_chat_request(chat_request(messages=[
        {"role": "system", "content": "Be concise"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Next question"},
    ]))


async def test_agentic_misses_coalesce_and_release_lock(gateway):
    orchestrator, redis, vector, _, llm, stats = gateway

    async def delayed_completion(request):
        await asyncio.sleep(0.05)
        return make_chat_completion(request.model, "answer", 2, 1)

    llm.chat.side_effect = delayed_completion
    request = chat_request(tools=[])
    responses = await asyncio.gather(*[
        orchestrator.handle_chat_completion(request) for _ in range(3)
    ])
    assert responses[0] == responses[1] == responses[2]
    llm.chat.assert_awaited_once()
    assert not await redis.keys("coalesce:*")
    vector.query.assert_not_awaited()
    assert (await stats.get_summary())["total_requests"] == 3


async def test_chat_failure_releases_lock_without_cache_write(gateway):
    orchestrator, redis, vector, _, llm, _ = gateway
    llm.chat.side_effect = ConnectionError("provider down")
    with pytest.raises(ConnectionError, match="provider down"):
        await orchestrator.handle_chat_completion(chat_request(tools=[]))
    assert not await redis.keys("coalesce:*")
    assert not await redis.keys("cache:exact:*")
    vector.upsert.assert_not_awaited()


def test_http_contract_and_existing_dashboard():
    orchestrator = Mock(spec=CacheOrchestrator)
    orchestrator.handle_chat_completion = AsyncMock(
        return_value=make_chat_completion("test-model", "Paris", 5, 1)
    )

    async def allow_request():
        return None

    app.dependency_overrides[get_cache_orchestrator] = lambda: orchestrator
    app.dependency_overrides[enforce_rate_limit] = allow_request
    try:
        client = TestClient(app)
        response = client.post(
            "/v1/chat/completions", json=chat_request().model_dump(mode="json", exclude_unset=True)
        )
        assert response.status_code == 200
        completion = response.json()
        assert completion["object"] == "chat.completion"
        assert completion["id"].startswith("chatcmpl-")
        assert completion["created"] > 0
        assert completion["model"] == "test-model"
        assert completion["choices"][0]["message"]["role"] == "assistant"
        assert completion["choices"][0]["message"]["content"] == "Paris"
        assert completion["choices"][0]["finish_reason"] == "stop"
        assert completion["usage"]["total_tokens"] == 6
        for body in [
            {"model": "test-model", "messages": [], "stream": False},
            {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}],
             "stream": True},
        ]:
            assert client.post("/v1/chat/completions", json=body).status_code == 422
        dashboard = client.get("/dashboard")
        assert dashboard.status_code == 200
        assert "<h1>Strata</h1>" in dashboard.text
        assert "/api/query" in client.get("/static/dashboard.js").text
    finally:
        app.dependency_overrides.clear()


async def test_openai_forwards_messages_options_and_preserves_tool_calls():
    request = chat_request(
        messages=[
            {"role": "system", "content": "Use tools"},
            {"role": "user", "content": "Weather in Paris?"},
        ],
        tools=[{"type": "function", "function": {"name": "weather"}}],
        tool_choice="auto",
        temperature=0.2,
        max_tokens=128,
    )
    expected = make_chat_completion("test-model", "", 5, 2).model_dump(mode="json")
    expected["choices"][0]["message"]["content"] = None
    expected["choices"][0]["message"]["tool_calls"] = [{
        "id": "call_1", "type": "function",
        "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
    }]
    expected["choices"][0]["finish_reason"] = "tool_calls"
    received = []

    def upstream(http_request):
        received.append(json.loads(http_request.content))
        assert http_request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json=expected)

    provider = OpenAILLMProvider("test-key", "configured-default")
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client,
        AsyncOpenAI(
            api_key="test-key", base_url="https://upstream.example/v1", http_client=client
        ) as sdk,
    ):
        provider._client = sdk
        result = await provider.chat(request)
    assert received == [request.model_dump(mode="json", exclude_unset=True)]
    assert result == ChatCompletion.model_validate(expected)


@pytest.fixture
def fast_retries(monkeypatch):
    monkeypatch.setattr(resilience._retrying_call.retry, "wait", wait_none())


def provider_failure(status, error_type=APIStatusError):
    response = httpx.Response(status, request=httpx.Request("POST", "https://provider.example/v1"))
    return error_type("provider rejected request", response=response, body={"error": "failed"})


def make_router(fallback=True):
    primary = Mock(spec=LLMProvider)
    primary.provider_name = "openai"
    primary.chat = AsyncMock(return_value=make_chat_completion("primary", "primary answer", 3, 2))
    primary.generate = AsyncMock(return_value=LLMResponse("primary answer", "primary", 3, 2, 1.0))
    backup = MockLLMProvider(latency_ms=0) if fallback else None
    return FallbackRouter(primary, backup)


@pytest.mark.parametrize("error_type", [APIStatusError, AnthropicAPIStatusError])
@pytest.mark.parametrize("status", [429, 500, 502, 503, 599])
async def test_retry_exhaustion_routes_to_fallback(fast_retries, error_type, status):
    router = make_router()
    router.primary.chat.side_effect = provider_failure(status, error_type)
    request = chat_request()
    result = await router.chat_resilient(request)
    assert result.choices[0].message.content.startswith("[mock answer")
    assert router.primary.chat.await_count == 3
    assert active_provider.get() == "mock"
    assert router.fallback_breaker.state == BreakerState.CLOSED


async def test_open_breaker_skips_primary_then_recovers(fast_retries):
    router = make_router()
    router.primary_breaker = AsyncCircuitBreaker(fail_max=1, reset_timeout=60)
    router.primary.generate.side_effect = provider_failure(429)
    await router.generate_resilient("first")
    assert router.primary_breaker.state == BreakerState.OPEN
    assert router.primary.generate.await_count == 3
    await router.generate_resilient("second")
    assert router.primary.generate.await_count == 3
    assert active_provider.get() == "mock"
    router.primary.generate.side_effect = None
    router.primary_breaker._reset_timeout = 0
    result = await router.generate_resilient("recovery")
    assert result.text == "primary answer"
    assert active_provider.get() == "openai"
    assert router.primary_breaker.state == BreakerState.CLOSED


@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_other_status_errors_do_not_failover(fast_retries, status):
    router = make_router()
    router.primary.chat.side_effect = provider_failure(status)
    with pytest.raises(APIStatusError) as exc:
        await router.chat(chat_request())
    assert exc.value.status_code == status
    assert router.fallback._call_count == 0


async def test_no_fallback_preserves_open_breaker_error(fast_retries):
    router = make_router(fallback=False)
    router.primary_breaker = AsyncCircuitBreaker(fail_max=1)
    router.primary.generate.side_effect = provider_failure(500)
    with pytest.raises(APIStatusError):
        await router.generate("first")
    with pytest.raises(CircuitBreakerOpenError):
        await router.generate("second")
    assert router.primary.generate.await_count == 3


async def test_failed_fallback_is_not_retried_as_a_whole_chain(fast_retries):
    router = make_router()
    router.primary.chat.side_effect = provider_failure(503)
    backup = Mock(spec=LLMProvider)
    backup.provider_name = "ollama"
    backup.chat = AsyncMock(side_effect=provider_failure(500))
    router.fallback = backup
    with pytest.raises(APIStatusError):
        await router.chat_resilient(chat_request())
    assert router.primary.chat.await_count == 3
    assert backup.chat.await_count == 3


async def test_primary_success_does_not_consult_open_fallback(fast_retries):
    router = make_router()
    router.fallback_breaker = AsyncCircuitBreaker(fail_max=1)

    async def fail():
        raise ConnectionError("fallback down")

    with pytest.raises(ConnectionError):
        await router.fallback_breaker.call(fail)
    result = await router.chat(chat_request())
    assert result.model == "primary"
    assert active_provider.get() == "openai"
    assert router.primary_breaker.state == BreakerState.CLOSED
    assert router.fallback._call_count == 0


async def test_concurrent_requests_have_independent_provider_identity(fast_retries):
    router = make_router()

    async def primary(request):
        await asyncio.sleep(0.01)
        if request.model == "fail":
            raise provider_failure(503)
        return make_chat_completion(request.model, "primary answer", 2, 1)

    router.primary.chat.side_effect = primary

    async def call(model):
        result = await router.chat(chat_request(model=model))
        await asyncio.sleep(0.01)
        return result, active_provider.get()

    good, bad = await asyncio.gather(call("good"), call("fail"))
    assert good[1] == "openai"
    assert bad[1] == "mock"


@pytest.mark.parametrize("base_url", [
    "http://127.0.0.1:11434", "http://127.0.0.1:11434/v1/",
])
async def test_ollama_transport_and_fallback_model(fast_retries, base_url):
    received = []

    def upstream(request):
        assert str(request.url) == "http://127.0.0.1:11434/v1/chat/completions"
        body = json.loads(request.content)
        received.append(body)
        return httpx.Response(
            200, json=make_chat_completion(body["model"], "local answer", 3, 2).model_dump()
        )

    primary = Mock(spec=LLMProvider)
    primary.provider_name = "openai"
    primary.chat = AsyncMock(side_effect=provider_failure(429))
    ollama = OllamaAdapter(base_url=base_url, model="local-model")
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client,
        AsyncOpenAI(
            api_key="ollama", base_url=f"{base_url.rstrip('/').removesuffix('/v1')}/v1",
            http_client=client, max_retries=0,
        ) as sdk,
    ):
        ollama._client = sdk
        router = FallbackRouter(primary, ollama, fallback_model="local-model")
        request = chat_request(
            messages=[
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "user", "content": "Weather?"},
            ],
            tools=[{"type": "function", "function": {"name": "weather"}}],
            temperature=0.5,
        )
        result = await router.chat(request)
        generated = await ollama.generate("Standalone query")
    assert result.model == "local-model"
    assert generated.model == "local-model"
    expected = request.model_dump(mode="json", exclude_unset=True)
    expected["model"] = "local-model"
    assert received[0] == expected
    assert received[1]["model"] == "local-model"
    assert received[1]["messages"] == [{"role": "user", "content": "Standalone query"}]
    assert active_provider.get() == "ollama"


def test_factory_fallback_configuration():
    settings = Settings(
        _env_file=None, llm_provider="openai", openai_api_key="test-key",
        fallback_llm_provider="ollama", ollama_model="local-model",
    )
    router = get_llm_provider(settings)
    assert isinstance(router, FallbackRouter)
    assert isinstance(router.primary, OpenAILLMProvider)
    assert isinstance(router.fallback, OllamaAdapter)
    assert str(router.fallback._client.base_url) == "http://127.0.0.1:11434/v1/"
    assert router.primary_breaker is not router.fallback_breaker
    with pytest.raises(ValueError, match="must differ"):
        get_llm_provider(Settings(_env_file=None, llm_provider="mock", fallback_llm_provider="mock"))
    assert get_llm_provider(Settings(_env_file=None)).fallback is None


async def test_provider_header_on_miss_and_cached_responses(gateway, fast_retries):
    orchestrator, _, vector, _, _, _ = gateway
    router = make_router()
    router.primary.chat.side_effect = provider_failure(503)
    router.primary.generate.side_effect = provider_failure(503)
    orchestrator._llm = router

    async def allow_request():
        return None

    app.dependency_overrides[get_cache_orchestrator] = lambda: orchestrator
    app.dependency_overrides[enforce_rate_limit] = allow_request
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://strata.test"
        ) as client:
            request = chat_request(tools=[]).model_dump(mode="json", exclude_unset=True)
            for _ in range(2):
                response = await client.post("/v1/chat/completions", json=request)
                assert response.status_code == 200
                assert response.headers["X-Strata-Provider"] == "mock"
            router.primary.chat.assert_awaited()
            assert router.primary.chat.await_count == 3
            vector.query.assert_not_awaited()
            for _ in range(2):
                response = await client.post("/api/query", json={"query": "Legacy query"})
                assert response.status_code == 200
                assert response.headers["X-Strata-Provider"] == "mock"
            entry = vector.upsert.call_args.kwargs
            vector.query.return_value = [VectorMatch(entry["id"], 0.99, entry["metadata"])]
            response = await client.post("/api/query", json={"query": "Paraphrased legacy query"})
            assert response.json()["cache_hit"] == "semantic"
            assert response.headers["X-Strata-Provider"] == "mock"
            vector.query.return_value = []
            router.primary.generate.side_effect = None
            router.primary_breaker = AsyncCircuitBreaker()
            response = await client.post("/api/query", json={"query": "Primary is healthy now"})
            assert response.status_code == 200
            assert response.headers["X-Strata-Provider"] == "openai"
    finally:
        app.dependency_overrides.clear()


async def test_real_sdk_status_error_retries_then_fails_over(fast_retries):
    attempts = []

    def upstream(request):
        attempts.append(json.loads(request.content))
        return httpx.Response(429, json={"error": {"message": "rate limited", "type": "rate_limit"}})

    primary = OpenAILLMProvider("test-key", "primary-model")
    assert primary._client.max_retries == 0
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client,
        AsyncOpenAI(
            api_key="test-key", base_url="https://primary.example/v1",
            http_client=client, max_retries=0,
        ) as sdk,
    ):
        primary._client = sdk
        router = FallbackRouter(primary, MockLLMProvider(latency_ms=0))
        result = await router.chat_resilient(chat_request())
    assert len(attempts) == 3
    assert result.choices[0].message.content.startswith("[mock answer")
    assert active_provider.get() == "mock"


async def test_coalesced_fallback_responses_keep_provider_header(gateway, fast_retries):
    orchestrator, _, vector, _, _, stats = gateway
    router = make_router()
    router.primary.chat.side_effect = provider_failure(503)
    router.fallback = MockLLMProvider(latency_ms=50)
    orchestrator._llm = router

    async def allow_request():
        return None

    app.dependency_overrides[get_cache_orchestrator] = lambda: orchestrator
    app.dependency_overrides[enforce_rate_limit] = allow_request
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://strata.test"
        ) as client:
            body = chat_request(tools=[]).model_dump(mode="json", exclude_unset=True)
            responses = await asyncio.gather(*[
                client.post("/v1/chat/completions", json=body) for _ in range(3)
            ])
        assert all(response.status_code == 200 for response in responses)
        assert all(response.headers["X-Strata-Provider"] == "mock" for response in responses)
        assert router.primary.chat.await_count == 3
        assert router.fallback._call_count == 1
        vector.query.assert_not_awaited()
        assert (await stats.get_summary())["total_requests"] == 3
    finally:
        app.dependency_overrides.clear()
