import asyncio
import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fakeredis.aioredis import FakeRedis
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from app.adapters.embeddings.base import EmbeddingProvider
from app.adapters.llm.anthropic_llm import AnthropicLLMProvider
from app.adapters.llm.base import LLMProvider, UnsupportedChatRequest
from app.adapters.llm.mock_llm import MockLLMProvider
from app.adapters.llm.openai_llm import OpenAILLMProvider
from app.adapters.vector_store.base import VectorMatch, VectorStoreAdapter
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
    llm.chat = AsyncMock(return_value=make_chat_completion("test-model", "Paris", 5, 1))
    llm.generate = AsyncMock(wraps=MockLLMProvider(latency_ms=0).generate)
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
