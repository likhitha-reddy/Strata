import asyncio
import hashlib
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fakeredis.aioredis import FakeRedis
from fastapi import FastAPI, HTTPException
from pydantic import ValidationError
from redis.exceptions import ConnectionError as RedisConnectionError

from app.adapters.embeddings.base import EmbeddingProvider
from app.adapters.llm.base import LLMResponse, UnsupportedChatRequest
from app.adapters.llm.mock_llm import MockLLMProvider
from app.adapters.vector_store.base import VectorMatch, VectorStoreAdapter
from app.api import routes_query
from app.config import Settings, TenantRateLimits, get_settings
from app.core.models import make_chat_completion
from app.deps import get_cache_orchestrator
from app.services.cache_orchestrator import CacheOrchestrator
from app.services.coalescer import Coalescer
from app.services.rate_limiter import RateLimiter
from app.services.stats_service import StatsService


@pytest.fixture
async def redis():
    client = FakeRedis(decode_responses=True)
    yield client
    await client.aclose()


def bucket_key(tenant):
    return f"ratelimit:bucket:{{{hashlib.sha256(tenant.encode()).hexdigest()}}}"


async def test_both_budgets_are_atomic_across_workers(redis):
    workers = [RateLimiter(redis, 3, 10), RateLimiter(redis, 3, 10)]
    results = await asyncio.gather(*[
        workers[i % 2].check("shared", 4) for i in range(20)
    ], return_exceptions=True)
    accepted = [result for result in results if not isinstance(result, Exception)]
    rejected = [result for result in results if isinstance(result, HTTPException)]
    assert len(accepted) == 2
    assert len(rejected) == 18
    assert all(result.status_code == 429 for result in rejected)
    assert all(result.headers["X-RateLimit-Remaining"] == "1" for result in rejected)
    assert all(result.headers["X-RateLimit-Remaining-Tokens"] == "2" for result in rejected)
    assert 1 <= await redis.ttl(bucket_key("shared")) <= 3600


async def test_rpm_exhaustion_headers_and_independent_tenants(redis):
    limiter = RateLimiter(redis, 2, 100)
    await limiter.check("a", 1)
    await limiter.check("a", 1)
    with pytest.raises(HTTPException) as exc:
        await limiter.check("a", 1)
    assert exc.value.status_code == 429
    assert exc.value.headers["Retry-After"] == "30"
    assert exc.value.headers["X-RateLimit-Remaining"] == "0"
    assert exc.value.headers["X-RateLimit-Remaining-Tokens"] == "98"
    assert (await limiter.check("b", 1)).remaining_requests == 1


async def test_refill_uses_redis_time_without_fixed_window_reset(redis):
    limiter = RateLimiter(redis, 4, 100)
    seconds, micros = await redis.time()
    now = seconds + micros / 1_000_000
    await redis.hset(bucket_key("tenant"), mapping={
        "requests": 0, "tokens": 0, "updated": now - 30,
    })
    reservation = await limiter.check("tenant", 40)
    assert reservation.remaining_requests == 1
    assert 10 <= reservation.remaining_tokens <= 11
    with pytest.raises(HTTPException):
        await limiter.check("tenant", 20)
    # The rejected token request did not spend the remaining RPM token.
    assert (await limiter.check("tenant", 1)).remaining_requests == 0


async def test_script_cache_load_and_noscript_recovery(redis):
    limiter = RateLimiter(redis, 100, 100)
    original_load = redis.script_load
    original_evalsha = redis.evalsha

    async def load(script):
        return await original_load(script)

    async def evaluate(*args):
        return await original_evalsha(*args)

    redis.script_load = AsyncMock(side_effect=load)
    redis.evalsha = AsyncMock(side_effect=evaluate)
    await limiter.check("first", 1)
    await limiter.check("second", 1)
    assert redis.script_load.await_count == 1
    assert redis.evalsha.await_count == 3
    await redis.script_flush()
    await limiter.check("third", 1)
    assert redis.script_load.await_count == 2


async def test_settlement_refunds_once_and_can_record_token_debt(redis):
    limiter = RateLimiter(redis, 10, 20)
    first = await limiter.check("refund", 10)
    await limiter.check("refund", 10)
    headers = await limiter.settle(first, 2)
    assert headers["X-RateLimit-Remaining-Tokens"] == "8"
    duplicate = await limiter.settle(first, 2)
    assert duplicate["X-RateLimit-Remaining-Tokens"] == "8"
    assert duplicate["X-RateLimit-Remaining"] == "8"
    debt = await limiter.check("debt", 4)
    assert (await limiter.settle(debt, 80))["X-RateLimit-Remaining-Tokens"] == "0"
    with pytest.raises(HTTPException) as exc:
        await limiter.check("debt", 1)
    assert int(exc.value.headers["Retry-After"]) >= 180


async def test_unknown_usage_keeps_reservation_and_oversize_does_not_debit(redis):
    limiter = RateLimiter(redis, 10, 20)
    reservation = await limiter.check("unknown", 10)
    assert (await limiter.settle(reservation, None))["X-RateLimit-Remaining-Tokens"] == "10"
    with pytest.raises(HTTPException) as exc:
        await limiter.check("large", 21)
    assert exc.value.status_code == 429
    assert "reduce input or max tokens" in exc.value.detail
    assert exc.value.headers["X-RateLimit-Remaining"] == "10"
    assert exc.value.headers["X-RateLimit-Remaining-Tokens"] == "20"


async def test_redis_failure_fails_closed():
    redis = Mock()
    redis.evalsha = AsyncMock(side_effect=RedisConnectionError("unavailable"))
    with pytest.raises(HTTPException) as exc:
        await RateLimiter(redis, 10, 20).check("tenant", 1)
    assert exc.value.status_code == 503
    assert exc.value.headers["Retry-After"] == "1"


@pytest.mark.parametrize("values", [
    {"rate_limit_requests_per_minute": 0},
    {"rate_limit_tokens_per_minute": -1},
    {"tenant_api_key_hashes": {"not-a-hash": "tenant"}},
    {"tenant_api_key_hashes": {"a" * 64: "public"}},
    {"tenant_rate_limits": {"tenant": {"requests_per_minute": 1, "tokens_per_minute": 0}}},
])
def test_invalid_tenant_configuration_is_rejected(values):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


@pytest.fixture
async def tenant_app(redis):
    settings = Settings(
        _env_file=None,
        rate_limit_requests_per_minute=1,
        rate_limit_tokens_per_minute=10000,
        rate_limit_default_max_tokens=32,
        tenant_api_key_hashes={
            hashlib.sha256(key.encode()).hexdigest(): tenant
            for key, tenant in [
                ("test-key-a", "tenant-a"), ("test-key-a-alias", "tenant-a"),
                ("test-key-b", "tenant-b"),
            ]
        },
        tenant_rate_limits={
            "tenant-b": TenantRateLimits(requests_per_minute=2, tokens_per_minute=10000)
        },
    )
    llm = MockLLMProvider(latency_ms=0)
    llm.generate_resilient = AsyncMock(return_value=LLMResponse("answer", "mock", 2, 3, 1.0))
    llm.chat_resilient = AsyncMock(return_value=make_chat_completion("mock", "answer", 2, 3))
    vector = Mock(spec=VectorStoreAdapter)
    vector.query = AsyncMock(return_value=[])
    vector.upsert = AsyncMock()
    embedder = Mock(spec=EmbeddingProvider)
    embedder.embed_text = AsyncMock(return_value=[1.0, 0.0])
    orchestrator = CacheOrchestrator(
        redis, vector, embedder, llm, StatsService(redis),
        Coalescer(redis, 20000, 1, 1.0), 0.85, 60, 120,
    )
    app = FastAPI()
    app.include_router(routes_query.router)
    app.state.rate_limiter = RateLimiter(
        redis, settings.rate_limit_requests_per_minute, settings.rate_limit_tokens_per_minute
    )
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_cache_orchestrator] = lambda: orchestrator
    yield app, settings, llm, vector, orchestrator


async def test_tenant_auth_aliases_public_and_tenant_overrides(tenant_app):
    app, _, llm, _, _ = tenant_app
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://strata.test"
    ) as client:
        public = await client.post("/api/query", json={"query": "hello"})
        assert public.status_code == 200
        assert public.headers["X-RateLimit-Remaining"] == "0"
        assert 9995 <= int(public.headers["X-RateLimit-Remaining-Tokens"]) <= 10000
        assert (await client.post("/api/query", json={"query": "hello"})).status_code == 429
        first = await client.post(
            "/api/query", json={"query": "hello"}, headers={"Authorization": "Bearer test-key-a"}
        )
        assert first.status_code == 200
        assert first.headers["X-Strata-Provider"] == "mock"
        alias = await client.post(
            "/api/query", json={"query": "hello"}, headers={"Authorization": "Bearer test-key-a-alias"}
        )
        assert alias.status_code == 429
        for expected in [200, 200, 429]:
            response = await client.post(
                "/api/query", json={"query": "hello"},
                headers={"Authorization": "bearer test-key-b"},
            )
            assert response.status_code == expected
        assert response.headers["X-RateLimit-Limit"] == "2"
    # Identical queries from public, tenant-a, and tenant-b never share L1 entries.
    assert llm.generate_resilient.await_count == 3


@pytest.mark.parametrize("headers", [
    {"Authorization": "Bearer unknown"},
    {"Authorization": "Basic test-key-a"},
    {"Authorization": "Bearer"},
    {"Authorization": "Bearer "},
    [("Authorization", "Bearer test-key-a"), ("Authorization", "Bearer test-key-b")],
])
async def test_invalid_credentials_cannot_use_public_budget(tenant_app, headers):
    app, _, llm, _, _ = tenant_app
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://strata.test"
    ) as client:
        response = await client.post("/api/query", json={"query": "hello"}, headers=headers)
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"
        assert (await client.post("/api/query", json={"query": "hello"})).status_code == 200
    llm.generate_resilient.assert_awaited_once()


async def test_public_budget_is_shared_across_ip_addresses(tenant_app):
    app, _, _, _, _ = tenant_app
    for ip, expected in [("192.0.2.1", 200), ("192.0.2.2", 429)]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=(ip, 1234)), base_url="http://strata.test"
        ) as client:
            assert (await client.post("/api/query", json={"query": "hello"})).status_code == expected


async def test_chat_output_bound_and_tpm_rejection(tenant_app):
    app, settings, llm, _, _ = tenant_app
    settings.rate_limit_requests_per_minute = 100
    settings.rate_limit_tokens_per_minute = 200
    app.state.rate_limiter = RateLimiter(app.state.rate_limiter._redis, 100, 200)
    body = {"model": "cloud", "messages": [{"role": "user", "content": "Hi"}], "stream": False}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://strata.test"
    ) as client:
        first = await client.post("/v1/chat/completions", json=body)
        assert first.status_code == 200
        assert 195 <= int(first.headers["X-RateLimit-Remaining-Tokens"]) <= 200
        assert llm.chat_resilient.call_args.args[0].max_tokens == 32
        large = await client.post("/v1/chat/completions", json={**body, "max_tokens": 500})
        assert large.status_code == 429
        assert int(large.headers["Retry-After"]) > 0
        assert large.headers["X-RateLimit-Remaining"] == "99"
        # n applies to output reservation, not only the prompt.
        assert (await client.post(
            "/v1/chat/completions", json={**body, "max_tokens": 80, "n": 2}
        )).status_code == 429
    llm.chat_resilient.assert_awaited_once()


@pytest.mark.parametrize("body", [
    {"model": "test", "messages": []},
    {"model": "test", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": -1},
    {"model": "test", "messages": [{"role": "user", "content": "Hi"}], "n": True},
    {"model": "test", "messages": [{"role": "user", "content": "Hi"}],
     "max_tokens": 1, "max_completion_tokens": 2},
])
async def test_invalid_body_does_not_consume_quota(tenant_app, body):
    app, _, _, _, _ = tenant_app
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://strata.test"
    ) as client:
        response = await client.post("/v1/chat/completions", json=body)
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"][0] == "body"
        assert (await client.post("/api/query", json={"query": "hello"})).status_code == 200


async def test_unknown_usage_conservatively_keeps_token_reservation(tenant_app):
    app, _, llm, _, _ = tenant_app
    completion = make_chat_completion("mock", "answer", 0, 0)
    completion.usage = None
    llm.chat_resilient.return_value = completion
    body = {"model": "cloud", "messages": [{"role": "user", "content": "Hi"}]}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://strata.test"
    ) as client:
        response = await client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    assert int(response.headers["X-RateLimit-Remaining-Tokens"]) < 10000 - 32


async def test_semantic_cache_does_not_cross_authenticated_tenants(tenant_app):
    app, _, llm, vector, _ = tenant_app
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://strata.test"
    ) as client:
        first = await client.post(
            "/api/query", json={"query": "private question"},
            headers={"Authorization": "Bearer test-key-a"},
        )
        assert first.status_code == 200
        entry = vector.upsert.call_args.kwargs
        vector.query.return_value = [VectorMatch(entry["id"], 1.0, entry["metadata"])]
        second = await client.post(
            "/api/query", json={"query": "private question"},
            headers={"Authorization": "Bearer test-key-b"},
        )
        assert second.status_code == 200
        assert second.json()["cache_hit"] == "none"
    assert llm.generate_resilient.await_count == 2


async def test_invalid_json_does_not_consume_quota(tenant_app):
    app, _, _, _, _ = tenant_app
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://strata.test"
    ) as client:
        response = await client.post(
            "/api/query", content="{", headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422
        assert (await client.post("/api/query", json={"query": "hello"})).status_code == 200


async def test_pre_upstream_failure_refunds_tokens_but_not_rpm(tenant_app):
    app, _, llm, _, _ = tenant_app
    llm.validate_chat_request = Mock(side_effect=UnsupportedChatRequest("unsupported options"))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://strata.test"
    ) as client:
        response = await client.post("/v1/chat/completions", json={
            "model": "cloud", "messages": [{"role": "user", "content": "Hi"}],
        })
    assert response.status_code == 400
    stored = await app.state.rate_limiter._redis.hgetall(bucket_key("public"))
    assert float(stored["tokens"]) == 10000
    assert float(stored["requests"]) < 1
    assert not any(key.startswith("reservation:") for key in stored)
    llm.chat_resilient.assert_not_awaited()


async def test_coalesced_requests_each_charge_delivered_tokens(tenant_app):
    app, settings, llm, _, _ = tenant_app
    app.state.rate_limiter = RateLimiter(app.state.rate_limiter._redis, 3, 10000)
    settings.rate_limit_requests_per_minute = 3

    async def delayed(request):
        await asyncio.sleep(0.05)
        return make_chat_completion(request.model, "answer", 2, 3)

    llm.chat_resilient.side_effect = delayed
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://strata.test"
    ) as client:
        body = {
            "model": "cloud", "messages": [{"role": "user", "content": "Hi"}], "tools": [],
        }
        responses = await asyncio.gather(*[
            client.post("/v1/chat/completions", json=body) for _ in range(3)
        ])
    assert all(response.status_code == 200 for response in responses)
    assert all("X-RateLimit-Remaining-Tokens" in response.headers for response in responses)
    stored = await app.state.rate_limiter._redis.hgetall(bucket_key("public"))
    assert 9985 <= float(stored["tokens"]) <= 10000
    assert float(stored["requests"]) < 1
    assert not any(key.startswith("reservation:") for key in stored)
    llm.chat_resilient.assert_awaited_once()
