import asyncio
import json
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass

from openai.types.chat import ChatCompletion, ChatCompletionChunk
from redis.asyncio import Redis

from app.adapters.embeddings.base import EmbeddingProvider
from app.adapters.llm.base import LLMProvider, active_provider, open_chat_stream
from app.adapters.vector_store.base import VectorStoreAdapter
from app.core.chat_stream import StreamAccumulator, replay_completion
from app.core.logging_config import get_logger
from app.core.models import (
    CacheHitType,
    ChatCompletionRequest,
    QueryResponse,
    RagIngestRequest,
    RagIngestResponse,
    gateway_observation,
)
from app.core.normalization import digest, normalize
from app.core.pricing import estimate_cost_usd
from app.core.resilience import call_embedding_resilient
from app.core.tenancy import tenant_request
from app.services.coalescer import Coalescer
from app.services.rag_service import PreparedChat, RagService
from app.services.stats_service import StatsService

logger = get_logger(__name__)

L1_KEY_PREFIX = "cache:exact:"
VALID_KEY_PREFIX = "cache:valid:"
STALE_CANDIDATES_KEY = "cache:stale_candidates"


@dataclass
class QueryPlan:
    query: str
    normalized: str
    l1_key: str
    query_digest: str
    start: float
    semantic_scope: str | None
    allow_semantic: bool
    embedding: list[float] | None = None


@dataclass
class ChatStream:
    chunks: AsyncGenerator[ChatCompletionChunk, None]
    cleanup: Callable[[], Awaitable[None]] | None = None

    async def aclose(self) -> None:
        try:
            await self.chunks.aclose()
        finally:
            if self.cleanup is not None:
                await self.cleanup()


class CacheOrchestrator:
    """The request lifecycle: L1 Redis exact match -> L2 vector semantic
    match -> request coalescing -> LLM on a full miss, with write-back to
    both cache layers and a single stats-recording call site so every
    branch reports consistently.

    Chat requests hash the full payload. Only single user-text requests
    without tools participate in L2; model/options scope isolates their
    semantic entries from other chat requests and the legacy query API.

    L2 staleness: Redis's `cache:valid:{id}` key (not the vector DB) is the
    source of truth for whether an L2 entry is still fresh. A semantic
    match past its validity window is not served -- it's queued for the
    background TtlPruner and treated as a full miss instead.
    """

    def __init__(
        self,
        redis: Redis,
        vector_store: VectorStoreAdapter,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
        stats: StatsService,
        coalescer: Coalescer,
        similarity_threshold: float,
        l1_ttl_seconds: int,
        l2_stale_after_seconds: int,
    ) -> None:
        self._redis = redis
        self._vector_store = vector_store
        self._embedder = embedder
        self._llm = llm
        self._stats = stats
        self._coalescer = coalescer
        self._similarity_threshold = similarity_threshold
        self._l1_ttl_seconds = l1_ttl_seconds
        self._l2_stale_after_seconds = l2_stale_after_seconds
        self._rag = RagService(redis, vector_store, embedder)
        self._cache_write_tasks: set[asyncio.Task[None]] = set()

    async def handle_query(self, query: str) -> QueryResponse:
        response, _ = await self._handle_request(query)
        return response

    async def prepare_rag(self, request: ChatCompletionRequest, collection: str) -> PreparedChat:
        return await self._rag.prepare(request, collection)

    async def ingest_rag(self, request: RagIngestRequest) -> RagIngestResponse:
        return await self._rag.ingest(request)

    async def handle_chat_completion(
        self, request: ChatCompletionRequest, prepared: PreparedChat | None = None
    ) -> ChatCompletion:
        prepared = prepared or await self._rag.prepare(request, None)
        request = prepared.request
        self._llm.validate_chat_request(request)
        _, payload = await self._handle_request(prepared.query, request, prepared)
        return ChatCompletion.model_validate_json(payload["completion"])

    def _plan(
        self, query: str, chat_request: ChatCompletionRequest | None = None,
        prepared: PreparedChat | None = None,
    ) -> QueryPlan:
        observation = gateway_observation.get()
        start = observation.start if observation is not None else time.perf_counter()
        active_provider.set(self._llm.provider_name)
        normalized = normalize(query)
        semantic_scope = None
        allow_semantic = True
        if chat_request is None:
            query_digest = digest(normalized)
        else:
            body = chat_request.model_dump(mode="json", exclude_unset=True)
            body.pop("stream", None)
            body.pop("stream_options", None)
            if prepared is not None and prepared.context_fingerprint is not None:
                body["rag_context"] = prepared.context_fingerprint
            query_digest = digest("chat:" + json.dumps(body, sort_keys=True, separators=(",", ":")))
            allow_semantic = (
                prepared.semantic_allowed if prepared is not None else chat_request.semantic_query is not None
            )
            scope = {key: value for key, value in body.items() if key != "messages"}
            semantic_scope = digest(json.dumps(scope, sort_keys=True, separators=(",", ":")))
        l1_key = f"{L1_KEY_PREFIX}{query_digest}"
        accounting = tenant_request.get()
        if accounting is not None and accounting.tenant_id != "public":
            tenant_scope = digest(accounting.tenant_id)
            query_digest = digest(f"tenant:{tenant_scope}:{query_digest}")
            l1_key = f"{L1_KEY_PREFIX}{query_digest}"
            semantic_scope = digest(f"tenant:{tenant_scope}:{semantic_scope}")
        return QueryPlan(
            query, normalized, l1_key, query_digest, start, semantic_scope, allow_semantic
        )

    async def _lookup(
        self, plan: QueryPlan, chat_request: ChatCompletionRequest | None
    ) -> tuple[dict, CacheHitType, float | None] | None:
        cached_raw = await self._redis.get(plan.l1_key)
        if cached_raw is not None:
            payload = json.loads(cached_raw)
            return payload, "exact", None

        matches = []
        if plan.allow_semantic:
            plan.embedding = await call_embedding_resilient(self._embedder.embed_text, plan.query)
            matches = await self._vector_store.query(plan.embedding, top_k=1)
        if (
            matches
            and matches[0].score >= self._similarity_threshold
            and matches[0].metadata.get("semantic_scope") == plan.semantic_scope
        ):
            best = matches[0]
            if await self._redis.exists(f"{VALID_KEY_PREFIX}{best.id}"):
                payload = {
                    "answer": best.metadata.get("answer", ""),
                    "model": best.metadata.get("model", "unknown"),
                    "input_tokens": best.metadata.get("input_tokens", 0),
                    "output_tokens": best.metadata.get("output_tokens", 0),
                    "provider": best.metadata.get("provider", "unknown"),
                    "tokens_known": best.metadata.get("tokens_known", False),
                }
                if chat_request is not None:
                    payload["completion"] = best.metadata["completion"]
                await self._redis.set(plan.l1_key, json.dumps(payload), ex=self._l1_ttl_seconds)
                return payload, "semantic", best.score
            # Stale: matched, but past its validity window. Don't serve it --
            # queue for the background pruner and fall through to a full miss.
            await self._redis.sadd(STALE_CANDIDATES_KEY, best.id)
        return None

    async def _handle_request(
        self, query: str, chat_request: ChatCompletionRequest | None = None,
        prepared: PreparedChat | None = None,
    ) -> tuple[QueryResponse, dict]:
        plan = self._plan(query, chat_request, prepared)
        cached = await self._lookup(plan, chat_request)
        if cached is not None:
            payload, hit, score = cached
            return await self._respond(
                payload["answer"], hit, score, plan.start,
                "l1_redis" if hit == "exact" else "l2_vector_store", plan.normalized, payload,
            )
        return await self._handle_miss(plan, chat_request)

    async def _handle_miss(
        self,
        plan: QueryPlan,
        chat_request: ChatCompletionRequest | None = None,
    ) -> tuple[QueryResponse, dict]:
        token = await self._coalescer.try_become_leader(plan.query_digest)
        if token is None:
            coalesced_raw = await self._coalescer.wait_for_result(plan.l1_key)
            if coalesced_raw is not None:
                payload = json.loads(coalesced_raw)
                return await self._respond(
                    payload["answer"], "none", None, plan.start, "coalesced", plan.normalized, payload
                )
            # Safety valve: the leader never finished in time. Proceed as
            # our own leader rather than waiting forever.
            token = await self._coalescer.try_become_leader(plan.query_digest)

        try:
            accounting = tenant_request.get()
            if accounting is not None:
                accounting.tokens_used = None
            if chat_request is None:
                llm_response = await self._llm.generate_resilient(plan.query)
                payload = {
                    "answer": llm_response.text,
                    "model": llm_response.model,
                    "input_tokens": llm_response.input_tokens or 0,
                    "output_tokens": llm_response.output_tokens or 0,
                    "tokens_known": (
                        llm_response.input_tokens is not None and llm_response.output_tokens is not None
                    ),
                }
            else:
                completion = await self._llm.chat_resilient(chat_request)
                usage = completion.usage
                payload = {
                    "answer": completion.choices[0].message.content or "",
                    "model": completion.model,
                    "input_tokens": usage.prompt_tokens if usage else 0,
                    "output_tokens": usage.completion_tokens if usage else 0,
                    "completion": completion.model_dump_json(),
                    "tokens_known": usage is not None,
                }

            self._record_token_usage(payload)
            payload["provider"] = active_provider.get()
            await self._write_back(plan, payload)
            return await self._respond(
                payload["answer"],
                "none",
                None,
                plan.start,
                f"llm_{payload['model']}",
                plan.normalized,
                payload,
            )
        finally:
            if token is not None:
                await self._coalescer.release(plan.query_digest, token)

    async def _write_back(self, plan: QueryPlan, payload: dict) -> None:
        await self._redis.set(plan.l1_key, json.dumps(payload), ex=self._l1_ttl_seconds)
        if plan.embedding is not None:
            entry_id = str(uuid.uuid4())
            metadata = {
                **payload, "normalized_query": plan.normalized, "created_at": time.time()
            }
            if plan.semantic_scope is not None:
                metadata["semantic_scope"] = plan.semantic_scope
            await self._vector_store.upsert(
                id=entry_id, embedding=plan.embedding, metadata=metadata
            )
            await self._redis.set(
                f"{VALID_KEY_PREFIX}{entry_id}", "1", ex=self._l2_stale_after_seconds
            )

    async def stream_chat_completion(
        self, request: ChatCompletionRequest, prepared: PreparedChat | None = None
    ) -> ChatStream:
        prepared = prepared or await self._rag.prepare(request, None)
        request = prepared.request
        self._llm.validate_chat_request(request)
        plan = self._plan(prepared.query, request, prepared)
        cached = await self._lookup(plan, request)
        if cached is not None:
            payload, hit, score = cached
            await self._respond(
                payload["answer"], hit, score, plan.start,
                "l1_redis" if hit == "exact" else "l2_vector_store", plan.normalized, payload,
            )
            return ChatStream(replay_completion(ChatCompletion.model_validate_json(payload["completion"])))
        token = await self._coalescer.try_become_leader(plan.query_digest)
        if token is None:
            raw = await self._coalescer.wait_for_result(plan.l1_key)
            if raw is not None:
                payload = json.loads(raw)
                await self._respond(
                    payload["answer"], "none", None, plan.start, "coalesced", plan.normalized, payload
                )
                return ChatStream(replay_completion(ChatCompletion.model_validate_json(payload["completion"])))
            token = await self._coalescer.try_become_leader(plan.query_digest)
        opened = False
        try:
            accounting = tenant_request.get()
            if accounting is not None:
                accounting.tokens_used = None
            first, source = await open_chat_stream(lambda: self._llm.stream_resilient(request))
            opened = True
        finally:
            if not opened and token is not None:
                await self._coalescer.release(plan.query_digest, token)
        observation = gateway_observation.get()
        if observation is not None:
            observation.cache_hit = "none"
            observation.latency_ms = (time.perf_counter() - plan.start) * 1000
        provider = active_provider.get()
        write_started = False

        async def emit() -> AsyncGenerator[ChatCompletionChunk, None]:
            nonlocal write_started
            accumulator = StreamAccumulator(request.n)
            try:
                async with aclosing(source):
                    accumulator.add(first)
                    yield first
                    async for chunk in source:
                        accumulator.add(chunk)
                        yield chunk
                completion = accumulator.completion()
                usage = completion.usage
                payload = {
                    "answer": completion.choices[0].message.content or "",
                    "model": completion.model,
                    "input_tokens": usage.prompt_tokens if usage else 0,
                    "output_tokens": usage.completion_tokens if usage else 0,
                    "tokens_known": usage is not None,
                    "completion": completion.model_dump_json(),
                    "provider": provider,
                }
                self._record_token_usage(payload)
                if accumulator.unsupported_fields:
                    logger.warning(
                        "stream_cache_bypassed", unsupported_fields=sorted(accumulator.unsupported_fields)
                    )
                    await self._respond(
                        payload["answer"], "none", None, plan.start, f"llm_{payload['model']}",
                        plan.normalized, payload,
                    )
                    return
                task = asyncio.create_task(self._persist_stream(plan, payload, token))
                self._cache_write_tasks.add(task)
                task.add_done_callback(self._cache_write_done)
                write_started = True
                await asyncio.shield(task)
            finally:
                if not write_started and token is not None:
                    await self._coalescer.release(plan.query_digest, token)

        async def cleanup() -> None:
            await source.aclose()
            if not write_started and token is not None:
                await self._coalescer.release(plan.query_digest, token)

        return ChatStream(emit(), cleanup)

    async def _persist_stream(self, plan: QueryPlan, payload: dict, token: str | None) -> None:
        try:
            await self._write_back(plan, payload)
            await self._respond(
                payload["answer"], "none", None, plan.start, f"llm_{payload['model']}",
                plan.normalized, payload,
            )
        finally:
            if token is not None:
                await self._coalescer.release(plan.query_digest, token)

    def _cache_write_done(self, task: asyncio.Task[None]) -> None:
        self._cache_write_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error("stream_cache_write_failed", error_type=type(task.exception()).__name__)

    async def aclose(self) -> None:
        if self._cache_write_tasks:
            await asyncio.gather(*tuple(self._cache_write_tasks))

    async def _respond(
        self,
        answer: str,
        cache_hit: CacheHitType,
        similarity_score: float | None,
        start: float,
        source: str,
        normalized_query: str,
        payload: dict,
    ) -> tuple[QueryResponse, dict]:
        latency_ms = (time.perf_counter() - start) * 1000
        observation = gateway_observation.get()
        if observation is not None:
            observation.cache_hit = cache_hit
            observation.latency_ms = latency_ms
        active_provider.set(payload.get("provider", "unknown"))
        self._record_token_usage(payload)
        cost_saved_usd = 0.0
        if cache_hit in ("exact", "semantic"):
            cost_saved_usd = estimate_cost_usd(
                payload.get("model", "unknown"),
                payload.get("input_tokens", 0),
                payload.get("output_tokens", 0),
            )
        logger.info(
            "query_handled",
            cache_hit=cache_hit,
            similarity_score=similarity_score,
            latency_ms=round(latency_ms, 2),
            source=source,
            cost_saved_usd=cost_saved_usd,
        )
        await self._stats.record_outcome(
            cache_hit=cache_hit,
            latency_ms=latency_ms,
            normalized_query=normalized_query,
            model=payload.get("model", "unknown"),
            input_tokens=payload.get("input_tokens", 0),
            output_tokens=payload.get("output_tokens", 0),
            source=source,
        )
        return QueryResponse(
            answer=answer,
            cache_hit=cache_hit,
            similarity_score=similarity_score,
            latency_ms=latency_ms,
            source=source,
            cost_saved_usd=cost_saved_usd,
        ), payload

    @staticmethod
    def _record_token_usage(payload: dict) -> None:
        accounting = tenant_request.get()
        if accounting is not None:
            accounting.tokens_used = (
                payload["input_tokens"] + payload["output_tokens"]
                if payload.get("tokens_known", False) else None
            )
