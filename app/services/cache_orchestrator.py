import json
import time
import uuid

from openai.types.chat import ChatCompletion
from redis.asyncio import Redis

from app.adapters.embeddings.base import EmbeddingProvider
from app.adapters.llm.base import LLMProvider, active_provider
from app.adapters.vector_store.base import VectorStoreAdapter
from app.core.logging_config import get_logger
from app.core.models import CacheHitType, ChatCompletionRequest, QueryResponse
from app.core.normalization import digest, normalize
from app.core.pricing import estimate_cost_usd
from app.core.resilience import call_embedding_resilient
from app.core.tenancy import tenant_request
from app.services.coalescer import Coalescer
from app.services.stats_service import StatsService

logger = get_logger(__name__)

L1_KEY_PREFIX = "cache:exact:"
VALID_KEY_PREFIX = "cache:valid:"
STALE_CANDIDATES_KEY = "cache:stale_candidates"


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

    async def handle_query(self, query: str) -> QueryResponse:
        response, _ = await self._handle_request(query)
        return response

    async def handle_chat_completion(self, request: ChatCompletionRequest) -> ChatCompletion:
        self._llm.validate_chat_request(request)
        query = request.semantic_query
        if query is None:
            query = json.dumps(
                [message.model_dump(mode="json") for message in request.messages],
                sort_keys=True,
            )
        _, payload = await self._handle_request(query, request)
        return ChatCompletion.model_validate_json(payload["completion"])

    async def _handle_request(
        self, query: str, chat_request: ChatCompletionRequest | None = None
    ) -> tuple[QueryResponse, dict]:
        start = time.perf_counter()
        active_provider.set(self._llm.provider_name)
        normalized = normalize(query)
        semantic_scope = None
        allow_semantic = True
        if chat_request is None:
            query_digest = digest(normalized)
        else:
            body = chat_request.model_dump(mode="json", exclude_unset=True)
            query_digest = digest("chat:" + json.dumps(body, sort_keys=True, separators=(",", ":")))
            allow_semantic = chat_request.semantic_query is not None
            scope = {key: value for key, value in body.items() if key != "messages"}
            semantic_scope = digest(json.dumps(scope, sort_keys=True, separators=(",", ":")))
        l1_key = f"{L1_KEY_PREFIX}{query_digest}"
        accounting = tenant_request.get()
        if accounting is not None and accounting.tenant_id != "public":
            tenant_scope = digest(accounting.tenant_id)
            query_digest = digest(f"tenant:{tenant_scope}:{query_digest}")
            l1_key = f"{L1_KEY_PREFIX}{query_digest}"
            semantic_scope = digest(f"tenant:{tenant_scope}:{semantic_scope}")

        cached_raw = await self._redis.get(l1_key)
        if cached_raw is not None:
            payload = json.loads(cached_raw)
            return await self._respond(
                payload["answer"], "exact", None, start, "l1_redis", normalized, payload
            )

        embedding = None
        matches = []
        if allow_semantic:
            embedding = await call_embedding_resilient(self._embedder.embed_text, query)
            matches = await self._vector_store.query(embedding, top_k=1)
        if (
            matches
            and matches[0].score >= self._similarity_threshold
            and matches[0].metadata.get("semantic_scope") == semantic_scope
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
                await self._redis.set(l1_key, json.dumps(payload), ex=self._l1_ttl_seconds)
                return await self._respond(
                    payload["answer"],
                    "semantic",
                    best.score,
                    start,
                    "l2_vector_store",
                    normalized,
                    payload,
                )
            # Stale: matched, but past its validity window. Don't serve it --
            # queue for the background pruner and fall through to a full miss.
            await self._redis.sadd(STALE_CANDIDATES_KEY, best.id)

        return await self._handle_miss(
            query, normalized, l1_key, query_digest, embedding, start, chat_request, semantic_scope
        )

    async def _handle_miss(
        self,
        query: str,
        normalized: str,
        l1_key: str,
        query_digest: str,
        embedding: list[float] | None,
        start: float,
        chat_request: ChatCompletionRequest | None = None,
        semantic_scope: str | None = None,
    ) -> tuple[QueryResponse, dict]:
        token = await self._coalescer.try_become_leader(query_digest)
        if token is None:
            coalesced_raw = await self._coalescer.wait_for_result(l1_key)
            if coalesced_raw is not None:
                payload = json.loads(coalesced_raw)
                return await self._respond(
                    payload["answer"], "none", None, start, "coalesced", normalized, payload
                )
            # Safety valve: the leader never finished in time. Proceed as
            # our own leader rather than waiting forever.
            token = await self._coalescer.try_become_leader(query_digest)

        try:
            accounting = tenant_request.get()
            if accounting is not None:
                accounting.tokens_used = None
            if chat_request is None:
                llm_response = await self._llm.generate_resilient(query)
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
            await self._redis.set(l1_key, json.dumps(payload), ex=self._l1_ttl_seconds)
            if embedding is not None:
                entry_id = str(uuid.uuid4())
                metadata = {
                    **payload, "normalized_query": normalized, "created_at": time.time()
                }
                if semantic_scope is not None:
                    metadata["semantic_scope"] = semantic_scope
                await self._vector_store.upsert(
                    id=entry_id, embedding=embedding, metadata=metadata
                )
                await self._redis.set(
                    f"{VALID_KEY_PREFIX}{entry_id}", "1", ex=self._l2_stale_after_seconds
                )
            return await self._respond(
                payload["answer"],
                "none",
                None,
                start,
                f"llm_{payload['model']}",
                normalized,
                payload,
            )
        finally:
            if token is not None:
                await self._coalescer.release(query_digest, token)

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
