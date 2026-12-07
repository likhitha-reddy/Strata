from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator
from redis.asyncio import Redis

from app.adapters.embeddings.factory import get_embedding_provider
from app.adapters.llm.factory import get_llm_provider
from app.adapters.vector_store.factory import get_vector_store_adapter
from app.api import routes_admin, routes_health, routes_query, routes_stats
from app.config import get_settings
from app.core.circuit_breaker import CircuitBreakerOpenError
from app.core.gateway_headers import GatewayHeadersMiddleware
from app.core.logging_config import RequestIDMiddleware, configure_logging, get_logger
from app.core.models import GatewayObservation
from app.services.cache_orchestrator import CacheOrchestrator
from app.services.coalescer import Coalescer
from app.services.rate_limiter import RateLimiter
from app.services.stats_service import StatsService
from app.services.ttl_pruner import TtlPruner

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info(
        "startup",
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        vector_store_provider=settings.vector_store_provider,
    )

    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    embedder = get_embedding_provider(settings)
    vector_store = get_vector_store_adapter(settings)
    await vector_store.ensure_ready(embedder.dimension)
    llm = get_llm_provider(settings)
    stats_service = StatsService(redis)
    coalescer = Coalescer(
        redis,
        lock_ttl_ms=settings.coalesce_lock_ttl_ms,
        poll_interval_ms=settings.coalesce_poll_interval_ms,
        wait_timeout_seconds=settings.coalesce_wait_timeout_seconds,
    )
    rate_limiter = RateLimiter(
        redis, settings.rate_limit_requests_per_minute, settings.rate_limit_tokens_per_minute
    )
    ttl_pruner = TtlPruner(
        redis,
        vector_store,
        interval_seconds=300,
        stale_after_seconds=settings.l2_stale_after_seconds,
    )
    ttl_pruner.start()

    app.state.redis = redis
    app.state.embedder = embedder
    app.state.vector_store = vector_store
    app.state.llm = llm
    app.state.stats_service = stats_service
    app.state.rate_limiter = rate_limiter
    app.state.ttl_pruner = ttl_pruner
    app.state.cache_orchestrator = CacheOrchestrator(
        redis=redis,
        vector_store=vector_store,
        embedder=embedder,
        llm=llm,
        stats=stats_service,
        coalescer=coalescer,
        similarity_threshold=settings.semantic_similarity_threshold,
        l1_ttl_seconds=settings.l1_ttl_seconds,
        l2_stale_after_seconds=settings.l2_stale_after_seconds,
    )

    yield

    await ttl_pruner.stop()
    await app.state.cache_orchestrator.aclose()
    await redis.aclose()
    logger.info("shutdown")


app = FastAPI(
    title=settings.app_name,
    description="Multi-Tier Semantic LLM Gateway & Fault-Tolerant Proxy",
    lifespan=lifespan,
)
app.add_middleware(RequestIDMiddleware)
app.add_middleware(GatewayHeadersMiddleware)


@app.exception_handler(CircuitBreakerOpenError)
async def circuit_breaker_open_handler(request: Request, exc: CircuitBreakerOpenError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def server_error_handler(request: Request, exc: Exception):
    logger.error("unhandled_request_error", exc_info=(type(exc), exc, exc.__traceback__))
    observation = getattr(request.state, "strata_observation", None)
    if not isinstance(observation, GatewayObservation):
        observation = GatewayObservation()
    return PlainTextResponse("Internal Server Error", status_code=500, headers=observation.headers())


app.include_router(routes_health.router)
app.include_router(routes_query.router)
app.include_router(routes_stats.router)
app.include_router(routes_admin.router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

Instrumentator().instrument(app).expose(app, endpoint="/metrics")
