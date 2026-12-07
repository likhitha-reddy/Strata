import hashlib
import json
from collections.abc import AsyncIterator

from fastapi import Depends, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.core.logging_config import get_logger
from app.core.models import (
    ChatCompletionRequest,
    QueryRequest,
    RagIngestRequest,
    estimate_chat_input_tokens,
)
from app.core.tenancy import TenantRequest, tenant_request
from app.services.cache_orchestrator import CacheOrchestrator
from app.services.rate_limiter import RateLimiter
from app.services.stats_service import StatsService
from app.services.ttl_pruner import TtlPruner

logger = get_logger(__name__)


def get_cache_orchestrator(request: Request) -> CacheOrchestrator:
    return request.app.state.cache_orchestrator


def get_stats_service(request: Request) -> StatsService:
    return request.app.state.stats_service


def get_ttl_pruner(request: Request) -> TtlPruner:
    return request.app.state.ttl_pruner


def _identify_tenant(request: Request, settings: Settings) -> str:
    headers = request.headers.getlist("authorization")
    if not headers:
        return "public"
    if len(headers) == 1:
        scheme, _, api_key = headers[0].partition(" ")
        if scheme.lower() == "bearer" and api_key and not any(c.isspace() for c in api_key):
            key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
            tenant = settings.tenant_api_key_hashes.get(key_hash)
            if tenant is not None:
                return tenant
    logger.warning("tenant_auth_rejected")
    raise HTTPException(
        status_code=401, detail="Invalid tenant API key", headers={"WWW-Authenticate": "Bearer"}
    )


async def enforce_rate_limit(
    request: Request, response: Response, settings: Settings = Depends(get_settings)
) -> AsyncIterator[None]:
    tenant = _identify_tenant(request, settings)
    try:
        data = await request.json()
        if request.url.path == "/api/query":
            body = QueryRequest.model_validate(data)
            token_cost = len(body.query.encode("utf-8")) + settings.rate_limit_default_max_tokens
        elif request.url.path == "/v1/rag/ingest":
            ingest = RagIngestRequest.model_validate(data)
            token_cost = sum(len(chunk.encode("utf-8")) for chunk in ingest.chunks)
        else:
            chat = ChatCompletionRequest.model_validate(data)
            output = chat.max_completion_tokens or chat.max_tokens or settings.rate_limit_default_max_tokens
            token_cost = estimate_chat_input_tokens(chat) + output * chat.n
    except ValidationError as exc:
        errors = [{**error, "loc": ("body", *error["loc"])} for error in exc.errors()]
        raise RequestValidationError(errors, body=data) from exc
    except json.JSONDecodeError as exc:
        raise RequestValidationError([{
            "type": "json_invalid", "loc": ("body", exc.pos),
            "msg": "JSON decode error", "input": {}, "ctx": {"error": exc.msg},
        }]) from exc

    limiter: RateLimiter = request.app.state.rate_limiter
    reservation = await limiter.check(tenant, token_cost, settings.tenant_rate_limits.get(tenant))
    response.headers.update(reservation.headers())
    accounting = TenantRequest(tenant)
    request.state.tenant_id = tenant
    request.state.rate_limit_reservation = reservation
    request.state.rate_limit_accounting = accounting
    request.state.rate_limit_settled = False
    context_token = tenant_request.set(accounting)
    try:
        yield
    finally:
        try:
            await settle_rate_limit(request, response)
        finally:
            tenant_request.reset(context_token)


async def settle_rate_limit(request: Request, response: Response) -> None:
    reservation = getattr(request.state, "rate_limit_reservation", None)
    if reservation is None or request.state.rate_limit_settled:
        return
    limiter: RateLimiter = request.app.state.rate_limiter
    accounting: TenantRequest = request.state.rate_limit_accounting
    response.headers.update(await limiter.settle(reservation, accounting.tokens_used))
    request.state.rate_limit_settled = True


async def reserve_rag_tokens(request: Request, response: Response, additional_tokens: int) -> None:
    reservation = getattr(request.state, "rate_limit_reservation", None)
    if reservation is None or additional_tokens == 0:
        return
    limiter: RateLimiter = request.app.state.rate_limiter
    updated = await limiter.extend(reservation, additional_tokens)
    request.state.rate_limit_reservation = updated
    response.headers.update(updated.headers())
