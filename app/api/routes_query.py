from anthropic import APIConnectionError as AnthropicAPIConnectionError
from anthropic import APIStatusError as AnthropicAPIStatusError
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from openai import APIConnectionError, APIStatusError
from openai.types.chat import ChatCompletion

from app.adapters.llm.base import UnsupportedChatRequest, active_provider
from app.api.streaming import ChatStreamingResponse
from app.config import Settings, get_settings
from app.core.logging_config import get_logger
from app.core.models import (
    COLLECTION_PATTERN,
    ChatCompletionRequest,
    QueryRequest,
    QueryResponse,
    RagIngestRequest,
    RagIngestResponse,
)
from app.deps import (
    enforce_rate_limit,
    get_cache_orchestrator,
    reserve_rag_tokens,
    settle_rate_limit,
)
from app.services.cache_orchestrator import CacheOrchestrator

router = APIRouter(tags=["query"])
logger = get_logger(__name__)


@router.post(
    "/api/query",
    response_model=QueryResponse,
    dependencies=[Depends(enforce_rate_limit, scope="function")],
)
async def query(
    body: QueryRequest,
    request: Request,
    response: Response,
    orchestrator: CacheOrchestrator = Depends(get_cache_orchestrator),
) -> QueryResponse:
    result = await orchestrator.handle_query(body.query)
    await settle_rate_limit(request, response)
    response.headers["X-Strata-Provider"] = active_provider.get()
    return result


@router.post(
    "/v1/chat/completions",
    response_model=ChatCompletion,
    dependencies=[Depends(enforce_rate_limit, scope="request")],
)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    response: Response,
    orchestrator: CacheOrchestrator = Depends(get_cache_orchestrator),
    settings: Settings = Depends(get_settings),
    collection: str | None = Header(default=None, alias="X-Strata-Collection", pattern=COLLECTION_PATTERN),
) -> ChatCompletion | ChatStreamingResponse:
    if body.max_tokens is None and body.max_completion_tokens is None:
        body = body.model_copy(update={"max_tokens": settings.rate_limit_default_max_tokens})
    try:
        prepared = None
        if collection is not None:
            prepared = await orchestrator.prepare_rag(body, collection)
            await reserve_rag_tokens(request, response, prepared.added_token_cost)
        if body.stream:
            stream = await orchestrator.stream_chat_completion(body, prepared)
            response.headers["X-Strata-Provider"] = active_provider.get()
            include_usage = bool((body.stream_options or {}).get("include_usage", False))
            return ChatStreamingResponse(stream, request, response, include_usage)
        result = await orchestrator.handle_chat_completion(body, prepared)
        await settle_rate_limit(request, response)
        response.headers["X-Strata-Provider"] = active_provider.get()
        return result
    except UnsupportedChatRequest as exc:
        logger.warning("unsupported_chat_request", error=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (APIStatusError, AnthropicAPIStatusError) as exc:
        logger.warning("chat_provider_error", status_code=exc.status_code)
        raise HTTPException(
            status_code=exc.status_code,
            detail="Upstream chat provider rejected the request",
        ) from exc
    except (APIConnectionError, AnthropicAPIConnectionError) as exc:
        logger.error("chat_provider_unavailable", error=str(exc))
        raise HTTPException(status_code=502, detail="Upstream chat provider unavailable") from exc


@router.post(
    "/v1/rag/ingest", response_model=RagIngestResponse, status_code=201,
    dependencies=[Depends(enforce_rate_limit, scope="function")],
)
async def ingest(
    body: RagIngestRequest, request: Request, response: Response,
    orchestrator: CacheOrchestrator = Depends(get_cache_orchestrator),
) -> RagIngestResponse:
    result = await orchestrator.ingest_rag(body)
    await settle_rate_limit(request, response)
    return result
