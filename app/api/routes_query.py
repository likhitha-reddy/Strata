from fastapi import APIRouter, Depends, HTTPException
from openai import APIConnectionError, APIStatusError
from openai.types.chat import ChatCompletion

from app.adapters.llm.base import UnsupportedChatRequest
from app.core.logging_config import get_logger
from app.core.models import ChatCompletionRequest, QueryRequest, QueryResponse
from app.deps import enforce_rate_limit, get_cache_orchestrator
from app.services.cache_orchestrator import CacheOrchestrator

router = APIRouter(tags=["query"])
logger = get_logger(__name__)


@router.post("/api/query", response_model=QueryResponse, dependencies=[Depends(enforce_rate_limit)])
async def query(
    body: QueryRequest,
    orchestrator: CacheOrchestrator = Depends(get_cache_orchestrator),
) -> QueryResponse:
    return await orchestrator.handle_query(body.query)


@router.post(
    "/v1/chat/completions",
    response_model=ChatCompletion,
    dependencies=[Depends(enforce_rate_limit)],
)
async def chat_completions(
    body: ChatCompletionRequest,
    orchestrator: CacheOrchestrator = Depends(get_cache_orchestrator),
) -> ChatCompletion:
    try:
        return await orchestrator.handle_chat_completion(body)
    except UnsupportedChatRequest as exc:
        logger.warning("unsupported_chat_request", error=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except APIStatusError as exc:
        logger.warning("chat_provider_error", status_code=exc.status_code)
        raise HTTPException(
            status_code=exc.status_code,
            detail="Upstream chat provider rejected the request",
        ) from exc
    except APIConnectionError as exc:
        logger.error("chat_provider_unavailable", error=str(exc))
        raise HTTPException(status_code=502, detail="Upstream chat provider unavailable") from exc
