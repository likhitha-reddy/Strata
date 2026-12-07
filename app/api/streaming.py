import json
from collections.abc import AsyncGenerator
from contextlib import aclosing

from anthropic import APIError as AnthropicAPIError
from fastapi import Request, Response
from openai import APIError
from redis.exceptions import RedisError
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from app.core.chat_stream import IncompleteStreamError
from app.core.logging_config import get_logger
from app.deps import settle_rate_limit
from app.services.cache_orchestrator import ChatStream

logger = get_logger(__name__)


class ChatStreamingResponse(StreamingResponse):
    def __init__(
        self, stream: ChatStream, request: Request, response: Response, include_usage: bool
    ) -> None:
        self._stream = stream
        self._request = request
        self._response = response
        super().__init__(
            self._events(include_usage), media_type="text/event-stream",
            headers={**dict(response.headers), "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def _events(self, include_usage: bool) -> AsyncGenerator[str, None]:
        try:
            async with aclosing(self._stream.chunks) as chunks:
                async for chunk in chunks:
                    if chunk.choices or include_usage:
                        yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
            yield "data: [DONE]\n\n"
        except (APIError, AnthropicAPIError, RedisError, IncompleteStreamError) as exc:
            logger.error("chat_stream_failed", error_type=type(exc).__name__)
            error = {
                "error": {
                    "message": "Gateway stream failed; retry the request",
                    "type": "gateway_stream_error",
                    "code": type(exc).__name__,
                }
            }
            yield f"data: {json.dumps(error)}\n\n"
            yield "data: [DONE]\n\n"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self._stream.aclose()
            finally:
                await settle_rate_limit(self._request, self._response)
