import json
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Annotated, Literal

from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

CacheHitType = Literal["exact", "semantic", "none"]
COLLECTION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"


@dataclass
class GatewayObservation:
    start: float = field(default_factory=time.perf_counter)
    cache_hit: CacheHitType = "none"
    latency_ms: float = 0.0

    def headers(self) -> dict[str, str]:
        if self.latency_ms == 0:
            self.latency_ms = (time.perf_counter() - self.start) * 1000
        return {
            "X-Strata-Cache-Status": {
                "exact": "L1-HIT", "semantic": "L2-HIT", "none": "MISS"
            }[self.cache_hit],
            "X-Strata-Latency-Ms": f"{self.latency_ms:.2f}",
        }


gateway_observation: ContextVar[GatewayObservation | None] = ContextVar(
    "strata_gateway_observation", default=None
)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)


class QueryResponse(BaseModel):
    answer: str
    cache_hit: CacheHitType
    similarity_score: float | None = None
    latency_ms: float
    source: str
    cost_saved_usd: float = 0.0


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[str, JsonValue] = Field(init=False)

    role: Literal["system", "developer", "user", "assistant", "tool", "function"]
    content: str | list[dict[str, JsonValue]] | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[str, JsonValue] = Field(init=False)

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = Field(default=False, strict=True)
    stream_options: dict[str, JsonValue] | None = None
    tools: list[dict[str, JsonValue]] | None = None
    max_tokens: int | None = Field(default=None, gt=0, le=2**31 - 1, strict=True)
    max_completion_tokens: int | None = Field(default=None, gt=0, le=2**31 - 1, strict=True)
    n: int = Field(default=1, gt=0, le=128, strict=True)

    @model_validator(mode="after")
    def validate_output_budget(self) -> "ChatCompletionRequest":
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("Specify max_tokens or max_completion_tokens, not both")
        return self

    @property
    def semantic_query(self) -> str | None:
        if len(self.messages) != 1 or "tools" in self.model_fields_set:
            return None
        message = self.messages[0]
        if message.role != "user" or not isinstance(message.content, str):
            return None
        if message.model_extra:
            return None
        return message.content


class RagIngestRequest(BaseModel):
    collection: str = Field(pattern=COLLECTION_PATTERN)
    chunks: list[Annotated[str, Field(min_length=1, max_length=16000)]] = Field(
        min_length=1, max_length=100
    )

    @model_validator(mode="after")
    def validate_chunks(self) -> "RagIngestRequest":
        if any(not chunk.strip() for chunk in self.chunks):
            raise ValueError("Document chunks must contain non-whitespace text")
        return self


class RagIngestResponse(BaseModel):
    collection: str
    ids: list[str]
    ingested: int


def estimate_chat_input_tokens(body: ChatCompletionRequest) -> int:
    prompt = {
        "messages": [
            message.model_dump(mode="json", exclude_unset=True) for message in body.messages
        ],
        "tools": body.tools,
    }
    return len(json.dumps(prompt, ensure_ascii=False).encode("utf-8"))


def make_chat_completion(
    model: str,
    text: str,
    input_tokens: int,
    output_tokens: int,
    finish_reason: Literal["stop", "length"] = "stop",
) -> ChatCompletion:
    return ChatCompletion.model_validate({
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    })
