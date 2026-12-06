import time
import uuid
from typing import Literal

from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ConfigDict, Field, JsonValue

CacheHitType = Literal["exact", "semantic", "none"]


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
    stream: Literal[False] = False
    tools: list[dict[str, JsonValue]] | None = None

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
