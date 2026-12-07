import asyncio
import re
from collections.abc import AsyncGenerator

from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.completion_usage import CompletionUsage


class IncompleteStreamError(ValueError):
    """The upstream ended without complete choices; partial results must not be cached."""


def make_chunk(
    id_: str, model: str, created: int, choices: list[dict],
    usage: CompletionUsage | None = None,
) -> ChatCompletionChunk:
    body = {
        "id": id_, "object": "chat.completion.chunk", "created": created,
        "model": model, "choices": choices,
    }
    if usage is not None:
        body["usage"] = usage.model_dump()
    return ChatCompletionChunk.model_validate(body)


class StreamAccumulator:
    def __init__(self, expected_choices: int) -> None:
        self._expected_choices = expected_choices
        self._first: ChatCompletionChunk | None = None
        self._choices: dict[int, dict] = {}
        self._tools: dict[int, dict[int, dict]] = {}
        self._usage: CompletionUsage | None = None
        self._metadata: dict[str, str] = {}
        self.unsupported_fields: set[str] = set()

    def add(self, chunk: ChatCompletionChunk) -> None:
        if self._first is None:
            self._first = chunk
        elif chunk.id != self._first.id or chunk.model != self._first.model:
            raise IncompleteStreamError("Upstream changed completion identity within a stream")
        if chunk.usage is not None:
            self._usage = chunk.usage
        for name in ("system_fingerprint", "service_tier"):
            value = getattr(chunk, name)
            if value is not None:
                self._metadata[name] = value
        self.unsupported_fields.update(
            name for name, value in (chunk.model_extra or {}).items() if value is not None
        )
        for choice in chunk.choices:
            for prefix, model in (("choice", choice), ("delta", choice.delta)):
                self.unsupported_fields.update(
                    f"{prefix}.{name}" for name, value in (model.model_extra or {}).items()
                    if value is not None
                )
            target = self._choices.setdefault(choice.index, {
                "index": choice.index, "message": {"role": "assistant", "content": None},
                "finish_reason": None, "logprobs": None,
            })
            message = target["message"]
            if choice.logprobs is not None:
                if target["logprobs"] is None:
                    target["logprobs"] = {}
                for name in ("content", "refusal"):
                    values = getattr(choice.logprobs, name)
                    if values is not None:
                        target["logprobs"].setdefault(name, []).extend(
                            value.model_dump() for value in values
                        )
                self.unsupported_fields.update(
                    f"logprobs.{name}" for name, value in (choice.logprobs.model_extra or {}).items()
                    if value is not None
                )
            for name in ("content", "refusal"):
                value = getattr(choice.delta, name)
                if value is not None:
                    message[name] = (message.get(name) or "") + value
            if choice.delta.function_call is not None:
                function = message.setdefault("function_call", {"name": "", "arguments": ""})
                for name in ("name", "arguments"):
                    function[name] += getattr(choice.delta.function_call, name) or ""
            for tool in choice.delta.tool_calls or []:
                self.unsupported_fields.update(
                    f"delta.tool_calls.{name}" for name, value in (tool.model_extra or {}).items()
                    if value is not None
                )
                tools = self._tools.setdefault(choice.index, {})
                target_tool = tools.setdefault(tool.index, {
                    "id": "", "type": "function", "function": {"name": "", "arguments": ""},
                })
                if tool.id is not None:
                    target_tool["id"] += tool.id
                if tool.function is not None:
                    for name in ("name", "arguments"):
                        target_tool["function"][name] += getattr(tool.function, name) or ""
            if choice.finish_reason is not None:
                target["finish_reason"] = choice.finish_reason

    def completion(self) -> ChatCompletion:
        if self._first is None or set(self._choices) != set(range(self._expected_choices)):
            raise IncompleteStreamError("Upstream did not finish every requested choice")
        if any(choice["finish_reason"] is None for choice in self._choices.values()):
            raise IncompleteStreamError("Upstream ended before its finish event")
        for index, tools in self._tools.items():
            self._choices[index]["message"]["tool_calls"] = [tools[key] for key in sorted(tools)]
        return ChatCompletion.model_validate({
            "id": self._first.id, "object": "chat.completion", "model": self._first.model,
            "created": self._first.created,
            "choices": [self._choices[key] for key in sorted(self._choices)],
            "usage": self._usage.model_dump() if self._usage is not None else None,
            **self._metadata,
        })


async def replay_completion(
    completion: ChatCompletion, delay_seconds: float = 0.01
) -> AsyncGenerator[ChatCompletionChunk, None]:
    for choice in completion.choices:
        yield make_chunk(completion.id, completion.model, completion.created, [{
            "index": choice.index, "delta": {"role": "assistant"}, "finish_reason": None,
        }])
        pieces = re.findall(r"\s+|\S+\s*", choice.message.content or "")
        for offset in range(0, len(pieces), 4):
            yield make_chunk(completion.id, completion.model, completion.created, [{
                "index": choice.index, "delta": {"content": "".join(pieces[offset:offset + 4])},
                "finish_reason": None,
            }])
            await asyncio.sleep(delay_seconds)
        delta = {}
        if choice.message.tool_calls:
            delta["tool_calls"] = [
                {**tool.model_dump(exclude_none=True), "index": index}
                for index, tool in enumerate(choice.message.tool_calls)
            ]
        if choice.message.function_call is not None:
            delta["function_call"] = choice.message.function_call.model_dump()
        if choice.message.refusal is not None:
            delta["refusal"] = choice.message.refusal
        final = make_chunk(completion.id, completion.model, completion.created, [{
            "index": choice.index, "delta": delta, "finish_reason": choice.finish_reason,
            "logprobs": choice.logprobs.model_dump() if choice.logprobs is not None else None,
        }])
        final.system_fingerprint = completion.system_fingerprint
        final.service_tier = completion.service_tier
        yield final
    if completion.usage is not None:
        yield make_chunk(completion.id, completion.model, completion.created, [], completion.usage)
