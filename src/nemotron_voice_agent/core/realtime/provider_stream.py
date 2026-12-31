# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Normalize OpenAI Chat tool fragments before framework parsers consume them."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta, ChoiceDeltaToolCall
from pydantic import ValidationError


class ProviderFailure(RuntimeError):
    """A provider failure with a safe, client-visible error code."""

    def __init__(self, code: str, message: str) -> None:
        """Preserve diagnostic text suitable for the Realtime API."""
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ProviderDeadlines:
    """Independent budgets for provider startup, output, and terminal drain."""

    first_output: float = 20
    output_idle: float = 15
    terminal_drain: float = 2


DEFAULT_PROVIDER_DEADLINES = ProviderDeadlines()
ReasoningSummarySink = Callable[[str, str | None], Awaitable[None]]
_TOOL_TERMINALS = frozenset({"tool_calls", "function_call"})
_TERMINAL_REASONS = _TOOL_TERMINALS | {"stop", "length", "content_filter"}
_INCOMPLETE_STREAM = "provider_stream_incomplete"
_MALFORMED_USAGE = "_realtime_malformed_usage"
_TIMEOUT_MESSAGES = {
    "first_output": "The model did not start producing output before the deadline.",
    "output_idle": "The model stopped producing new output before finishing.",
    "terminal_drain": "The model did not close its stream after the terminal chunk.",
}


class RealtimeProviderClient(AsyncOpenAI):
    """Preserve wire validation information that the SDK may coerce away."""

    def _process_response_data(self, *, data: object, cast_to: type, response: Any) -> Any:
        malformed_usage = False
        if cast_to is ChatCompletionChunk and isinstance(data, dict):
            if (usage := data.get("usage")) is not None:
                malformed_usage = not _valid_usage(usage)
            if isinstance(choices := data.get("choices"), list):
                for choice in choices:
                    if not isinstance(choice, dict) or not isinstance(delta := choice.get("delta"), dict):
                        continue
                    if isinstance(calls := delta.get("tool_calls"), list):
                        for call in calls:
                            if isinstance(call, dict) and type(call.get("index")) is not int:
                                call["index"] = -1
        result = super()._process_response_data(data=data, cast_to=cast_to, response=response)
        if malformed_usage and isinstance(result, ChatCompletionChunk):
            setattr(result, _MALFORMED_USAGE, True)
        return result


@dataclass(slots=True)
class ProviderOutcome:
    """Record what the provider actually returned for this turn."""

    finish_reason: str | None = None
    saw_text: bool = False
    saw_tool: bool = False
    finished: bool = False
    failure: ProviderFailure | None = None
    deadlines: ProviderDeadlines = field(default_factory=lambda: DEFAULT_PROVIDER_DEADLINES)
    _phase: str = field(default="first_output", init=False, repr=False)
    _deadline: float | None = field(default=None, init=False, repr=False)

    def _start_phase(self, phase: str) -> None:
        self._phase = phase
        self._deadline = asyncio.get_running_loop().time() + getattr(self.deadlines, phase)

    def advance_output(self) -> None:
        """Renew the progress budget for model data, keeping the terminal limit absolute."""
        if self._phase != "terminal_drain":
            self._start_phase("output_idle")

    def begin_terminal_drain(self) -> None:
        """Bound wait time for trailing usage and stream closure."""
        if self._phase != "terminal_drain":
            self._start_phase("terminal_drain")

    @asynccontextmanager
    async def waiting(self) -> AsyncIterator[None]:
        """Apply the current provider budget without extending it for heartbeat bytes."""
        if self._deadline is None:
            self._start_phase("first_output")
        assert self._deadline is not None
        timeout = asyncio.timeout_at(self._deadline)
        try:
            async with timeout:
                if asyncio.get_running_loop().time() >= self._deadline:
                    raise TimeoutError
                yield
        except TimeoutError as exc:
            if timeout.expired() or asyncio.get_running_loop().time() >= self._deadline:
                self.failure = ProviderFailure("provider_timeout", _TIMEOUT_MESSAGES[self._phase])
                raise self.failure from exc
            raise


@dataclass(slots=True)
class _ToolFragments:
    call_id: str = ""
    names: list[str] = field(default_factory=list)
    arguments: list[str] = field(default_factory=list)

    def add(self, fragment: ChoiceDeltaToolCall) -> None:
        if fragment.type not in (None, "function"):
            raise ValueError("Model requested an unsupported tool type")
        if fragment.id:
            if self.call_id and self.call_id != fragment.id:
                raise ValueError("Model changed a streamed tool call ID")
            self.call_id = fragment.id
        if fragment.function is not None:
            if fragment.function.name:
                self.names.append(fragment.function.name)
            if fragment.function.arguments:
                self.arguments.append(fragment.function.arguments)

    def complete(self, index: int, has_tool: Callable[[str], bool]) -> ChoiceDeltaToolCall:
        name = "".join(self.names)
        if not self.call_id or not name or not has_tool(name):
            raise ValueError("Model requested an unavailable tool or omitted its ID")
        arguments = "".join(self.arguments)
        if not arguments:
            raise ProviderFailure(_INCOMPLETE_STREAM, "The model omitted the tool call arguments.")
        try:
            decoded = json.loads(arguments)
            json.dumps(decoded, allow_nan=False)
        except ValueError as exc:
            raise ValueError("Model returned invalid tool arguments") from exc
        if not isinstance(decoded, dict):
            raise ValueError("Model tool arguments must be a JSON object")
        return ChoiceDeltaToolCall(
            index=index, id=self.call_id, type="function", function={"name": name, "arguments": arguments}
        )


async def _bounded_chunks(
    stream: AsyncIterator[ChatCompletionChunk], outcome: ProviderOutcome
) -> AsyncIterator[ChatCompletionChunk]:
    iterator = aiter(stream)
    while True:
        try:
            async with outcome.waiting():
                chunk = await anext(iterator)
        except StopAsyncIteration:
            return
        except ProviderFailure as exc:
            if outcome.finish_reason is None or exc.code != "provider_timeout":
                raise
            outcome.failure = None
            return
        yield chunk


def _has_output_progress(delta: ChoiceDelta) -> bool:
    return bool(
        (delta.content or "").strip()
        or delta.refusal
        or getattr(delta, "audio", None)
        or any(
            fragment.id or (fragment.function and (fragment.function.name or fragment.function.arguments))
            for fragment in delta.tool_calls or ()
        )
    )


def _displayable_summary(delta: ChoiceDelta) -> str | None:
    """Use only the provider field designated for displayable summaries."""
    summary = getattr(delta, "reasoning_summary", None)
    if not isinstance(summary, str) or not summary:
        return None
    try:
        summary.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return summary


def _authorize_calls(
    calls: dict[int, _ToolFragments],
    tool_choice: str | dict[str, Any] | None,
    parallel_tool_calls: bool | None,
) -> None:
    if calls and tool_choice == "none":
        raise ProviderFailure("provider_tool_policy_violation", "The model requested a disabled tool.")
    if parallel_tool_calls is False and len(calls) > 1:
        raise ProviderFailure("provider_tool_policy_violation", "The model requested multiple tools in a serial round.")
    if isinstance(tool_choice, dict):
        required_name = (tool_choice.get("function") or {}).get("name")
        if not calls or any("".join(call.names) != required_name for call in calls.values()):
            raise ProviderFailure("provider_tool_policy_violation", "The model did not use the requested named tool.")
    elif tool_choice == "required" and not calls:
        raise ProviderFailure("provider_tool_policy_violation", "The model did not request a required tool.")


def _valid_usage(usage: object) -> bool:
    """Check optional usage before a framework consumes the SDK's loose model."""
    if isinstance(usage, CompletionUsage):
        usage = usage.model_dump(warnings=False)
    try:
        validated = CompletionUsage.model_validate(usage, strict=True)
    except ValidationError:
        return False
    cache_write_tokens = getattr(validated.prompt_tokens_details, "cache_write_tokens", None)
    return cache_write_tokens is None or type(cache_write_tokens) is int


async def normalize_tool_stream(
    stream: AsyncIterator[ChatCompletionChunk],
    outcome: ProviderOutcome,
    has_tool: Callable[[str], bool],
    *,
    tool_choice: str | dict[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
    authorize_batch: Callable[[tuple[str, ...]], None] | None = None,
    reasoning_summary: ReasoningSummarySink | None = None,
) -> AsyncIterator[ChatCompletionChunk]:
    """Forward text, usage and optional summaries, then replay finalized function calls.

    An explicit provider terminal still resolves the turn if the optional usage
    window expires. The terminal's calls must pass validation before replay.
    """
    calls: dict[int, _ToolFragments] = {}
    tool_chunk: ChatCompletionChunk | None = None
    terminal_chunk: ChatCompletionChunk | None = None
    reasoning_id: str | None = None
    async with AsyncExitStack() as stack:
        close_stream = getattr(stream, "aclose", None) or getattr(stream, "close", None)
        if close_stream is not None:
            stack.push_async_callback(close_stream)
        async for chunk in _bounded_chunks(stream, outcome):
            if chunk.usage is not None and (getattr(chunk, _MALFORMED_USAGE, False) or not _valid_usage(chunk.usage)):
                chunk = chunk.model_copy(update={"usage": None})
            if terminal_chunk is not None:
                if chunk.usage is not None:
                    yield chunk.model_copy(update={"choices": []})
                continue
            if not chunk.choices:
                yield chunk
                continue
            if len(chunk.choices) != 1:
                raise ValueError("Realtime requires one model choice per provider chunk")
            choice = chunk.choices[0]
            delta = choice.delta
            if delta is not None and _has_output_progress(delta):
                outcome.advance_output()
            if delta is not None and (summary := _displayable_summary(delta)) is not None:
                if reasoning_summary is not None:
                    if reasoning_id is None:
                        reasoning_id = f"rsum_{uuid.uuid4().hex}"
                    await reasoning_summary(reasoning_id, summary)
                outcome.advance_output()
            if delta and (delta.content or "").strip():
                outcome.saw_text = True
            if delta and delta.tool_calls:
                tool_chunk = chunk
                for fragment in delta.tool_calls:
                    if type(fragment.index) is not int or fragment.index < 0:
                        outcome.failure = ProviderFailure(
                            _INCOMPLETE_STREAM, "The model returned an invalid tool index."
                        )
                        raise outcome.failure
                    calls.setdefault(fragment.index, _ToolFragments()).add(fragment)
                choice = choice.model_copy(update={"delta": delta.model_copy(update={"tool_calls": None})})
                chunk = chunk.model_copy(update={"choices": [choice]})
            if (finish_reason := choice.finish_reason) is not None:
                terminal_choice = choice.model_copy(update={"delta": ChoiceDelta()})
                choice = choice.model_copy(update={"finish_reason": None})
                chunk = chunk.model_copy(update={"choices": [choice]})
                if not isinstance(finish_reason, str) or finish_reason not in _TERMINAL_REASONS:
                    yield chunk
                    outcome.failure = ProviderFailure(
                        _INCOMPLETE_STREAM, "The model stream reported an unsupported terminal outcome."
                    )
                    raise outcome.failure
                outcome.begin_terminal_drain()
                outcome.finish_reason = finish_reason
                terminal_chunk = chunk.model_copy(update={"choices": [terminal_choice], "usage": None})
            yield chunk

    if terminal_chunk is None:
        outcome.failure = ProviderFailure(
            _INCOMPLETE_STREAM, "The model stream ended before reporting a terminal outcome."
        )
        raise outcome.failure

    complete: list[ChoiceDeltaToolCall] = []
    if outcome.finish_reason not in {"length", "content_filter"}:
        try:
            if outcome.finish_reason in _TOOL_TERMINALS and not calls:
                raise ProviderFailure(_INCOMPLETE_STREAM, "The model reported a tool outcome without a tool call.")
            _authorize_calls(calls, tool_choice, parallel_tool_calls)
            if calls:
                complete = [call.complete(index, has_tool) for index, (_, call) in enumerate(sorted(calls.items()))]
                if len({call.id for call in complete}) != len(complete):
                    raise ValueError("Model returned duplicate tool call IDs")
                if authorize_batch is not None:
                    authorize_batch(tuple(call.function.name for call in complete if call.function is not None))
        except ProviderFailure as exc:
            outcome.failure = exc
            raise
    if reasoning_id is not None and reasoning_summary is not None:
        await reasoning_summary(reasoning_id, None)
    if complete:
        assert tool_chunk is not None
        outcome.saw_tool = True
        for call in complete:
            choice = Choice(index=0, delta=ChoiceDelta(tool_calls=[call]), finish_reason=None)
            yield tool_chunk.model_copy(update={"choices": [choice], "usage": None})

    outcome.finished = True
    if complete:
        choice = terminal_chunk.choices[0].model_copy(update={"finish_reason": "tool_calls"})
        terminal_chunk = terminal_chunk.model_copy(update={"choices": [choice]})
    yield terminal_chunk
