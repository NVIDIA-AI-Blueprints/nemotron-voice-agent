# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipecat's ``NvidiaLLMService`` for routing decisions and spoken replies."""

from __future__ import annotations

import asyncio
import contextvars
import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol, cast

from loguru import logger
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from pipecat.adapters.llm.schemas.tools_schema import AdapterType, ToolsSchema
from pipecat.frames.frames import (
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.llm import NvidiaLLMService
from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.utils.text.tagged_llm_text_parser import TaggedLLMTextParsedOutputChunkKind, TaggedLLMTextParser
from pydantic import TypeAdapter, ValidationError

from nemotron_voice_agent.core.fbl_decision import (
    TOOL_DECISIONS,
    CallSpec,
    TalkerDecision,
    decision_from_output_text,
    decision_schema,
    speech_from_output_text,
    unusable_decision,
)
from nemotron_voice_agent.core.fbl_requests import JSON_ROUTING_ENTRIES, Request, RoutingTexts
from nemotron_voice_agent.core.strict_settings import Tool
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.tool_handlers import build_handlers
from nemotron_voice_agent.pipecat.shared.json_stream import JsonStringFieldStreamer

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion

    from nemotron_voice_agent.core.fbl_prompts import PromptSet
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.config_manager.schema import (
        ModelEndpoint,
        ReliabilityConfig,
    )

RESPONSE_KEY = "talker_response"
DISCARD_TTS_TAIL = "discard_tts_tail"

_out_of_band = contextvars.ContextVar("talker_out_of_band", default=False)
_current_call: contextvars.ContextVar[TalkerCall | None] = contextvars.ContextVar("talker_call", default=None)
_reply_read: contextvars.ContextVar[tuple[TalkerCall, Reply] | None] = contextvars.ContextVar(
    "reply_read", default=None
)


class Reply(Protocol):
    """One streamed reply and the decision read from it."""

    raw: Any

    def feed(self, delta: ChoiceDelta) -> str:
        """Read one delta, leaving in it only what Pipecat should read, its calls included; return the words to say."""

    def decision(self, metadata: dict, finish: str | None) -> TalkerDecision:
        """Return the reply's decision once its stream ended with ``finish``, with ``metadata`` in its diagnostics."""


class ResponseFormat(Protocol):
    """How a call asks the model for its decision, and how its reply becomes one."""

    name: str

    def request_fields(self, spec: CallSpec) -> dict:
        """Return the fields a call in the pipeline adds to its request after its messages."""

    def reply(self, streams: bool, spec: CallSpec) -> Reply:
        """Return a reader for one reply; ``streams``: a routing ``speak``'s words go to speech as they arrive."""


class RoutingFormat(ResponseFormat, Protocol):
    """A response format with matching routing instructions."""

    def routing_texts(self, prompts: PromptSet) -> RoutingTexts:
        """Return the texts a routing call frames its instructions in, with their sources."""


class JsonDecision:
    """A JSON routing decision, read as it streams."""

    entries = JSON_ROUTING_ENTRIES

    def routing_texts(self, prompts: PromptSet) -> RoutingTexts:
        """Return the texts its :attr:`entries` name."""
        return RoutingTexts.named(prompts, *self.entries)

    def reply(self, streams: bool, spec: CallSpec) -> JsonReply:
        """Return a reader of the JSON decision."""
        return JsonReply(streams)


class JsonSchema(JsonDecision):
    """``json_schema``: the strict decision schema the call's spec gives."""

    name = "json_schema"

    def request_fields(self, spec: CallSpec) -> dict:
        """Return the strict ``voice_decision`` schema as the ``response_format``."""
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "voice_decision", "strict": True, "schema": decision_schema(spec)},
            }
        }


class NoFormat(JsonDecision):
    """``none``: no ``response_format``; the decision rules alone ask for the object."""

    name = "none"

    def request_fields(self, spec: CallSpec) -> dict:
        """Return no fields."""
        return {}


RESPONSE_FORMATS: dict[str, RoutingFormat] = {each.name: each for each in (JsonSchema(), NoFormat())}


class ToolCalls:
    """``tools``: the routing tools with ``tool_choice`` "auto", so a reply in text with no call stays possible."""

    name = "tools"
    entries = ("tool_frame_before", "tool_routing", "tool_rules")

    def __init__(self, tools: list[dict]):
        """Offer ``tools``: the routing tools as Pipecat's adapter converts them for the request."""
        self.tools = tools

    def request_fields(self, spec: CallSpec) -> dict:
        """Return the tools allowed by this call's actions."""
        tools = [tool for tool in self.tools if tool["function"]["name"] in spec.actions]
        return {"tools": tools, "tool_choice": "auto"} if tools else {}

    def routing_texts(self, prompts: PromptSet) -> RoutingTexts:
        """Return the texts its :attr:`entries` name."""
        return RoutingTexts.named(prompts, *self.entries)

    def reply(self, streams: bool, spec: CallSpec) -> ToolReply:
        """Keep the reply's text until its tool choice is known."""
        return ToolReply()


TOOL_TEXT = TypeAdapter(Tool)


def routing_tools(prompts: PromptSet) -> ToolsSchema:
    """Return the routing tools of ``prompts``: an OpenAI function for each name of ``TOOL_DECISIONS``, in order."""
    texts, entries = prompts.tools.model_dump(), []
    for name in TOOL_DECISIONS:
        try:
            schema = TOOL_TEXT.validate_python(texts[name])
        except ValidationError as exc:
            raise ValueError(f"agent_prompts.Cascade.tools.{name} is not a tool's schema: {exc}") from None
        entries.append({"type": "function", "function": {"name": name, **schema}})
    return ToolsSchema(standard_tools=[], custom_tools={AdapterType.OPENAI: entries})


class JsonReply:
    """The JSON decision as it streams: a routing ``speak``'s words go out once its action has decoded."""

    def __init__(self, streams: bool):
        """Read the ``action`` and ``speech`` fields as they decode; ``streams``: a ``speak`` goes out as it does."""
        self.streams = streams
        self.action, self.speech = JsonStringFieldStreamer("action"), JsonStringFieldStreamer("speech")
        self.raw = self.verb = self.held = ""

    def feed(self, delta: ChoiceDelta) -> str:
        """Return a ``speak``'s words once its action has decoded, when the call streams; hold any other speech."""
        content = delta.content or ""
        self.raw += content
        if not self.streams:
            return ""
        if not self.action.done:
            self.verb += self.action.feed(content)
        text = self.speech.feed(content)
        if self.action.done and self.verb == "speak":
            text, self.held = self.held + text, ""
            return text
        self.held += text
        return ""

    def decision(self, metadata: dict, finish: str | None) -> TalkerDecision:
        """Read the JSON decision after checking the provider's completion status."""
        return decision_from_output_text(self.raw, metadata, finish_reason=finish)


class WriterText:
    """The Writer returns one plain text reply without a schema or tools."""

    name = "text"

    def request_fields(self, spec: CallSpec) -> dict:
        """Return no additional request fields."""
        return {}

    def reply(self, streams: bool, spec: CallSpec) -> WriterReply:
        """Read Writer speech while preserving the terminal decision."""
        return WriterReply(streams)


class WriterReply:
    """Collect Writer text until the model finishes or fails."""

    def __init__(self, streams: bool):
        """Start with no received or released text."""
        self.streams = streams
        self.raw = ""
        self.invalid = False
        self.started = False

    def feed(self, delta: ChoiceDelta) -> str:
        """Stream plain speech and hold any potential structured response for validation."""
        text = delta.content
        if isinstance(text, str):
            self.raw += text
        self.invalid |= (text is not None and not isinstance(text, str)) or bool(
            delta.refusal or delta.tool_calls or delta.function_call
        )
        if not self.streams or self.invalid or not text:
            return ""
        if self.started:
            return text
        start = self.raw.lstrip()
        if not start or start.startswith(("{", "`")):
            return ""
        self.started = True
        return start

    def decision(self, metadata: dict, finish: str | None) -> TalkerDecision:
        """Return the complete speech or an unusable decision for fallback."""
        return speech_from_output_text(self.raw, metadata, finish_reason=finish, invalid=self.invalid)


WRITER_TEXT = WriterText()
WRITER_SPEC = CallSpec("writer", ("speak",), "")


@dataclass
class ToolCall:
    """One call a reply makes, as its fragments arrive: its id, the tool's name, and its arguments as text."""

    id: str = ""
    name: str = ""
    arguments: str = ""


class ToolReply:
    """Read a complete tool-routing reply before releasing any of its text."""

    def __init__(self):
        """Collect the text and calls from one streamed reply."""
        self.calls: dict[int, ToolCall] = {}
        self.text = ""

    @property
    def raw(self) -> dict:
        """The reply as it came, for the log: its text, then each call's name and arguments."""
        calls = [{"name": call.name, "arguments": call.arguments} for call in self._in_order()]
        return {"content": self.text, "tool_calls": calls}

    def feed(self, delta: ChoiceDelta) -> str:
        """Collect text and tool fragments without sending speech.

        Each fragment carrying part of a call's name carries the call's id, so Pipecat runs the call under the id
        the voice hands the turn over under.
        """
        if delta.tool_calls:
            for fragment in delta.tool_calls:
                call = self.calls.setdefault(fragment.index, ToolCall())
                call.id = call.id or fragment.id or ""
                if fragment.function is not None and fragment.function.name:
                    call.id = call.id or f"call_{uuid.uuid4().hex}"
                    fragment.id = call.id
                if fragment.function is not None:
                    call.name += fragment.function.name or ""
                    call.arguments += fragment.function.arguments or ""
            return ""
        text = delta.content or ""
        self.text += text if self.text else text.lstrip()
        return ""

    def decision(self, metadata: dict, finish: str | None) -> TalkerDecision:
        """Return the move of the first ``TOOL_DECISIONS`` name a call made, else a ``speak`` unless cut or empty."""
        calls = self._in_order()
        diagnostics = {**metadata, "tool_calls": [call.name for call in calls]}
        if calls and finish not in {"stop", "tool_calls"}:
            return unusable_decision(diagnostics, "incomplete_output")
        for name, decide in TOOL_DECISIONS.items():
            for call in calls:
                if call.name != name:
                    continue
                try:
                    arguments = json.loads(call.arguments or "{}")
                except json.JSONDecodeError:
                    # Pipecat runs no handler for a call whose arguments hold no JSON.
                    continue
                return replace(decide(arguments, diagnostics), call_id=call.id)
        if calls:
            return unusable_decision(diagnostics, "invalid_decision")
        if finish not in (None, "stop"):
            return unusable_decision(diagnostics, "incomplete_output")
        if self.text:
            return TalkerDecision("speak", self.text, diagnostics)
        return unusable_decision(diagnostics, "empty_output")

    def _in_order(self) -> list[ToolCall]:
        return [self.calls[index] for index in sorted(self.calls)]


@dataclass(eq=False)
class TalkerCall:
    """One run of the talker: what it asks the model for, and what the voice keeps to act on its decision."""

    spec: CallSpec | None = None
    request: Request | None = None
    text: str = ""
    streams: bool = False
    format: ResponseFormat = field(default_factory=JsonSchema)
    deadline: float = 0.0
    plan: Any = None
    cut: bool = False
    said: str = ""
    prefetched: AsyncIterator[ChatCompletionChunk] | None = None
    started: float = field(default_factory=time.monotonic)
    first_token_ms: float | None = None
    selection_current: Callable[[], bool] | None = None
    retry_wording: Callable[[TalkerDecision | None], bool] | None = None

    def cut_stale_selection(self) -> None:
        """Withdraw a selected action that no longer reflects the turn before it releases speech."""
        if not self.cut and not self.said and self.selection_current is not None and not self.selection_current():
            self.cut = True

    @property
    def role(self) -> str:
        """The call's name in the logs: its spec's role."""
        return self.spec.role if self.spec else "line"

    def request_fields(self) -> dict:
        """Return the fields the call's request adds after its messages: its format's ``response_format``, or tools."""
        return self.format.request_fields(self.spec)


class Calls(Protocol):
    """What the talker asks of the session's voice: which call each run is, and what happens when it ends."""

    async def next_call(self, context: LLMContext) -> TalkerCall | None:
        """Return the call this run makes, or ``None`` when there is nothing to decide or say."""

    def speaking(self, text: str) -> None:
        """Note that a routing ``speak``'s words went on to speech."""

    def finished(self, call: TalkerCall, decision: TalkerDecision | None) -> str:
        """Act on the call's ``decision`` (``None`` for a line with no model call); return the words to let out."""

    def written(self) -> list[dict]:
        """Return the messages that go into the context right before the words let out: the items their line says."""

    def dropped(self, call: TalkerCall) -> None:
        """End the call with nothing said: a result arrived before it said anything."""

    def cancelled(self, call: TalkerCall) -> None:
        """Note that an interruption cancelled the call."""

    def failed(self, call: TalkerCall, error: BaseException) -> None:
        """Note that the call failed; Pipecat reports the error, and the voice's fallback runs from its error event."""

    async def hand_off(self, call_id: str) -> bool | None:
        """Hand over the turn the ``delegate`` call ``call_id`` decided; return whether the part accepted it.

        The call's handler asks, so the hand-off runs in its task; ``None``: the call hands nothing over.
        """

    def response_started(self) -> int:
        """Return the number of the response the talker starts."""

    def response_ended(self) -> int:
        """Return the number of the response the talker ends."""

    def interrupted(self) -> int:
        """Note the interruption and return the newest response started before it."""

    def caller_started(self) -> None:
        """Note that the caller started speaking."""


def _bare(chunk: ChatCompletionChunk) -> ChatCompletionChunk:
    """Return a copy of ``chunk`` with no words, calls or usage, which Pipecat reads as the reply's start alone."""
    bare = chunk.model_copy(deep=True)
    bare.usage = None
    bare.choices[0].delta.content = None
    bare.choices[0].delta.tool_calls = None
    return bare


class DecisionReplyMixin:
    """Ask each talker run for the voice's decision; stream a routing ``speak`` and hold the rest for the voice."""

    calls: Calls
    response_format: RoutingFormat
    _discard_tts_tail = False

    def bind(self, calls: Calls) -> None:
        """Ask ``calls``, the session's voice, which call each run makes, and tell it how each one ends."""
        self.calls = calls

    def routing_format(self, prompts: PromptSet) -> RoutingFormat:
        """Return how a routing call asks for its decision: in JSON, at the services entry's level."""
        return self.response_format

    def build_chat_completion_params(self, params_from_context) -> dict:
        """Adjust Pipecat's messages as the call's request goes out, adding its format's fields in the pipeline."""
        params = super().build_chat_completion_params(params_from_context)
        call = _current_call.get()
        if call is not None:
            params["messages"] = call.request.messages(params["messages"])
            if call.format is WRITER_TEXT or (isinstance(call.format, ToolCalls) and call.spec.actions == ("speak",)):
                for name in ("response_format", "tools", "tool_choice", "parallel_tool_calls"):
                    params.pop(name, None)
            if _out_of_band.get():
                params["stream"] = False
                params.pop("stream_options", None)
            else:
                params.update(call.request_fields())
            logger.debug(f"{call.role} request: {json.dumps(params['messages'], ensure_ascii=False)}")
        return params

    async def run_inference(self, *args, **kwargs) -> str | None:
        """Run one-shot inference with its own request and no decision format."""
        current = _current_call.set(None)
        try:
            return await super().run_inference(*args, **kwargs)
        finally:
            _current_call.reset(current)

    async def run_call(self, call: TalkerCall, context: LLMContext) -> TalkerDecision:
        """Read the provider's completion status for a buffered Writer reply."""
        out_of_band, current = _out_of_band.set(True), _current_call.set(call)
        try:
            # Use Pipecat's request path before NvidiaLLMService wraps its response in a stream.
            response = cast("ChatCompletion", await BaseOpenAILLMService.get_chat_completions(self, context))
        finally:
            _current_call.reset(current)
            _out_of_band.reset(out_of_band)
        choice = response.choices[0] if response.choices else None
        message = choice.message if choice is not None else None
        reply = message.content if message is not None else None
        finish = choice.finish_reason if choice is not None else None
        if isinstance(reply, str):
            parser = TaggedLLMTextParser("<think>", "</think>")
            reply = "".join(
                part.text
                for part in (*parser.parse_next_chunk(reply), *parser.flush())
                if part.kind is TaggedLLMTextParsedOutputChunkKind.TEXT
            )
        duration_ms = round((time.monotonic() - call.started) * 1000, 3)
        logger.debug(
            f"{call.role} reply (one-shot, finish_reason={finish or 'unknown'}, {duration_ms} ms in all): "
            f"{json.dumps(reply, ensure_ascii=False)}"
        )
        invalid = bool(message is not None and (message.refusal or message.tool_calls))
        return speech_from_output_text(reply, {}, finish_reason=finish, invalid=invalid)

    async def prefetch(self, call: TalkerCall, context: LLMContext) -> AsyncIterator[ChatCompletionChunk]:
        """Open a Writer reply early. The scheduled pipeline run reads and filters its chunks."""
        current = _current_call.set(call)
        try:
            return await BaseOpenAILLMService.get_chat_completions(self, context)
        finally:
            _current_call.reset(current)

    async def get_chat_completions(self, context: LLMContext) -> AsyncIterator[ChatCompletionChunk]:
        """Run the call the voice chooses for this run: no request, a line with no model call, or the decision."""
        call = await self.calls.next_call(context)
        if call is None:
            return self._line("")
        if call.spec is None:
            return self._line(self.calls.finished(call, None))
        if call.selection_current is not None:
            return self._decision_chunks(context, call)
        try:
            stream = await self._decision_stream(context, call)
        except asyncio.CancelledError:
            self.calls.cancelled(call)
            raise
        except Exception as exc:
            self.calls.failed(call, exc)
            raise
        return self._decision_chunks(context, call, stream)

    async def _decision_stream(self, context: LLMContext, call: TalkerCall) -> AsyncIterator[ChatCompletionChunk]:
        """Open the provider stream or consume a prefetched Writer stream."""
        if call.prefetched is not None:
            stream, call.prefetched = call.prefetched, None
            return self._handle_reasoning_content(stream)
        token = _current_call.set(call)
        try:
            async with asyncio.timeout_at(call.deadline):
                return await super().get_chat_completions(context)
        finally:
            _current_call.reset(token)

    async def _line(self, text: str) -> AsyncIterator[ChatCompletionChunk]:
        """Yield a line said with no model call, after what goes into the context with it."""
        if text:
            await self._write_with_line()
            yield _text_chunk(text)

    async def _write_with_line(self) -> None:
        """Push the messages the voice writes with the line it lets out, so the context takes them right before it."""
        if messages := self.calls.written():
            await self.push_frame(LLMMessagesAppendFrame(messages=messages))

    async def process_frame(self, frame, direction: FrameDirection):
        """Tell the voice when the caller starts speaking or an interruption passes the talker."""
        if isinstance(frame, InterruptionFrame) and direction is FrameDirection.DOWNSTREAM:
            frame.metadata[RESPONSE_KEY] = self.calls.interrupted()
        elif isinstance(frame, UserStartedSpeakingFrame):
            self.calls.caller_started()
        await super().process_frame(frame, direction)

    async def push_frame(self, frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Number response boundaries and collect text Pipecat flushes while reading the stream."""
        if direction is FrameDirection.DOWNSTREAM:
            if isinstance(frame, LLMTextFrame) and (reading := _reply_read.get()) is not None:
                call, reply = reading
                call.cut_stale_selection()
                if call.cut and (not call.said or call.format is WRITER_TEXT):
                    return
                first = not call.said
                text = self._read_delta(call, reply, ChoiceDelta(content=frame.text))
                if not text:
                    return
                if first and call.format is WRITER_TEXT:
                    await self._write_with_line()
                    if call.cut:
                        return
                frame.text = text
            if isinstance(frame, LLMFullResponseStartFrame):
                self._discard_tts_tail = False
                frame.metadata[RESPONSE_KEY] = self.calls.response_started()
            elif isinstance(frame, LLMFullResponseEndFrame):
                frame.metadata[RESPONSE_KEY] = self.calls.response_ended()
                if self._discard_tts_tail:
                    frame.metadata[DISCARD_TTS_TAIL] = True
        await super().push_frame(frame, direction)

    def _read_delta(self, call: TalkerCall, reply: Reply, delta: ChoiceDelta) -> str:
        """Read a reply fragment and record any speech it releases."""
        if call.first_token_ms is None:
            call.first_token_ms = round((time.monotonic() - call.started) * 1000, 3)
        text = reply.feed(delta)
        if call.selection_current is not None and not call.said and not text.strip():
            return ""
        if text:
            call.said += text
            if call.format is WRITER_TEXT and call.streams:
                self._discard_tts_tail = True
            self.calls.speaking(text)
        return text

    async def _decision_chunks(
        self, context: LLMContext, call: TalkerCall, stream: AsyncIterator[ChatCompletionChunk] | None = None
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Pass eligible speech as it arrives and read the terminal decision when the stream ends.

        Chunks with calls are held until the voice has acted, so a reply a result cuts short hands Pipecat no call;
        Pipecat runs calls only after the stream anyway. A reply that opens with calls yields a bare copy of its first
        chunk at once, so its time to first byte stops at the reply's start.
        """
        reply = call.format.reply(call.streams, call.spec)
        finish, calls, opened = None, [], False
        chunks = None
        error = None
        try:
            if stream is None:
                stream = await self._decision_stream(context, call)
            chunks = stream.__aiter__()
            while True:
                try:
                    async with asyncio.timeout_at(call.deadline):
                        token = _reply_read.set((call, reply))
                        try:
                            chunk = await anext(chunks)
                        finally:
                            _reply_read.reset(token)
                except StopAsyncIteration:
                    break
                if call.cut and call.format is WRITER_TEXT:
                    finish = None
                    break
                choice = chunk.choices[0] if chunk.choices else None
                finish = (choice.finish_reason if choice is not None else None) or finish
                delta = choice.delta if choice is not None else None
                if call.format is WRITER_TEXT and call.streams and finish not in (None, "stop"):
                    if delta is not None:
                        delta.content = delta.tool_calls = delta.function_call = None
                    yield chunk
                    continue
                if delta is None or (
                    delta.content in (None, "") and not (delta.tool_calls or delta.refusal or delta.function_call)
                ):
                    opened = opened or choice is not None
                    yield chunk
                    continue
                call.cut_stale_selection()
                if call.cut and not call.said:
                    self.calls.dropped(call)
                    return
                first = not call.said
                text = self._read_delta(call, reply, delta)
                delta.content = text or None
                if text and first and call.format is WRITER_TEXT:
                    await self._write_with_line()
                    if call.cut:
                        finish = None
                        break
                if delta.tool_calls:
                    calls.append(chunk)
                    if not opened:
                        opened = True
                        yield _bare(chunk)
                    continue
                opened = True
                yield chunk
        except (asyncio.CancelledError, GeneratorExit):
            self.calls.cancelled(call)
            raise
        except Exception as exc:
            if call.selection_current is None:
                self.calls.failed(call, exc)
                raise
            error = exc
        finally:
            close = getattr(chunks, "aclose", None)
            if close is not None:
                try:
                    await close()
                except Exception as exc:
                    if call.selection_current is None:
                        raise
                    error = error or exc
        duration_ms = round((time.monotonic() - call.started) * 1000, 3)
        metadata = {
            "first_token_ms": call.first_token_ms,
            "duration_ms": duration_ms,
            "response_format": call.format.name,
        }
        logger.debug(
            f"{call.role} reply ({call.first_token_ms} ms to the first token, "
            f"finish_reason={finish or 'unknown'}, {duration_ms} ms in all): "
            f"{json.dumps(reply.raw, ensure_ascii=False)}"
        )
        call.cut_stale_selection()
        if call.cut and not call.said:
            self.calls.dropped(call)
            return
        decision = reply.decision(metadata, finish) if error is None else None
        if call.retry_wording is not None:
            retry, call.retry_wording = call.retry_wording, None
            if retry(decision):
                async with aclosing(self._decision_chunks(context, call)) as ordinary:
                    async for chunk in ordinary:
                        yield chunk
                return
        if error is not None:
            self.calls.failed(call, error)
            raise error
        assert decision is not None
        if call.format is WRITER_TEXT and call.streams and not call.cut and not decision.diagnostics.get("recovery"):
            self._discard_tts_tail = False
        text = self.calls.finished(call, decision)
        if not decision.diagnostics.get("recovery") and decision.action in call.spec.actions:
            for held in calls:
                yield held
        async for line in self._line(text):
            yield line


class TalkerChat(DecisionReplyMixin, NvidiaLLMService):
    """``NvidiaLLMService`` that asks each run for the voice's decision (:class:`DecisionReplyMixin`)."""

    routing_entries = JsonDecision.entries

    def __init__(self, *, reliability: ReliabilityConfig, response_format: RoutingFormat, **kwargs):
        """Create the service, asking at ``response_format``'s level."""
        self.reliability, self.response_format = reliability, response_format
        super().__init__(**kwargs)
        self.add_event_handler("on_error", _stay_usable)

    @classmethod
    def from_config(
        cls, endpoint: ModelEndpoint, reliability: ReliabilityConfig, response_format: RoutingFormat
    ) -> TalkerChat:
        """Return the talker on a services entry's model endpoint, with the frontend's reliability settings."""
        extra = dict(endpoint.extra_params)
        settings = cls.Settings(
            model=endpoint.model,
            temperature=0.0,
            # The entry's own sampling and reasoning settings win.
            extra=extra,
        )
        return cls(
            reliability=reliability,
            response_format=response_format,
            api_key=endpoint.api_key,
            base_url=endpoint.base_url,
            settings=settings,
        )

    def create_client(self, api_key=None, base_url=None, **kwargs):
        """Return the model client Pipecat makes, with ``provider_retries`` as the SDK's retries."""
        client = super().create_client(api_key=api_key, base_url=base_url, **kwargs)
        return client.with_options(max_retries=self.reliability.provider_retries)


class TalkerTools(TalkerChat):
    """``TalkerChat`` whose routing call moves by function calling; its endpoint must stream ``tool_calls``."""

    routing_entries = ToolCalls.entries

    def bind(self, calls: Calls) -> None:
        """Ask ``calls`` about each run, and register a handler for each routing tool."""
        super().bind(calls)
        for name, handler in build_handlers(calls).items():
            # Not cancelled on interruption: a cancelled hand-off releases its entry even if the part took the request.
            self.register_function(name, handler, cancel_on_interruption=False)

    def routing_format(self, prompts: PromptSet) -> ToolCalls:
        """Return the routing tools of ``prompts``, as Pipecat's adapter converts them for the request."""
        missing = prompts.missing([*self.routing_entries, *(f"tools.{name}" for name in TOOL_DECISIONS)])
        if missing:
            raise ValueError(f"agent_prompts.Cascade has no {', '.join(missing)}: the tools talker style reads them")
        return ToolCalls(self.get_llm_adapter().from_standard_tools(routing_tools(prompts)))


async def _stay_usable(talker: TalkerChat, error) -> None:
    """Keep the talker usable after a failed call, which the voice's fallback answers."""
    await talker.set_usable(True)


LLM_SERVICES: dict[str, type[TalkerChat]] = {"json": TalkerChat, "tools": TalkerTools}


def _text_chunk(text: str) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            "id": "talker-line",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "",
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
        }
    )


def relay_line(decision: TalkerDecision | None) -> str | None:
    """Return valid Writer wording, including repetition and deliberate silence; ``None`` means failure.

    Repeating reference or previously spoken wording is the Writer's presentation decision. It must not
    revive raw reference data that the current caller context made obsolete.
    """
    if decision is None or decision.action != "speak" or decision.diagnostics.get("recovery"):
        return None
    return decision.speech
