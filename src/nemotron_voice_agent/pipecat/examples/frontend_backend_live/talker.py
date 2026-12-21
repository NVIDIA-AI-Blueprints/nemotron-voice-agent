# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipecat's ``NvidiaLLMService`` for routing decisions and spoken replies."""

from __future__ import annotations

import asyncio
import contextvars
import json
import time
import uuid
from collections.abc import AsyncIterator, Sequence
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
from pipecat.processors.aggregators.llm_context import LLMContext, standard_message_text
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.llm import NvidiaLLMService
from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.utils.text.tagged_llm_text_parser import TaggedLLMTextParsedOutputChunkKind, TaggedLLMTextParser
from pydantic import TypeAdapter, ValidationError

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.models.decision import (
    TOOL_DECISIONS,
    UNUSABLE,
    CallSpec,
    TalkerDecision,
    decision_from_output_text,
    decision_schema,
    speech_from_output_text,
    unusable_decision,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.tool_handlers import build_handlers
from nemotron_voice_agent.pipecat.shared.json_stream import JsonStringFieldStreamer
from nemotron_voice_agent.pipecat.shared.strict_settings import Tool

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion

    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.config_manager.schema import (
        ModelEndpoint,
        ReliabilityConfig,
    )
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.prompts import PromptSet

RESPONSE_KEY = "talker_response"
DEFAULT_MAX_OUTPUT_TOKENS = 512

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

    entries = ("frame_before", "routing", "routing_json_rules")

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
        """Return the routing tools and ``tool_choice`` "auto", on this request alone: every call reads the context."""
        return {"tools": self.tools, "tool_choice": "auto"}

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
        """Return the reply's first JSON object as a decision; a reply the token limit cut is ``incomplete_output``."""
        return decision_from_output_text(self.raw, metadata, finish_reason=finish)


class WriterText:
    """The Writer returns one plain text reply without a schema or tools."""

    name = "text"

    def request_fields(self, spec: CallSpec) -> dict:
        """Return no additional request fields."""
        return {}

    def reply(self, streams: bool, spec: CallSpec) -> WriterReply:
        """Collect the complete reply before handing it to the voice."""
        return WriterReply()


class WriterReply:
    """Collect Writer text until the model finishes or fails."""

    def __init__(self):
        """Start with no received text or refusal."""
        self.raw = ""
        self.invalid = False

    def feed(self, delta: ChoiceDelta) -> str:
        """Keep the text buffered and remember any refusal or unexpected tool call."""
        text = delta.content
        if isinstance(text, str):
            self.raw += text
        self.invalid |= (text is not None and not isinstance(text, str)) or bool(delta.refusal or delta.tool_calls)
        return ""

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
        if finish == "length":
            return unusable_decision(diagnostics, "incomplete_output")
        if calls:
            return unusable_decision(diagnostics, "invalid_decision")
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
    started: float = field(default_factory=time.monotonic)
    first_token_ms: float | None = None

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
            if call.format is WRITER_TEXT:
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

    async def get_chat_completions(self, context: LLMContext) -> AsyncIterator[ChatCompletionChunk]:
        """Run the call the voice chooses for this run: no request, a line with no model call, or the decision."""
        call = await self.calls.next_call(context)
        if call is None:
            return self._line("")
        if call.spec is None:
            return self._line(self.calls.finished(call, None))
        token = _current_call.set(call)
        try:
            async with asyncio.timeout_at(call.deadline):
                stream = await super().get_chat_completions(context)
        except asyncio.CancelledError:
            self.calls.cancelled(call)
            raise
        except Exception as exc:
            self.calls.failed(call, exc)
            raise
        finally:
            _current_call.reset(token)
        return self._decision_chunks(stream, call)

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
                if call.cut and not call.said:
                    return
                text = self._read_delta(call, reply, ChoiceDelta(content=frame.text))
                if not text:
                    return
                frame.text = text
            if isinstance(frame, LLMFullResponseStartFrame):
                frame.metadata[RESPONSE_KEY] = self.calls.response_started()
            elif isinstance(frame, LLMFullResponseEndFrame):
                frame.metadata[RESPONSE_KEY] = self.calls.response_ended()
        await super().push_frame(frame, direction)

    def _read_delta(self, call: TalkerCall, reply: Reply, delta: ChoiceDelta) -> str:
        """Read a reply fragment and record any speech it releases."""
        if call.first_token_ms is None:
            call.first_token_ms = round((time.monotonic() - call.started) * 1000, 3)
        text = reply.feed(delta)
        if text:
            call.said += text
            self.calls.speaking(text)
        return text

    async def _decision_chunks(
        self, stream: AsyncIterator[ChatCompletionChunk], call: TalkerCall
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Let a routing ``speak``'s words through as they arrive, and read the whole decision when the stream ends.

        Chunks with calls are held until the voice has acted, so a reply a result cuts short hands Pipecat no call;
        Pipecat runs calls only after the stream anyway. A reply that opens with calls yields a bare copy of its first
        chunk at once, so its time to first byte stops at the reply's start.
        """
        reply = call.format.reply(call.streams, call.spec)
        finish, calls, opened = None, [], False
        chunks = stream.__aiter__()
        try:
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
                choice = chunk.choices[0] if chunk.choices else None
                finish = (choice.finish_reason if choice is not None else None) or finish
                delta = choice.delta if choice is not None else None
                if delta is None or (delta.content in (None, "") and not (delta.tool_calls or delta.refusal)):
                    opened = opened or choice is not None
                    yield chunk
                    continue
                if call.cut and not call.said:
                    self.calls.dropped(call)
                    return
                text = self._read_delta(call, reply, delta)
                delta.content = text or None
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
            self.calls.failed(call, exc)
            raise
        finally:
            close = getattr(chunks, "aclose", None)
            if close is not None:
                await close()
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
        if call.cut and not call.said:
            self.calls.dropped(call)
            return
        decision = reply.decision(metadata, finish)
        text = self.calls.finished(call, decision)
        if not decision.diagnostics.get("recovery"):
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
            max_tokens=int(extra.get("max_tokens") or DEFAULT_MAX_OUTPUT_TOKENS),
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


CALL_FIELDS = ("tool_calls", "tool_call_id")


@dataclass(frozen=True)
class Request:
    """Frame Pipecat's messages with system instructions and optional application data before the latest turn."""

    system: str
    tail: str
    calls: bool = False
    include_history: bool = True
    history: tuple[dict, ...] | None = None
    cut_mark: str = ""
    latest_turn_start: dict | None = None
    background: str = ""
    unfinished: str = ""
    keep_user_turns: bool = False

    def messages(self, messages: Sequence[dict]) -> list[dict]:
        """Return the request's messages from Pipecat's ``messages``, which it leaves as they are."""
        if not self.include_history:
            messages = ()
        elif self.history is not None:
            messages = self.history
        if messages and messages[0].get("role") == "system":
            messages = messages[1:]
        joined: list[dict] = []
        previous = None
        tail = self.tail
        for index, message in enumerate(messages):
            if message is self.latest_turn_start:
                if joined and all(
                    old.get("role") in ("user", "assistant") and not _is_call(old) for old in messages[:index]
                ):
                    dialogue = "\n".join(
                        f"{old['role']}: " + "\n  ".join(old["content"].splitlines()) for old in joined
                    )
                    joined = [{"role": "user", "content": f"Earlier dialogue, for context only:\n{dialogue}"}]
                    previous = None
                if tail:
                    joined.append({"role": "user", "content": tail})
                    tail, previous = "", "developer"
            role, content = message.get("role"), standard_message_text(message)
            if role == "assistant":
                content = content.removesuffix(self.cut_mark)
            if role == "tool" or message.get("tool_calls"):
                previous = role
                if self.calls:
                    _add_call(joined, message)
                continue
            merge = previous == role and role != "developer" and (role != "user" or not self.keep_user_turns)
            previous, role = role, "user" if role == "developer" else role
            if merge and joined and joined[-1]["role"] == role and not _is_call(joined[-1]):
                joined[-1]["content"] += "\n" + content
            else:
                joined.append({"role": role, "content": content})
        if self.background:
            joined.append({"role": "user", "content": self.background})
        if self.unfinished:
            joined.append({"role": "user", "content": self.unfinished})
        if tail:
            joined.append({"role": "user", "content": tail})
        return [{"role": "system", "content": self.system}, *joined]


def _is_call(message: dict) -> bool:
    """Return whether ``message`` is a tool call or its result, as Pipecat writes them."""
    return any(field in message for field in CALL_FIELDS)


def _add_call(joined: list[dict], message: dict) -> None:
    """Add ``message``, a tool call or its result, as Pipecat wrote it; a call joins the line right before it."""
    if message.get("tool_calls") and joined and joined[-1]["role"] == "assistant" and not _is_call(joined[-1]):
        joined[-1]["tool_calls"] = message["tool_calls"]
    else:
        joined.append({key: message[key] for key in ("role", "content", *CALL_FIELDS) if key in message})


@dataclass(frozen=True)
class PromptPart:
    """One part of a call's instructions: where it comes from, its text, and what joins it to the part before it."""

    source: str
    text: str
    sep: str = ""


@dataclass(frozen=True)
class RoutingTexts:
    """The prompt set's texts that frame a routing call's instructions, each with its source: its format's own."""

    frame_before: PromptPart
    routing: PromptPart
    rules: PromptPart

    @classmethod
    def named(cls, prompts: PromptSet, frame_before: str, routing: str, rules: str) -> RoutingTexts:
        """Return the texts of ``prompts`` that these ``agent_prompts.Cascade`` entries name."""

        def part(name: str, sep: str = "") -> PromptPart:
            return PromptPart(f"agent_prompts.Cascade.{name}", getattr(prompts, name), sep)

        return cls(part(frame_before), part(routing, "\n"), part(rules))


class Layout:
    """The request each call of the talker sends (:class:`Request`)."""

    def __init__(self, prompts: PromptSet, *, preset_routing: str = ""):
        """Lay requests out using the configured prompt text."""
        self.prompts = prompts
        self.preset_routing = preset_routing
        self.routing_texts = RoutingTexts.named(prompts, *JsonDecision.entries)

    def routing_parts(self, instructions: Sequence[PromptPart]) -> list[PromptPart]:
        """Return the routing call's instructions part by part, in the order they are sent, each with its source."""
        texts = self.routing_texts
        frame_after = PromptPart("agent_prompts.Cascade.frame_after", self.prompts.frame_after)
        preset = [PromptPart("preset routing", self.preset_routing, "\n\n")] if self.preset_routing else []
        return [
            texts.frame_before,
            *instructions,
            *preset,
            frame_after,
            texts.routing,
        ]

    def runtime_data(self, work_line: str = "", note: str = "") -> str:
        """Put work status and routing guidance before the caller's words."""
        prompts = self.prompts
        body = "\n\n".join(value for value in (work_line, note) if value)
        status = f"{prompts.runtime_label}\n{body}" if body else ""
        guidance = (
            f"Routing policy for the following caller turn:\n{prompts.decision_cue}" if prompts.decision_cue else ""
        )
        return "\n\n".join(part for part in (status, guidance) if part)

    def routing(self, instructions: str, work_line: str, note: str = "") -> Request:
        """Return the routing call's request, which keeps the talker's tool calls and their results."""
        parts = self.routing_parts([PromptPart("instructions", instructions)])
        text = "".join(part.sep + part.text for part in parts)
        runtime = self.runtime_data(work_line, note)
        rules = self.routing_texts.rules.text
        return Request(text + "\n" + rules, runtime, calls=True)

    def note(self, told: str | None, related: str = "", *, pending: str = "") -> str:
        """Return playback, related caller requests, and pending work as background for this update."""
        notes = self.prompts.writer_notes
        text = notes.told.format(told=told) if told else ""
        if related:
            text += notes.newer.format(requests=related)
        if pending:
            text += "\n\n" + notes.pending.format(work=pending)
        return text

    def relay(
        self,
        instructions: str,
        content: str,
        note: str,
        *,
        interrupted: str = "",
        has_pending: bool = False,
        routing_question: bool = False,
        source_outcome: bool = False,
        single_task: bool = False,
        single_answer: bool = False,
    ) -> Request:
        """Return the Writer's instructions and a distinct final message for the current update."""
        parts = self.answer_parts(
            [PromptPart("instructions", instructions)],
            routing_question=routing_question,
            source_outcome=source_outcome,
            with_context=bool(note) or single_task,
        )
        notes = self.prompts.writer_notes
        cue = None
        if source_outcome:
            cue = notes.outcome_cue
        elif not routing_question:
            if single_task:
                cue = notes.task_cue
            elif single_answer:
                cue = notes.ready_cue
            elif interrupted:
                cue = notes.interrupted_pending_cue if has_pending and not content else None
                cue = cue or notes.interrupted_cue
            if notes.amounts:
                cue = f"{notes.amounts} {cue}" if cue else notes.amounts
        ready = self.prompts.update_label + content if content else ""
        resume = notes.unfinished.format(text=interrupted) if interrupted else ""
        return self._writer(parts, ready, note, cue=cue, resume=resume)

    def progress(self, instructions: str, update: str, note: str) -> Request:
        """Return progress instructions with a distinct final message for the work's update."""
        label = self.prompts.progress_label
        if label is None:
            update = self.prompts.work_in_progress.format(items=update)
            label = self.prompts.update_label
        return self._writer(self.progress_parts([PromptPart("instructions", instructions)]), label + update, note)

    def speech_check_in(self, instructions: str, note: str) -> Request:
        """Ask only for a check-in while the queue still holds the caller's results."""
        parts = self._writer_parts([PromptPart("instructions", instructions)], ("speech_check_in",))
        return self._writer(parts, note, "")

    def answer_parts(
        self,
        instructions: Sequence[PromptPart],
        *,
        routing_question: bool = False,
        source_outcome: bool = False,
        with_context: bool = False,
    ) -> list[PromptPart]:
        """Return the system instructions of an answer or a routing question in their request order."""
        if routing_question and self.prompts.routing_question:
            rules = ("routing_question",)
        elif source_outcome and self.prompts.source_outcome:
            rules = ("commentary", "source_outcome")
        else:
            rules = ("commentary", "answer")
            if with_context and self.prompts.answer_cue:
                rules += ("answer_cue",)
        return self._writer_parts(instructions, rules)

    def progress_parts(self, instructions: Sequence[PromptPart]) -> list[PromptPart]:
        """Return the progress system instructions in their request order."""
        return self._writer_parts(instructions, ("progress",))

    def _writer_parts(self, instructions: Sequence[PromptPart], rules: Sequence[str]) -> list[PromptPart]:
        return [
            self._part("writer_frame_before"),
            *instructions,
            self._part("writer_frame_after"),
            *(self._part(name, "\n" if index == 0 or name == "answer_cue" else "") for index, name in enumerate(rules)),
            self._part("writer_rules", "\n"),
        ]

    def _part(self, name: str, sep: str = "") -> PromptPart:
        return PromptPart(f"agent_prompts.Cascade.{name}", getattr(self.prompts, name), sep)

    def _writer(
        self, parts: Sequence[PromptPart], update: str, note: str, *, cue: str | None = None, resume: str = ""
    ) -> Request:
        system = "".join(part.sep + part.text for part in parts)
        if cue:
            system = f"{system.rstrip()}\n\n{cue}"
        current = f"<current_update>\n{update}\n</current_update>" if update else ""
        return Request(
            system,
            current,
            cut_mark=self.prompts.cut_mark,
            background=note.strip(),
            unfinished=resume,
            keep_user_turns=True,
        )


def floored(decision: TalkerDecision, *, work_open: bool, holding: str) -> TalkerDecision:
    """Return the routing decision the voice carries out: an empty ``speak`` waits, and unusable output is a failure."""
    action = decision.action
    if decision.diagnostics.get("recovery") in UNUSABLE:
        return after_failure(decision.diagnostics, work_open=work_open, holding=holding)
    if action == "delegate" or (action == "speak" and decision.speech.strip()):
        return decision
    if action == "wait":
        return decision
    return TalkerDecision("wait", "", {**decision.diagnostics, "recovery": "empty_speak"})


def after_failure(diagnostics: dict, *, work_open: bool, holding: str) -> TalkerDecision:
    """Keep a failed turn local while work is open, with a holding line when supplied.

    While work is open, a fallback delegation could steer it without a valid decision. With no open work,
    the fallback can delegate the caller's request once.
    """
    if not work_open:
        return TalkerDecision("delegate", "", diagnostics)
    if not holding.strip():
        return TalkerDecision("wait", "", diagnostics)
    held = {**diagnostics, "recovery": "holding", "failed": diagnostics.get("recovery")}
    return TalkerDecision("speak", holding, held)


def relay_line(decision: TalkerDecision | None) -> str | None:
    """Return valid Writer wording, including repetition and deliberate silence; ``None`` means failure.

    Repeating reference or previously spoken wording is the Writer's presentation decision. It must not
    revive raw reference data that the current caller context made obsolete.
    """
    if decision is None or decision.action != "speak" or decision.diagnostics.get("recovery"):
        return None
    return decision.speech
