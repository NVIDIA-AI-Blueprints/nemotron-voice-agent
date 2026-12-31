# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Carry native provider responses and explicit cutoffs through Pipecat frames."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from openai.types.chat import ChatCompletionChunk
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.services.base_llm_extension import BaseLLMExtension
from pipecat.services.llm_service import FunctionCallFromLLM

from nemotron_voice_agent.core.realtime.provider_stream import ProviderOutcome
from nemotron_voice_agent.core.realtime.response_outcome import INCOMPLETE_FINISH_REASONS
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.llm import REALTIME_PROVIDER_OUTCOME
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import (
    REALTIME_RESPONSE_OWNER,
    REALTIME_SILENT_RESPONSE,
    speakable,
)

_RESPONSE_FRAMES = (ErrorFrame, LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMTextFrame)
_FUNCTION_FRAMES = (
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
)

type SpeechAdmission = Callable[[], Awaitable[tuple[bool, str | None]]]
type DeferredSpeech = Callable[[str | None], SpeechAdmission]


@dataclass(slots=True)
class _NativeTurn:
    task: asyncio.Task | None
    response_id: str | None
    admit_speech: SpeechAdmission | None = None
    retired: bool = False
    silent: bool = False
    outcome: ProviderOutcome = field(default_factory=ProviderOutcome)
    block_tools: bool = False

    def record_incomplete(self, reason: str | None) -> bool:
        if reason not in INCOMPLETE_FINISH_REASONS:
            return False
        self.outcome.finish_reason = reason
        self.outcome.finished = True
        self.block_tools = True
        return True


class NativeRealtimeTerminal(BaseLLMExtension):
    """Retain native outcomes and guard tool dispatch after an aborted turn."""

    def __init__(self) -> None:
        """Keep observations separate across native model tasks."""
        super().__init__()
        self._turn: ContextVar[_NativeTurn | None] = ContextVar("realtime_native_provider_turn", default=None)

    @contextmanager
    def track(self, response_id: str | None, *, admit_speech: SpeechAdmission | None = None) -> Iterator[None]:
        """Keep the admitted response with its native task and its tool callbacks."""
        token = self._turn.set(_NativeTurn(asyncio.current_task(), response_id, admit_speech))
        try:
            yield
        finally:
            self._turn.reset(token)

    async def admit_speech(self, text: str) -> bool:
        """Acquire the response ID before the first speakable text of a deferred run leaves the service."""
        turn = self._turn.get()
        if turn is None:
            return True
        if turn.admit_speech is not None and speakable(text):
            await self._admit_deferred(turn)
        return not turn.retired

    @staticmethod
    async def _admit_deferred(turn: _NativeTurn) -> None:
        if turn.admit_speech is not None:
            admitted, response_id = await turn.admit_speech()
            turn.admit_speech = None
            turn.retired = not admitted
            if admitted:
                turn.response_id = response_id

    async def admit_incomplete_response(self) -> None:
        """Reserve a response for a provider cutoff even when it produced no speech."""
        turn = self._turn.get()
        if turn is not None and turn.outcome.finished and asyncio.current_task() is turn.task:
            await self._admit_deferred(turn)

    def record_incomplete(self, reason: str | None) -> bool:
        """Record a cutoff directly when the pipeline already reads provider finish reasons."""
        turn = self._turn.get()
        return turn is not None and asyncio.current_task() is turn.task and turn.record_incomplete(reason)

    def observe(self, chunks: AsyncIterator[ChatCompletionChunk]) -> AsyncIterator[ChatCompletionChunk]:
        """Read terminal metadata with no change to the consumed provider chunks."""
        turn = self._turn.get()
        return self._observe(chunks, turn) if turn is not None else chunks

    def complete_silently(self) -> None:
        """Mark a successful speech-free round as intentional."""
        turn = self._turn.get()
        if turn is not None:
            turn.silent = True

    async def _observe(
        self, chunks: AsyncIterator[ChatCompletionChunk], turn: _NativeTurn
    ) -> AsyncIterator[ChatCompletionChunk]:
        reason = None
        try:
            async for chunk in chunks:
                if reason is None and chunk.choices:
                    reason = chunk.choices[0].finish_reason
                yield chunk
        finally:
            close = getattr(chunks, "aclose", None) or getattr(chunks, "close", None)
            if close is not None:
                await close()
        turn.record_incomplete(reason)

    def block_tool_dispatch(self) -> None:
        """Mark a sidecar round that reported a non-successful terminal."""
        turn = self._turn.get()
        if turn is not None and asyncio.current_task() is turn.task:
            turn.block_tools = True

    @property
    def tool_dispatch_blocked(self) -> bool:
        """Check whether the current native model task must skip delegated work."""
        turn = self._turn.get()
        return turn is not None and asyncio.current_task() is turn.task and turn.block_tools

    async def filter_function_calls(
        self, function_calls: Sequence[FunctionCallFromLLM]
    ) -> Sequence[FunctionCallFromLLM]:
        """Drop calls from an aborted native turn before Pipecat executes them."""
        if self.tool_dispatch_blocked:
            return ()
        return function_calls

    def tag(self, frame: Frame) -> None:
        """Stamp frames before queuing and keep cutoffs local to the model task."""
        turn = self._turn.get()
        if turn is None:
            return
        model_task = asyncio.current_task() is turn.task
        if turn.response_id is not None and (
            isinstance(frame, _FUNCTION_FRAMES) or model_task and isinstance(frame, _RESPONSE_FRAMES)
        ):
            frame.metadata[REALTIME_RESPONSE_OWNER] = turn.response_id
        if not model_task:
            return
        if isinstance(frame, ErrorFrame):
            turn.outcome.finished = False
            turn.block_tools = True
        elif isinstance(frame, LLMFullResponseEndFrame):
            if turn.silent:
                frame.metadata[REALTIME_SILENT_RESPONSE] = True
            if turn.outcome.finished and not turn.retired:
                frame.metadata[REALTIME_PROVIDER_OUTCOME] = turn.outcome


class DeferredRealtimeSpeech:
    """Own output from a model that can finish a round silently before later speech."""

    def __init__(self, defer: DeferredSpeech) -> None:
        """Admit each request to Realtime when it first produces speakable text."""
        self._defer = defer
        self._terminal = NativeRealtimeTerminal()

    def track(self, frame: LLMContextFrame) -> AbstractContextManager[None]:
        """Track the response reserved by a client or capture the current automatic turn."""
        owner = frame.metadata.get(REALTIME_RESPONSE_OWNER)
        return self._terminal.track(owner, admit_speech=self._defer(owner))

    async def prepare(self, frame: Frame) -> bool:
        """Tag outgoing frames and suppress speech from a request retired before admission."""
        if isinstance(frame, LLMTextFrame) and not await self._terminal.admit_speech(frame.text):
            return False
        if isinstance(frame, LLMFullResponseEndFrame):
            await self._terminal.admit_incomplete_response()
        self._terminal.tag(frame)
        return True

    def record_incomplete(self, reason: str | None) -> bool:
        """Keep the actual provider outcome for the response's final frame."""
        return self._terminal.record_incomplete(reason)

    def complete_silently(self) -> None:
        """Allow a valid routing decision to complete without speech."""
        self._terminal.complete_silently()
