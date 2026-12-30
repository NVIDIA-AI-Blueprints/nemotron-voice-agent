# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Realtime response ownership and terminal outcomes for the native Omni queue."""

from collections.abc import AsyncIterator
from contextvars import ContextVar
from typing import Any

from openai.types.chat import ChatCompletionChunk
from pipecat.frames.frames import Frame, LLMContextFrame, TranscriptionFrame, UserStoppedSpeakingFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.omni.llm import NvidiaOmniLLMService

from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import (
    ASR_SEGMENT_END,
    RealtimeInputClearFrame,
    semantic_stop_id,
    stale_input,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.llm import TurnAdmission
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.native_terminal import NativeRealtimeTerminal
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER


class RealtimeNvidiaOmniLLMService(NvidiaOmniLLMService):
    """Use Omni's native queue while excluding stale manual Realtime requests."""

    def __init__(self, *, admit_turn: TurnAdmission, **kwargs: Any) -> None:
        """Use the active Realtime session to validate a manual response."""
        super().__init__(**kwargs)
        self._admit_turn = admit_turn
        self._requested_response: ContextVar[str | None] = ContextVar("omni_requested_response", default=None)
        self._turn_stop_id: ContextVar[int | None] = ContextVar("omni_turn_stop_id", default=None)
        self._terminal = NativeRealtimeTerminal()
        self.add_extension(self._terminal)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Apply the input clear boundary and carry the explicit response owner."""
        if stale_input(frame):
            return
        if isinstance(frame, RealtimeInputClearFrame):
            self._audio_buffer.clear()
            self._pre_speech_buffer.clear()
            self._audio_user_speaking = False
            self._user_turn_started = False
            return
        if isinstance(frame, UserStoppedSpeakingFrame):
            token = self._turn_stop_id.set(semantic_stop_id(frame))
            try:
                await super().process_frame(frame, direction)
            finally:
                self._turn_stop_id.reset(token)
            return
        response_id = frame.metadata.get(REALTIME_RESPONSE_OWNER) if isinstance(frame, LLMContextFrame) else None
        if response_id is None:
            await super().process_frame(frame, direction)
            return
        admitted, _ = await self._admit_turn(frame.speculation, response_id)
        if not admitted:
            return
        token = self._requested_response.set(response_id)
        try:
            await super().process_frame(frame, direction)
        finally:
            self._requested_response.reset(token)

    async def _start_text_turn(self, context: LLMContext | None, *, force: bool = False) -> None:
        response_id = self._requested_response.get()
        if response_id is None or context is None:
            await super()._start_text_turn(context, force=force)
            return
        self._queue_turn(lambda: self._run_requested_turn(context, response_id), name="nvidia-omni-realtime-turn")

    async def _run_requested_turn(self, context: LLMContext, response_id: str) -> None:
        await self._run_turn(context, response_id=response_id)

    async def _run_turn(self, context: LLMContext, *, response_id: str | None = None, **kwargs: Any) -> None:
        admitted, owner = await self._admit_turn(False, response_id)
        if not admitted:
            return
        if response_id is not None:
            self._completion_tracker.mark_answered(context)
        with self._terminal.track(owner):
            await super()._run_turn(context, **kwargs)

    async def get_chat_completions(self, context: LLMContext) -> AsyncIterator[ChatCompletionChunk]:
        """Retain explicit cutoffs in Omni's native completion stream."""
        return self._terminal.observe(await super().get_chat_completions(context))

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        """Associate native transcript, response, and cutoff frames with their turns."""
        if isinstance(frame, TranscriptionFrame) and (turn_stop_id := self._turn_stop_id.get()) is not None:
            frame.metadata[ASR_SEGMENT_END] = turn_stop_id
        self._terminal.tag(frame)
        await super().push_frame(frame, direction)
