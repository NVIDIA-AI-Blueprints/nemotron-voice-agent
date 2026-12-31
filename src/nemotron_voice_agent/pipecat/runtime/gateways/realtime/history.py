# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Carry Realtime response ownership through native Pipecat assistant history."""

from __future__ import annotations

from copy import copy
from dataclasses import replace

from pipecat.frames.frames import (
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    LLMContextFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection

from nemotron_voice_agent.core.realtime.conversation import ConversationState
from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER


class RealtimeAssistantAggregator(LLMAssistantAggregator):
    """Keep native tool continuations and optional playback history response-scoped."""

    def __init__(self, context: LLMContext, conversation: ConversationState, *, playback_history: bool = True) -> None:
        """Use session ownership for tools and track playback history when enabled."""
        super().__init__(context, _realtime_service_mode=False)
        self._conversation = conversation
        self._playback_history = playback_history
        self._item_id: str | None = None
        self._history: dict[str, list[LLMContextMessage]] = {}
        self._tool_continuation_owner: str | None = None

    async def reset(self) -> None:
        """Clear ownership along with the native deferred context push."""
        self._tool_continuation_owner = None
        await super().reset()

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        """Carry a tool's response ID to model admission across native queueing."""
        if (
            isinstance(frame, LLMContextFrame)
            and direction == FrameDirection.UPSTREAM
            and self._tool_continuation_owner is not None
        ):
            frame.metadata[REALTIME_RESPONSE_OWNER] = self._tool_continuation_owner
            self._tool_continuation_owner = None
        await super().push_frame(frame, direction)

    async def _handle_llm_start(self, frame: LLMFullResponseStartFrame) -> None:
        if self._tool_continuation_owner is not None:
            self._push_context_on_bot_stopped_speaking = False
        self._tool_continuation_owner = None
        if self._playback_history:
            self._item_id = self._conversation.response_items.get(frame.metadata.get(REALTIME_RESPONSE_OWNER, ""))
        await super()._handle_llm_start(frame)

    def _owns_active_response(self, response_id: str) -> bool:
        return self._conversation.response_id == response_id and self._conversation.response_status == "in_progress"

    def _remember_tool_owner(self, frame: FunctionCallResultFrame | FunctionCallCancelFrame) -> bool:
        """Keep a retired continuation from claiming an active response's batch."""
        pending_owner = self._tool_continuation_owner
        if pending_owner is not None and not self._owns_active_response(pending_owner):
            self._tool_continuation_owner = None
            self._context_push_owed = False
            self._push_context_on_bot_stopped_speaking = False

        call = self._function_calls_in_progress.get(frame.tool_call_id)
        owner = (call.metadata if call is not None else frame.metadata).get(REALTIME_RESPONSE_OWNER)
        if not self._context_push_owed and not self._push_context_on_bot_stopped_speaking:
            self._tool_continuation_owner = owner
        return owner is None or self._owns_active_response(owner)

    def _clear_unused_tool_owner(self) -> None:
        if not self._context_push_owed and not self._push_context_on_bot_stopped_speaking:
            self._tool_continuation_owner = None

    async def _handle_function_call_result(self, frame: FunctionCallResultFrame) -> None:
        if not self._remember_tool_owner(frame):
            frame = copy(frame)
            frame.run_llm = False
            if frame.properties is not None:
                frame.properties = replace(frame.properties, run_llm=False)
        try:
            await super()._handle_function_call_result(frame)
        finally:
            self._clear_unused_tool_owner()

    async def _handle_function_call_cancel(self, frame: FunctionCallCancelFrame) -> None:
        if not self._remember_tool_owner(frame):
            frame = copy(frame)
            frame.run_llm = False
        try:
            await super()._handle_function_call_cancel(frame)
        finally:
            self._clear_unused_tool_owner()

    async def _trigger_assistant_turn_stopped(self, *, interrupted: bool = False) -> None:
        await super()._trigger_assistant_turn_stopped(interrupted=interrupted)
        self._item_id = None

    async def _add_aggregation_to_context(self) -> str:
        aggregation = await super()._add_aggregation_to_context()
        item_id = self._item_id
        if aggregation and item_id is not None:
            self._history.setdefault(item_id, []).append(self._context.get_messages()[-1])
            if self._conversation.assistant_items[item_id].transcript_removed:
                self.discard_unheard(item_id)
        return aggregation

    def discard_unheard(self, item_id: str) -> None:
        """Remove only the assistant transcript owned by the truncated item."""
        removed = {id(message) for message in self._history.pop(item_id, ())}
        if removed:
            messages = self._context.get_messages()
            messages[:] = [message for message in messages if id(message) not in removed]

    def check_item(self, item_id: str) -> None:
        """Prevent edits to text already folded into a native history summary."""
        history = self._history.get(item_id)
        if history:
            retained = {id(message) for message in self._context.get_messages()}
            if any(id(message) not in retained for message in history):
                raise RealtimeProtocolError(
                    "Assistant audio is outside retained conversation history", "invalid_truncate", "item_id"
                )
