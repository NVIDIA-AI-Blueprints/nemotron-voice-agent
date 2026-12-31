# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Client-executed Realtime functions and their Pipecat continuation policy."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from loguru import logger
from pipecat.adapters.llm.schemas.tools_schema import AdapterType, ToolsSchema
from pipecat.frames.frames import (
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams, LLMService

from nemotron_voice_agent.core.realtime.conversation import ConversationState
from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError
from nemotron_voice_agent.core.realtime.tool_calls import ClientToolCalls
from nemotron_voice_agent.core.realtime.tool_schema import (
    MAX_CLIENT_TOOL_OUTPUT_BYTES as MAX_CLIENT_TOOL_OUTPUT_BYTES,
)
from nemotron_voice_agent.core.realtime.tool_schema import normalize_client_tools as normalize_client_tools
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.llm import reserve_realtime_tool_continuations

CLIENT_TOOLS_CAPABILITY = "realtime_client_tools"


def _restore_exact_output(context: LLMContext, call_id: str, output: str) -> bool:
    """Use the original string in the tool message and remove its async final notification."""
    messages = context.get_messages()
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "tool" and message.get("tool_call_id") == call_id:
            message["content"] = output
            break
    else:
        return False
    context.set_messages(
        [
            message
            for message in messages
            if not (
                isinstance(message, dict)
                and message.get("role") == "developer"
                and (payload := async_tool_messages.parse_message(message)) is not None
                and payload.tool_call_id == call_id
            )
        ]
    )
    return True


class RealtimeClientTools:
    """Track function calls per session until their outputs are applied by Pipecat."""

    def __init__(
        self,
        tools: list[dict[str, Any]],
        *,
        scope_id: str,
        output_timeout_secs: float,
        conversation: ConversationState | None = None,
    ) -> None:
        """Keep session function definitions and output deadline."""
        self._scope_id = scope_id
        self.tools = normalize_client_tools(tools)
        self.names = frozenset(tool["name"] for tool in self.tools)
        self._calls = ClientToolCalls(output_timeout_secs=output_timeout_secs)
        self._context: LLMContext | None = None
        self._conversation = conversation

    async def configure(
        self, llm: LLMService, trusted_tools: ToolsSchema | None, trusted_tool_names: Iterable[str] = ()
    ) -> ToolsSchema:
        """Register session functions and project their unmodified schemas into OpenAI Chat Completions."""
        trusted_names = set(trusted_tool_names)
        standard = list(trusted_tools.standard_tools) if trusted_tools else []
        trusted_names.update(tool.name for tool in standard)
        custom = dict(trusted_tools.custom_tools or {}) if trusted_tools else {}
        openai_tools = list(custom.get(AdapterType.OPENAI, []))
        trusted_names.update(
            spec["name"]
            for tool in openai_tools
            if isinstance(spec := tool.get("function"), dict) and isinstance(spec.get("name"), str)
        )
        collisions = sorted(name for name in self.names if name in trusted_names or llm.has_function(name))
        if collisions:
            raise ValueError(f"session.tools: names conflict with server tools: {', '.join(collisions)}")
        direct = {tool.name: tool.function for tool in trusted_tools.direct_functions} if trusted_tools else {}
        for tool in self.tools:
            spec = {key: value for key, value in tool.items() if key != "type"}
            llm.register_function(tool["name"], self._handle_call, cancel_on_interruption=False)
            openai_tools.append({"type": "function", "function": spec})
        custom[AdapterType.OPENAI] = openai_tools
        await reserve_realtime_tool_continuations(llm, self.names, self._reserve_call)
        return ToolsSchema([direct.get(tool.name, tool) for tool in standard], custom_tools=custom)

    def _reserve_call(self, call_id: str, name: str, response_id: str | None) -> None:
        self._calls.reserve_call(call_id, name, response_id)
        conversation = self._conversation
        if (
            conversation is not None
            and response_id is not None
            and (response_id != conversation.response_id or conversation.response_status != "in_progress")
        ):
            self._calls.response_finished(response_id=response_id, status="cancelled")

    def bind_context(self, context: LLMContext) -> None:
        """Use the assistant aggregator's context even if provider requests get private copies."""
        self._context = context

    def public_name(self, function_name: str) -> str | None:
        """Return the wire name for a client-owned function."""
        return function_name if function_name in self.names else None

    def call_emitted(self, *, call_id: str, name: str, response_id: str) -> bool:
        """Admit a tool output while its call is being published."""
        return self._calls.call_emitted(call_id=call_id, name=name, response_id=response_id)

    def call_delivery_confirmed(self, call_id: str) -> None:
        """Start the client deadline after the tool arguments leave the transport."""
        self._calls.call_delivery_confirmed(call_id)

    def has_call(self, call_id: str) -> bool:
        """Return whether this call was published to the client."""
        return self._calls.has_call(call_id)

    async def _handle_call(self, params: FunctionCallParams) -> None:
        call_id = params.tool_call_id
        result = await self._calls.wait_for_result(call_id=call_id, name=params.function_name)

        async def on_context_updated() -> None:
            context = self._context if self._context is not None else params.context
            self._calls.mark_result_applied(call_id, applied=_restore_exact_output(context, call_id, result))

        await params.result_callback(
            result,
            properties=FunctionCallResultProperties(run_llm=False, on_context_updated=on_context_updated),
        )

    async def stage_output(self, *, call_id: str, output: str) -> None:
        """Accept an output for the published client call."""
        self._calls.stage_output(call_id=call_id, output=output)

    async def response_finished(self, *, response_id: str, status: str) -> None:
        """Settle the calls belonging to one response."""
        self._calls.response_finished(response_id=response_id, status=status)

    def calls_missing_output(self) -> list[str]:
        """Return model-requested calls still waiting for their client."""
        return self._calls.calls_missing_output()

    def outputs_applied(self) -> bool:
        """Check the shared context barrier immediately before a native model run."""
        return self._calls.outputs_applied()

    async def wait_outputs_applied(self, *, timeout: float) -> None:
        """Wait for accepted outputs and server siblings to reach context."""
        try:
            await self._calls.wait_outputs_applied(timeout=timeout)
        except RealtimeProtocolError:
            logger.warning(f"Realtime tool continuation could not settle in session {self._scope_id}")
            raise

    def track_mixed_server_call(self, call_id: str) -> None:
        """Bind a server sibling to the continuation barrier."""
        self._calls.track_mixed_server_call(call_id)

    def settle_mixed_server_call(self, call_id: str) -> None:
        """Release a completed or cancelled server sibling."""
        self._calls.settle_mixed_server_call(call_id)

    def is_mixed_server_call(self, call_id: str) -> bool:
        """Return whether a call is a server sibling of a client function."""
        return self._calls.is_mixed_server_call(call_id)

    def shutdown(self) -> None:
        """Release all pending tool calls."""
        self._calls.shutdown()


class RealtimeToolResultPolicy(FrameProcessor):
    """Keep a mixed round under the client's control even if its server tools finish last."""

    def __init__(self, client_tools: RealtimeClientTools, assistant_aggregator: LLMAssistantAggregator) -> None:
        """Release cancelled server calls only after the assistant aggregator updates context."""
        super().__init__()
        self._client_tools = client_tools
        self._pending_cancellations: set[str] = set()
        client_tools.bind_context(assistant_aggregator.context)
        assistant_aggregator.add_event_handler("on_after_process_frame", self._after_assistant_frame)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Suppress server inference and wait until mixed tool results reach context."""
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, FunctionCallsStartedFrame):
                calls = frame.function_calls
                if any(self._client_tools.public_name(call.function_name) is not None for call in calls):
                    for call in calls:
                        if self._client_tools.public_name(call.function_name) is None:
                            self._client_tools.track_mixed_server_call(call.tool_call_id)
            elif isinstance(frame, FunctionCallResultFrame) and self._client_tools.is_mixed_server_call(
                frame.tool_call_id
            ):
                self._hold_server_result(frame)
            elif isinstance(frame, FunctionCallCancelFrame) and self._client_tools.is_mixed_server_call(
                frame.tool_call_id
            ):
                frame.run_llm = False
                self._pending_cancellations.add(frame.tool_call_id)
        await self.push_frame(frame, direction)

    async def _after_assistant_frame(self, assistant_aggregator: LLMAssistantAggregator, frame: Frame) -> None:
        if not isinstance(frame, (FunctionCallCancelFrame, FunctionCallInProgressFrame)):
            return
        call_id = frame.tool_call_id
        if call_id not in self._pending_cancellations:
            return
        if not self._client_tools.is_mixed_server_call(call_id):
            self._pending_cancellations.discard(call_id)
            return
        cancelled_message = async_tool_messages.build_cancelled_message(call_id)
        for message in assistant_aggregator.context.get_messages():
            if message == cancelled_message or (
                isinstance(message, dict)
                and message.get("role") == "tool"
                and message.get("tool_call_id") == call_id
                and message.get("content") == "CANCELLED"
            ):
                self._pending_cancellations.discard(call_id)
                self._client_tools.settle_mixed_server_call(call_id)
                return

    def _hold_server_result(self, frame: FunctionCallResultFrame) -> None:
        properties = frame.properties or FunctionCallResultProperties()
        prior_callback = properties.on_context_updated

        async def on_context_updated() -> None:
            if properties.is_final:
                self._client_tools.settle_mixed_server_call(frame.tool_call_id)
            if prior_callback is not None:
                await prior_callback()

        frame.properties = replace(properties, run_llm=False, on_context_updated=on_context_updated)
