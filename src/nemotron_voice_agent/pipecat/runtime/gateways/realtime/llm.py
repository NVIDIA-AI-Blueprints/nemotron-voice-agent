# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipecat LLM configuration for function calls that a Realtime client owns."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from openai import DefaultAsyncHttpxClient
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
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.async_tool_llm_extension import AsyncToolLLMExtension
from pipecat.services.base_llm_extension import LLMExtensionTool
from pipecat.services.llm_service import FunctionCallRegistryItem, LLMService
from pipecat.services.nvidia.llm import NvidiaLLMService
from pipecat.utils.errors import ErrorCategory, classify_http_exception
from pipecat.utils.http import connection_limits

from nemotron_voice_agent.core.realtime.provider_stream import (
    ProviderFailure,
    ProviderOutcome,
    RealtimeProviderClient,
    normalize_tool_stream,
)
from nemotron_voice_agent.core.realtime.response_outcome import PROVIDER_ERROR_MESSAGE
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER

REALTIME_PROVIDER_OUTCOME = "nva_realtime_provider_outcome"
TurnAdmission = Callable[[bool, str | None], Awaitable[tuple[bool, str | None]]]
EmitReasoning = Callable[[str, str, str | None], Awaitable[None]]
_OWNED_FRAMES = (
    ErrorFrame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
_MAX_AUTOMATIC_TOOL_ROUNDS = 8


@dataclass(slots=True)
class _ProviderTurn:
    response_id: str | None
    task: asyncio.Task | None
    outcome: ProviderOutcome = field(default_factory=ProviderOutcome)
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    available_tools: frozenset[str] | None = None


_provider_turn: ContextVar[_ProviderTurn | None] = ContextVar("realtime_provider_turn", default=None)


class RealtimeNvidiaLLMService(NvidiaLLMService):
    """Own the Realtime turn and normalize the HTTP model stream."""

    def __init__(
        self,
        *,
        admit_turn: TurnAdmission,
        parallel_tool_calls: bool | None = None,
        emit_reasoning: EmitReasoning | None = None,
        **kwargs: Any,
    ) -> None:
        """Wire the Realtime session's provider-entry check."""
        super().__init__(**kwargs)
        self._admit_turn = admit_turn
        self._parallel_tool_calls = parallel_tool_calls
        self._emit_reasoning = emit_reasoning
        self._tool_round_owner: str | None = None
        self._tool_rounds = 0

    def create_client(
        self, api_key=None, base_url=None, organization=None, project=None, default_headers=None, **_kwargs: Any
    ) -> RealtimeProviderClient:
        """Keep Pipecat's HTTP pool settings while checking raw Realtime tool indexes."""
        return RealtimeProviderClient(
            api_key=api_key,
            base_url=base_url,
            organization=organization,
            project=project,
            http_client=DefaultAsyncHttpxClient(
                limits=connection_limits(max_keepalive_connections=100, max_connections=1000, keepalive_expiry=None)
            ),
            default_headers=default_headers,
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Gate conversational inference from either side of the model."""
        if not isinstance(frame, LLMContextFrame):
            await super().process_frame(frame, direction)
            return
        admitted, response_id = await self._admit_turn(frame.speculation, frame.metadata.get(REALTIME_RESPONSE_OWNER))
        if not admitted:
            return
        token = _provider_turn.set(_ProviderTurn(response_id, asyncio.current_task()))
        try:
            await super().process_frame(frame, direction)
        finally:
            _provider_turn.reset(token)

    async def get_chat_completions(self, context: LLMContext) -> AsyncIterator[ChatCompletionChunk]:
        """Buffer tool fragments only for conversational Realtime inference."""
        turn = _provider_turn.get()
        if turn is None:
            return await super().get_chat_completions(context)
        if isinstance(context.tool_choice, (str, dict)):
            turn.tool_choice = context.tool_choice
        turn.parallel_tool_calls = self._parallel_tool_calls
        async with turn.outcome.waiting():
            stream = await super().get_chat_completions(context)
        has_tool = turn.available_tools.__contains__ if turn.available_tools is not None else self.has_function
        return normalize_tool_stream(
            stream,
            turn.outcome,
            has_tool,
            tool_choice=turn.tool_choice,
            parallel_tool_calls=turn.parallel_tool_calls,
            authorize_batch=self._authorize_tool_batch,
            reasoning_summary=partial(self._emit_reasoning, turn.response_id)
            if self._emit_reasoning is not None and turn.response_id is not None
            else None,
        )

    def build_chat_completion_params(self, params_from_context: Any) -> dict[str, Any]:
        """Project and record the tool contract of the actual Realtime provider request."""
        params = super().build_chat_completion_params(params_from_context)
        turn = _provider_turn.get()
        if turn is None:
            return params
        tools = params_from_context["tools"]
        params["tools"] = tools
        turn.available_tools = (
            frozenset(tool["function"]["name"] for tool in tools if tool.get("type") == "function")
            if isinstance(tools, list)
            else frozenset()
        )
        extra = params.get("extra_body")
        extra = dict(extra) if isinstance(extra, dict) else {}
        extra.pop("tools", None)
        if turn.tool_choice is not None and turn.available_tools:
            params["tool_choice"] = turn.tool_choice
            extra.pop("tool_choice", None)
        if turn.parallel_tool_calls is not None and turn.available_tools:
            params["parallel_tool_calls"] = turn.parallel_tool_calls
            extra.pop("parallel_tool_calls", None)
        if "extra_body" in params and isinstance(params["extra_body"], dict):
            params["extra_body"] = extra
        provider_choice = extra.get("tool_choice", params.get("tool_choice"))
        if turn.tool_choice is None and isinstance(provider_choice, (str, dict)):
            turn.tool_choice = provider_choice
        provider_parallel = extra.get("parallel_tool_calls", params.get("parallel_tool_calls"))
        if turn.parallel_tool_calls is None and isinstance(provider_parallel, bool):
            turn.parallel_tool_calls = provider_parallel
        return params

    def _authorize_tool_batch(self, names: tuple[str, ...]) -> None:
        turn = _provider_turn.get()
        if turn is None or turn.response_id is None:
            return
        extension = self.get_extension(RealtimeAsyncToolExtension)
        if extension is not None and any(extension.owns_tool(name) for name in names):
            return
        if self._tool_round_owner != turn.response_id:
            self._tool_round_owner = turn.response_id
            self._tool_rounds = 0
        if self._tool_rounds >= _MAX_AUTOMATIC_TOOL_ROUNDS:
            raise ProviderFailure("server_tool_round_limit", "The response exceeded its automatic tool-round limit.")
        self._tool_rounds += 1

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        """Mark provider frames with their owning response before observers see them."""
        turn = _provider_turn.get()
        if turn is not None and turn.response_id is not None and isinstance(frame, _OWNED_FRAMES):
            frame.metadata[REALTIME_RESPONSE_OWNER] = turn.response_id
            if isinstance(frame, LLMTextFrame) and frame.text.strip():
                turn.outcome.saw_text = True
            elif isinstance(frame, (ErrorFrame, LLMFullResponseEndFrame)):
                if (
                    isinstance(frame, ErrorFrame)
                    and asyncio.current_task() is turn.task
                    and turn.outcome.failure is None
                ):
                    turn.outcome.failure = ProviderFailure("provider_error", PROVIDER_ERROR_MESSAGE)
                frame.metadata[REALTIME_PROVIDER_OUTCOME] = turn.outcome
        await super().push_frame(frame, direction)

    async def push_error_frame(self, error: ErrorFrame, force_treat_as_permanent: bool = False) -> None:
        """Keep a request-specific model rejection from disabling the session's LLM."""
        turn = _provider_turn.get()
        if turn is not None and asyncio.current_task() is turn.task and not force_treat_as_permanent:
            category = error.category
            if category is None and error.exception is not None:
                category = self._classify_error(error.exception) or classify_http_exception(error.exception)
            if category == ErrorCategory.INVALID_REQUEST:
                error.category = ErrorCategory.APPLICATION
        await super().push_error_frame(error, force_treat_as_permanent=force_treat_as_permanent)


class RealtimeAsyncToolExtension(AsyncToolLLMExtension):
    """Keep normal async-tool behavior for calls that the Pipecat app owns."""

    def __init__(self, client_tool_names: frozenset[str], reserve_call: Callable[[str, str, str | None], None]) -> None:
        """Record registrations whose result and continuation the client controls."""
        super().__init__()
        self._client_tool_names = client_tool_names
        self._reserve_call = reserve_call

    def owns_tool(self, name: str) -> bool:
        """Return whether the connected client owns this registered tool."""
        return name in self._client_tool_names

    async def filter_push_frame(self, frame: Frame, direction: FrameDirection) -> list[Frame]:
        """Reserve client calls before Pipecat queues asynchronous observers."""
        turn = _provider_turn.get()
        response_id = turn.response_id if turn is not None else None
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, FunctionCallsStartedFrame):
            for call in frame.function_calls:
                if call.function_name in self._client_tool_names and call.tool_call_id:
                    self._reserve_call(call.tool_call_id, call.function_name, response_id)
        return await super().filter_push_frame(frame, direction)

    def builtin_tools(self, registered: Mapping[str | None, FunctionCallRegistryItem]) -> list[LLMExtensionTool]:
        """Publish async-tool controls and guidance only for app-owned tools."""
        return super().builtin_tools(
            {name: item for name, item in registered.items() if name not in self._client_tool_names}
        )


async def reserve_realtime_tool_continuations(
    llm: LLMService, client_tool_names: frozenset[str], reserve_call: Callable[[str, str, str | None], None]
) -> None:
    """Replace Pipecat's async extension before the pipeline starts."""
    builtin = llm.get_extension(AsyncToolLLMExtension)
    if builtin is not None:
        await llm._detach_extension(builtin)
    llm.add_extension(RealtimeAsyncToolExtension(client_tool_names, reserve_call))
