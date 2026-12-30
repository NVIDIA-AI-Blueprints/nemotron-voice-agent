# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Normalize tool deltas before LiveKit's native OpenAI stream parser."""

from __future__ import annotations

from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from livekit.plugins import openai as livekit_openai
from openai import AsyncStream

from nemotron_voice_agent.core.realtime.provider_stream import (
    ProviderOutcome,
    RealtimeProviderClient,
    ReasoningSummarySink,
    normalize_tool_stream,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from openai.types.chat import ChatCompletionChunk


@dataclass(frozen=True, slots=True)
class ProviderRequest:
    """The resolved request contract carried into the native LiveKit provider task."""

    outcome: ProviderOutcome
    tool_names: frozenset[str]
    tool_choice: str
    parallel_tool_calls: bool | None
    temperature_overridden: bool
    token_limit_overridden: bool
    reasoning_summary: ReasoningSummarySink | None = None


provider_request: ContextVar[ProviderRequest | None] = ContextVar("livekit_realtime_provider_request", default=None)


class _NormalizedStream:
    def __init__(self, stream: AsyncStream[ChatCompletionChunk], request: ProviderRequest) -> None:
        self._stream = stream
        self._entered_iteration = False
        self._chunks = self._iterate(request)

    async def _iterate(self, request: ProviderRequest) -> AsyncIterator[ChatCompletionChunk]:
        self._entered_iteration = True
        async with aclosing(
            normalize_tool_stream(
                self._stream,
                request.outcome,
                request.tool_names.__contains__,
                tool_choice=request.tool_choice,
                parallel_tool_calls=request.parallel_tool_calls,
                reasoning_summary=request.reasoning_summary,
            )
        ) as chunks:
            async for chunk in chunks:
                yield chunk

    def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        return self._chunks

    async def __aenter__(self) -> _NormalizedStream:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        try:
            await self._chunks.aclose()
        finally:
            if not self._entered_iteration:
                await self._stream.close()


class _ProviderClient(RealtimeProviderClient):
    async def post(self, path: str, *args: Any, **kwargs: Any) -> Any:
        request = provider_request.get()
        if path != "/chat/completions" or request is None:
            return await super().post(path, *args, **kwargs)
        options = kwargs.get("options") or {}
        extra = options.get("extra_json")
        if isinstance(extra, dict):
            owned = {"tools", "tool_choice", "parallel_tool_calls"}
            if request.temperature_overridden:
                owned.add("temperature")
            if request.token_limit_overridden:
                owned.update(("max_completion_tokens", "max_tokens"))
            if owned & extra.keys():
                kwargs["options"] = {
                    **options,
                    "extra_json": {key: value for key, value in extra.items() if key not in owned},
                }
        async with request.outcome.waiting():
            response = await super().post(path, *args, **kwargs)
        return _NormalizedStream(response, request) if isinstance(response, AsyncStream) else response


class RealtimeChatModel(livekit_openai.LLM):
    """Use LiveKit's native chat parser with a normalized provider stream."""

    def __init__(self, *, api_key: str, base_url: str, **kwargs: Any) -> None:
        """Create the provider client owned by this Realtime model."""
        self._realtime_client = _ProviderClient(api_key=api_key, base_url=base_url, max_retries=0)
        super().__init__(client=self._realtime_client, **kwargs)

    async def aclose(self) -> None:
        """Release the native model and its Realtime provider client."""
        try:
            await super().aclose()
        finally:
            await self._realtime_client.close()
