# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One IM session's backend LLM: the steer rule for its conductor, one task at a time, and one provider per model."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, ClassVar

from nemotron_voice_agent.core.delegation.backend.conductors import SteerOpenWork
from nemotron_voice_agent.core.delegation.backend.port import (
    BackendRun,
    Conductor,
    ControlContext,
    TaskContext,
    ToolSource,
)
from nemotron_voice_agent.core.delegation.backend.providers import Backend

from .run import LlmRun, Retryable

if TYPE_CHECKING:
    from .source import LlmSource


class LlmAdapter:
    """The backend of one IM session (``port.BackendAdapter``): one backend, never stacked."""

    max_running: ClassVar[int] = 1

    def __init__(
        self,
        source: LlmSource,
        *,
        tools: Sequence[ToolSource],
        retryable: Retryable,
        model_override: str | None = None,
    ):
        """Serve one IM session from ``source``, with its server tool sources and the failed rounds it tries again."""
        self.source, self.tools, self.retryable = source, tuple(tools), retryable
        self.model_override = model_override
        self.providers: dict[str | None, Backend] = {}

    def can_run_without_attachment(self) -> bool:
        """Whether every native tool effect is covered by the IM's attachment fence."""
        return True

    def conductor(self) -> Conductor:
        """Return the session's conductor: the steer rule, which places each request with no model call."""
        return SteerOpenWork()

    def usage_identity(self, task: TaskContext) -> dict:
        """Identify the resolved worker model, including when the request selected the default."""
        endpoint = self.source.endpoint(self.model_override or task.request().get("model"))
        return {
            "backend": "llm",
            "model": endpoint.model,
            "model_source": "configured_endpoint",
            "provider_api": endpoint.api,
        }

    def provider(self, model: str | None) -> Backend:
        """Return this session's provider of ``model``, made at its first round; ``ValueError`` if it is unlisted."""
        if model not in self.providers:
            self.providers[model] = self.source.make_provider(self.source.endpoint(model))
        return self.providers[model]

    async def format_result(self, model: str | None, payload: dict) -> dict | None:
        """Format the completed result with the worker's provider."""
        return await self.provider(model).format_result({**payload, "model": model})

    def start(self, task: TaskContext) -> LlmRun:
        """Return one task's run, an ``LlmRun``; no model call happens before its ``events()``."""
        return LlmRun(
            task,
            providers=self.provider,
            tools=task.tool_sources(self.tools),
            settings=self.source.settings,
            retryable=self.retryable,
            model_override=self.model_override,
        )

    def start_control(
        self,
        task: ControlContext,
        *,
        parent: BackendRun | None = None,
        prepare: Callable[[], Awaitable[None]] | None = None,
    ) -> LlmRun:
        """Return the same worker with only the invocation-bound Core tools and no business sources."""
        return LlmRun(
            task,
            providers=self.provider,
            tools=(),
            settings=self.source.settings,
            retryable=self.retryable,
            model_override=self.model_override,
            parent=parent,
            prepare=prepare,
        )

    def release_idle(self) -> None:
        """Release nothing: it keeps no idle session."""

    async def close(self) -> None:
        """Close every provider the session made."""
        providers, self.providers = list(self.providers.values()), {}
        await asyncio.gather(*(provider.close() for provider in providers), return_exceptions=True)
