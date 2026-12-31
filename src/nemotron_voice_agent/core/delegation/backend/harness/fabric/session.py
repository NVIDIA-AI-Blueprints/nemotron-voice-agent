# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relay buffered Fabric replies and exact native lifecycle evidence to Core."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Literal

from loguru import logger

from ..protocol import (
    CancelDispatch,
    Mailbox,
    MessageChunk,
    PromptDispatched,
    PromptEnded,
    PromptState,
    SessionBinding,
)
from ..usage import InvocationUsage

if TYPE_CHECKING:
    from nemo_fabric import EnvironmentHandle, RunResult, RunUsage
    from nemo_fabric.runtime import Runtime

    from .client import FabricClient


type FabricStopResult = Literal["stopped", "retryable", "unconfirmed"]


@dataclass
class FabricPrompt:
    """A Core prompt and its exact SDK request identifier."""

    state: PromptState
    usage: InvocationUsage
    ended: asyncio.Event = field(default_factory=asyncio.Event)
    listeners: dict[object, Callable[[PromptEnded], None]] = field(default_factory=dict)
    cancel_requested: bool = False


class FabricSession:
    """One native conversation and at most one foreground invocation."""

    def __init__(
        self, client: FabricClient, runtime: Runtime, environment: EnvironmentHandle | None, mailbox: Mailbox, role: str
    ):
        """Bind the native runtime to its Core mailbox."""
        self.client, self.runtime, self.environment, self.mailbox = client, runtime, environment, mailbox
        self.id = runtime.runtime_id
        self.capabilities = client.protocol.agent.capabilities
        self.binding = SessionBinding(
            connection_id=client.connection_id,
            session_id=self.id,
            protocol="fabric",
            protocol_version=None,
            transport=client.protocol.settings.environment.provider,
            role=role,
            peer_name=client.protocol.agent.name,
        )
        self._retired = False
        self._uncertain = False
        self._ready = True
        self._active: int | None = None
        self._prompts: dict[int, FabricPrompt] = {}
        self._running: asyncio.Task[None] | None = None
        self._closing: asyncio.Task[FabricStopResult] | None = None
        self._opening_retirement: asyncio.Future[bool] | None = None
        self._readiness: asyncio.Task[None] | None = None

    @property
    def alive(self) -> bool:
        """Whether the session can invoke the SDK again once idle."""
        return (
            self.client.alive
            and self._ready
            and not (self._retired or self._uncertain)
            and self.runtime.status == "active"
        )

    @property
    def outstanding(self) -> frozenset[int]:
        """Current prompts with no recorded terminal."""
        return frozenset() if self._active is None else frozenset((self._active,))

    @property
    def quiescent(self) -> bool:
        """Whether the runtime is known to have no active invocation."""
        return self._active is None and not self._uncertain

    def prompt(self, text: str, *, may_dispatch: Callable[[], bool] | None = None) -> int:
        """Schedule a single buffered invocation and return its local prompt number."""
        number = len(self._prompts) + 1
        invocation = f"native:{self.binding.connection_id}:{self.id}:{number}"
        self._prompts[number] = FabricPrompt(PromptState(invocation), InvocationUsage(self.binding, number, invocation))
        if not self.alive or not self.quiescent:
            self._end(number, error="the Fabric session is not available")
            return number
        self._active = number
        self._running = asyncio.create_task(self._invoke(number, text, may_dispatch), name="fabric-prompt")
        return number

    def prompt_state(self, prompt: int) -> PromptState:
        """Return the currently recorded state for this prompt."""
        return self._prompts[prompt].state

    def on_prompt_terminal(self, prompt: int, callback: Callable[[PromptEnded], None]) -> Callable[[], None]:
        """Observe just this prompt's terminal, even if it already arrived."""
        entry = self._prompts[prompt]
        token = object()
        entry.listeners[token] = callback
        if entry.state.terminal is not None:
            asyncio.get_running_loop().call_soon(self._notify, entry, token, entry.state.terminal)

        def unsubscribe() -> None:
            entry.listeners.pop(token, None)

        return unsubscribe

    @staticmethod
    def _notify(entry: FabricPrompt, token: object, terminal: PromptEnded) -> None:
        if callback := entry.listeners.pop(token, None):
            callback(terminal)

    async def _invoke(self, number: int, text: str, may_dispatch: Callable[[], bool] | None) -> None:
        entry = self._prompts[number]
        state = entry.state
        try:
            if not self.alive or entry.cancel_requested or (may_dispatch is not None and not may_dispatch()):
                self._end(number, error="the Fabric invocation was fenced before submission")
                return
            request = self.client.sdk.RunRequest(request_id=state.invocation_id, input=text)
            state.phase = "submitted"
            self._complete(number, await self.runtime.invoke(request=request))
        except asyncio.CancelledError:
            self._end(number, error="the Fabric invocation observer was cancelled")
            raise
        except Exception as error:
            logger.debug(
                "Fabric invocation {} failed with {} stage={} code={}",
                state.invocation_id,
                type(error).__name__,
                getattr(error, "stage", None),
                getattr(error, "code", None),
            )
            rejected = (
                self.binding.transport == "openshell"
                and isinstance(error, self.client.sdk.FabricRuntimeError)
                and error.stage == "invoke"
                and error.code == "host_unavailable"
                and self.runtime.runtime_id == self.id
                and self.runtime.status != "stopped"
            )
            self._end(number, error="the Fabric invocation did not return a confirmed terminal", rejected=rejected)

    def confirm_prompt_dispatch(self, prompt: int) -> PromptDispatched | None:
        """Record native handoff from tool contact or a matching terminal."""
        entry = self._prompts[prompt]
        state = entry.state
        if not state.may_have_dispatched:
            return None
        if state.phase == "submitted":
            state.phase = "dispatched"
            entry.usage.record(self.client.protocol.agent, dispatched=True)
        state.dispatched = True
        return PromptDispatched(prompt, state.invocation_id, "native_handoff")

    def _complete(self, number: int, result: RunResult) -> None:
        state = self.prompt_state(number)
        if (result.runtime_id, result.request_id) != (self.id, state.invocation_id):
            self._end(number, error="Fabric returned a terminal for a different invocation")
            return
        if (
            not state.dispatched
            and result.status in ("succeeded", "cancelled", "failed")
            and (event := self.confirm_prompt_dispatch(number))
        ):
            self.mailbox.put_nowait(event)
        counters = _usage(result.usage)
        if result.status == "succeeded":
            output = result.output
            response = output.get("response") if isinstance(output, Mapping) else output
            if isinstance(response, (Mapping, list)):
                response = json.dumps(response, ensure_ascii=False)
            if isinstance(response, str) and response.strip():
                self.mailbox.put_nowait(MessageChunk(state.invocation_id, response, number))
            else:
                logger.debug("Fabric invocation {} completed without a usable output.response", state.invocation_id)
            self._end(number, stop_reason="end_turn", usage=counters, confirmed=True)
        elif result.status == "cancelled":
            self._end(number, stop_reason="cancelled", usage=counters, confirmed=True)
        elif result.status == "failed":
            self._end(number, error="the Fabric invocation failed", usage=counters, confirmed=True)
        else:
            self._end(number, error="the Fabric invocation returned an unrecognized status", usage=counters)

    def _end(
        self,
        number: int,
        *,
        stop_reason: str | None = None,
        error: str | None = None,
        usage: Mapping[str, int] | None = None,
        confirmed: bool = False,
        rejected: bool = False,
    ) -> None:
        entry = self._prompts[number]
        state = entry.state
        terminal = PromptEnded(
            number,
            stop_reason,
            error=error,
            invocation_usage=usage,
            invocation_id=state.invocation_id,
            dispatch=(
                "dispatched"
                if state.dispatched
                else "unknown"
                if state.in_flight and not rejected
                else "not_dispatched"
            ),
            terminal_confirmed=confirmed,
        )
        state.phase, state.terminal = "ended", terminal
        if terminal.dispatch != "not_dispatched" and not confirmed:
            self._uncertain = True
        if self._active == number:
            self._active = None
        entry.usage.record(self.client.protocol.agent, terminal=terminal)
        self.mailbox.put_nowait(terminal)
        entry.ended.set()
        for token in tuple(entry.listeners):
            asyncio.get_running_loop().call_soon(self._notify, entry, token, terminal)

    async def cancel(self) -> CancelDispatch:
        """Fence a scheduled invocation or submit a native cancel of the current one."""
        if self._active is None:
            return "not_dispatched"
        entry = self._prompts[self._active]
        if not entry.state.in_flight:
            entry.cancel_requested = True
            return "not_dispatched"
        if entry.cancel_requested:
            return "unknown"
        entry.cancel_requested = True
        self._ready = False
        try:
            report = await self.runtime.cancel(
                request_id=entry.state.invocation_id, timeout_seconds=min(self.client.control_timeout, 300.0)
            )
        except self.client.sdk.FabricError as error:
            logger.debug("Fabric cancellation failed stage={} code={}", error.stage, error.code)
            return "unknown"
        logger.debug(
            "Fabric cancellation outcome={} reason={} readiness={}",
            report.outcome,
            report.reason_code,
            report.session_readiness,
        )
        self._ready = report.session_readiness == "ready" or (
            report.session_readiness == "unknown" and report.outcome in {"rejected", "unsupported"}
        )
        if report.outcome == "already_completed":
            if report.session_readiness == "unknown":
                self._readiness = asyncio.create_task(self._check_readiness(entry), name="fabric-session-ready")
            return "not_dispatched"
        if report.outcome in {"cancelled", "pending"}:
            return "dispatched"
        return "not_dispatched" if report.outcome in {"rejected", "unsupported"} else "unknown"

    async def _check_readiness(self, entry: FabricPrompt) -> None:
        await entry.ended.wait()
        terminal = entry.state.terminal
        if (
            not self._retired
            and self.quiescent
            and terminal is not None
            and terminal.terminal_confirmed
            and terminal.stop_reason == "end_turn"
        ):
            self._ready = await self.client.runtime_ready(self.id, self.environment)

    async def ended(self, prompt: int) -> None:
        """Await the exact prompt's recorded terminal."""
        await self._prompts[prompt].ended.wait()

    async def idle(self) -> None:
        """Join the invocation observer and any retirement needed to settle uncertainty."""
        if self._running is not None:
            await asyncio.shield(self._running)
        if self._readiness is not None:
            await asyncio.shield(self._readiness)
        if self._uncertain and self._closing is not None:
            await asyncio.shield(self._closing)

    def retire(self) -> bool:
        """Fence the session and start its native cleanup."""
        if self._closing is None:
            self._retired = True
            self._closing = asyncio.create_task(self._stop(), name="fabric-session-stop")
            self._closing.add_done_callback(self._confirm_opening_retired)
        return True

    def retire_opening(self, confirmed: asyncio.Future[bool] | None = None) -> asyncio.Future[bool]:
        """Confirm physical retirement of a session that its opener never adopted."""
        if self._opening_retirement is not None:
            return self._opening_retirement
        if confirmed is None:
            confirmed = asyncio.get_running_loop().create_future()
        self._opening_retirement = confirmed
        self.retire()
        if self._closing.done():
            self._confirm_opening_retired(self._closing)
        return confirmed

    def _confirm_opening_retired(self, closing: asyncio.Task[FabricStopResult]) -> None:
        stopped = not closing.cancelled() and closing.exception() is None and closing.result() == "stopped"
        confirmed = self._opening_retirement
        if confirmed is not None and not confirmed.done():
            confirmed.set_result(stopped)

    async def _stop(self) -> FabricStopResult:
        stop = partial(self.client.release_session, self, self._running)
        result = await self.client.retry_stop(stop, await stop())
        if result == "stopped":
            self._uncertain = False
        return result

    async def wait_closed(self) -> None:
        """Join this session's cleanup without starting a second pass."""
        if self._closing is None:
            self.retire()
        await asyncio.shield(self._closing)


def _usage(usage: RunUsage | None) -> dict[str, int]:
    if usage is None:
        return {}
    input_tokens = usage.get("input_tokens")
    cached_tokens = usage.get("cached_input_tokens")
    if input_tokens is not None and usage.get("input_tokens_include_cache") is False:
        input_tokens += cached_tokens or 0
    return {
        key: value
        for key, value in (
            ("inputTokens", input_tokens),
            ("outputTokens", usage.get("output_tokens")),
            ("totalTokens", usage.get("total_tokens")),
            ("cachedReadTokens", cached_tokens),
        )
        if value is not None
    }
