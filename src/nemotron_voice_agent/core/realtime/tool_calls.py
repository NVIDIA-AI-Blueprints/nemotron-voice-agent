# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-connection tool-call state shared by Realtime framework adapters."""

from __future__ import annotations

import asyncio
import json
import math
import os
from dataclasses import dataclass, field

from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError
from nemotron_voice_agent.core.realtime.tool_schema import MAX_CLIENT_TOOL_OUTPUT_BYTES

DEFAULT_CLIENT_TOOL_TIMEOUT_SECS = 120.0
_MAX_TRACKED_CALLS = 4096


def client_tool_timeout_secs() -> float:
    """Read the client tool deadline with the same default and minimum on every runtime."""
    try:
        value = float(os.getenv("REALTIME_CLIENT_TOOL_TIMEOUT_SECONDS", str(DEFAULT_CLIENT_TOOL_TIMEOUT_SECS)))
    except ValueError:
        return DEFAULT_CLIENT_TOOL_TIMEOUT_SECS
    return max(1.0, value) if math.isfinite(value) else DEFAULT_CLIENT_TOOL_TIMEOUT_SECS


@dataclass(slots=True)
class _ClientCall:
    name: str
    response_id: str | None = None
    published: bool = False
    delivery_settled: asyncio.Event = field(default_factory=asyncio.Event)
    submission_deadline: float | None = None
    response_done: asyncio.Event = field(default_factory=asyncio.Event)
    output: str | None = None
    failure: str | None = None
    output_submitted: bool = False
    output_settled: asyncio.Event = field(default_factory=asyncio.Event)
    applied: asyncio.Event = field(default_factory=asyncio.Event)

    def context_ready(self) -> bool:
        return self.applied.is_set() and (self.response_id is None or self.response_done.is_set())

    def fail(self, code: str) -> None:
        self.failure = code
        self.delivery_settled.set()
        self.output_settled.set()


class ClientToolCalls:
    """Correlate client outputs and gate continuation on wire and context completion.

    A connection uses this state on its own event loop. Each framework owns how
    to place a result in its conversational context and when to report that
    the result was applied.
    """

    def __init__(self, *, output_timeout_secs: float = DEFAULT_CLIENT_TOOL_TIMEOUT_SECS) -> None:
        """Initialize tracking with the deadline for each client output."""
        self._output_timeout_secs = output_timeout_secs
        self._calls: dict[str, _ClientCall] = {}
        self._mixed_server_calls: dict[str, asyncio.Event] = {}
        self._closed = False
        self._context_error: RealtimeProtocolError | None = None

    def _get_call(self, call_id: str, name: str) -> _ClientCall:
        call = self._calls.get(call_id)
        if call is not None:
            if call.name != name:
                raise RealtimeProtocolError("The provider reused a client tool call ID", "duplicate_call_id")
            return call
        if len(self._calls) >= _MAX_TRACKED_CALLS:
            retired_id = next(
                (key for key, tracked in self._calls.items() if tracked.context_ready()),
                None,
            )
            if retired_id is None:
                raise RealtimeProtocolError("Too many pending client tool calls", "client_tool_limit")
            self._calls.pop(retired_id)
        call = _ClientCall(name=name)
        self._calls[call_id] = call
        return call

    def reserve_call(self, call_id: str, name: str, response_id: str | None = None) -> None:
        """Hold provider entry as soon as the model requests a client function."""
        call = self._get_call(call_id, name)
        if response_id is not None:
            if call.response_id not in (None, response_id):
                raise RealtimeProtocolError("The provider reused a client tool call ID", "duplicate_call_id")
            call.response_id = response_id

    def call_emitted(self, *, call_id: str, name: str, response_id: str) -> bool:
        """Admit a tool output while its call is being published."""
        self.reserve_call(call_id, name, response_id)
        call = self._calls[call_id]
        if call.response_done.is_set():
            return False
        call.published = True
        return True

    def call_delivery_confirmed(self, call_id: str) -> None:
        """Start the client's submission window once the arguments are on the wire."""
        call = self._calls[call_id]
        if not call.delivery_settled.is_set():
            call.submission_deadline = asyncio.get_running_loop().time() + self._output_timeout_secs
            call.delivery_settled.set()

    def has_call(self, call_id: str) -> bool:
        """Return whether this call was published to the client."""
        call = self._calls.get(call_id)
        return call is not None and call.published

    def stage_output(self, *, call_id: str, output: str) -> None:
        """Accept exactly one UTF-8 output for a published, pending call."""
        call = self._calls.get(call_id)
        if call is None or not call.published:
            raise RealtimeProtocolError("Unknown client tool call ID", "invalid_item", param="item.call_id")
        if call.failure is not None:
            raise RealtimeProtocolError("Client tool call is finished", call.failure, param="item.call_id")
        if call.output_submitted:
            raise RealtimeProtocolError("Client tool output already submitted", "duplicate_call_output", "item.call_id")
        deadline = call.submission_deadline
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            call.fail("client_tool_timeout")
            raise RealtimeProtocolError("Client tool call is finished", "client_tool_timeout", param="item.call_id")
        if not isinstance(output, str):
            raise RealtimeProtocolError("function_call_output requires a string output", "invalid_item", "item.output")
        try:
            length = len(output.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise RealtimeProtocolError(
                "function_call_output must be valid UTF-8", "invalid_item", "item.output"
            ) from exc
        if length > MAX_CLIENT_TOOL_OUTPUT_BYTES:
            raise RealtimeProtocolError(
                f"function_call_output exceeds {MAX_CLIENT_TOOL_OUTPUT_BYTES} bytes", "invalid_item", "item.output"
            )
        call.output = output
        call.output_submitted = True
        call.delivery_settled.set()
        call.output_settled.set()

    def discard_unpublished_call(self, call_id: str) -> None:
        """Release a reservation whose function arguments never reached the client."""
        self._calls.pop(call_id, None)

    def response_finished(self, *, response_id: str, status: str) -> None:
        """Release accepted outputs after terminal egress and cancel any missing outputs."""
        for call in self._calls.values():
            if call.response_id == response_id and not call.response_done.is_set():
                call.response_done.set()
                if not call.output_settled.is_set() and (status != "completed" or not call.delivery_settled.is_set()):
                    call.fail("client_tool_call_cancelled")

    async def wait_for_result(self, call_id: str, name: str) -> str:
        """Bound the wait for submission and apply accepted output after terminal egress."""
        call = self._get_call(call_id, name)
        if self._closed and call.failure is None:
            call.fail("client_tool_call_cancelled")
        await call.delivery_settled.wait()
        try:
            async with asyncio.timeout_at(call.submission_deadline):
                await call.output_settled.wait()
        except TimeoutError:
            if not call.output_settled.is_set():
                call.fail("client_tool_timeout")
        if call.output_submitted:
            await call.response_done.wait()
        if call.failure is None and call.output is not None:
            return call.output
        return json.dumps({"error": call.failure or "client_tool_call_cancelled"})

    def mark_result_applied(self, call_id: str, *, applied: bool = True) -> None:
        """Record whether the framework applied the result in its actual context."""
        call = self._calls[call_id]
        if not applied and self._context_error is None:
            self._context_error = RealtimeProtocolError(
                "A client tool result could not be applied. Reconnect to start a new session.",
                "client_tool_context_unavailable",
                error_type="server_error",
            )
        call.output = None
        call.applied.set()

    def calls_missing_output(self) -> list[str]:
        """Return calls still awaiting an output from the client."""
        return [call_id for call_id, call in self._calls.items() if call.failure is None and not call.output_submitted]

    def outputs_applied(self) -> bool:
        """Return whether a new provider turn can use the client tool context."""
        if self._context_error is not None:
            raise self._context_error
        return not self._mixed_server_calls and all(call.context_ready() for call in self._calls.values())

    async def wait_outputs_applied(self, *, timeout: float) -> None:
        """Wait for terminal egress and for all published outputs to reach context."""
        try:
            async with asyncio.timeout(timeout):
                while not self.outputs_applied():
                    pending = [event.wait() for event in self._mixed_server_calls.values()]
                    for call in self._calls.values():
                        if call.response_id is not None and not call.response_done.is_set():
                            pending.append(call.response_done.wait())
                        if not call.applied.is_set():
                            pending.append(call.applied.wait())
                    await asyncio.gather(*pending)
        except TimeoutError as exc:
            self._context_error = RealtimeProtocolError(
                "Tool results were not applied before the deadline. Reconnect to start a new session.",
                "client_tool_context_timeout",
                error_type="server_error",
            )
            raise self._context_error from exc

    def track_mixed_server_call(self, call_id: str) -> None:
        """Make a server sibling part of the client-controlled continuation barrier."""
        self._mixed_server_calls.setdefault(call_id, asyncio.Event())

    def settle_mixed_server_call(self, call_id: str) -> None:
        """Release the continuation barrier for a completed or cancelled server sibling."""
        event = self._mixed_server_calls.pop(call_id, None)
        if event is not None:
            event.set()

    def is_mixed_server_call(self, call_id: str) -> bool:
        """Return whether this call shares a group with a client-owned function."""
        return call_id in self._mixed_server_calls

    def shutdown(self) -> None:
        """Release all pending waiters after connection shutdown."""
        self._closed = True
        for call in self._calls.values():
            call.response_done.set()
            if not call.applied.is_set():
                call.fail("client_tool_call_cancelled")
                call.applied.set()
        for event in self._mixed_server_calls.values():
            event.set()
        self._mixed_server_calls.clear()
