# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider and media interface for a Realtime session."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from nemotron_voice_agent.core.realtime.settings import RealtimeSettings


@dataclass(frozen=True, slots=True)
class ResponseRequest:
    """Snapshot of model input for one requested response."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    tool_choice: str
    modality: str = "audio"
    temperature: float | None = None
    max_output_tokens: int | None = None
    parallel_tool_calls: bool | None = None
    reasoning_events: bool = False


class ResponseSink(Protocol):
    """Receive deltas from one response in delivery order."""

    async def text(self, delta: str) -> None:
        """Publish model text or a transcript delta."""

    async def audio(self, pcm: bytes) -> None:
        """Publish signed little-endian mono PCM at the configured output rate."""

    async def reasoning_summary(self, reasoning_id: str, delta: str | None) -> None:
        """Publish an explicitly displayable summary fragment or terminal boundary."""

    async def function_call(self, call_id: str, name: str, arguments: str) -> None:
        """Publish a fully formed client-owned function call."""

    def provider_finished(self, reason: str) -> None:
        """Save the provider's terminal disposition for response.done."""

    def speech_failed(self) -> None:
        """Mark synthesized speech as incomplete for the next model request."""


class InputSink(Protocol):
    """Receive native server voice activity and committed transcripts."""

    async def speech_started(self, offset_ms: int | None = None) -> None:
        """Signal the start of a detected user turn."""

    async def speech_stopped(self, offset_ms: int | None = None) -> None:
        """Signal the end of a detected user turn."""

    async def transcript(self, text: str) -> None:
        """Deliver a finalized server-VAD user transcript."""

    async def failed(self) -> None:
        """Signal that the native session can no longer accept input."""


class RealtimeAdapter(Protocol):
    """Use a runtime to deliver model and media operations for one connection."""

    async def start(self, settings: RealtimeSettings, input_sink: InputSink) -> None:
        """Start the runtime with the negotiated settings."""

    async def update(self, settings: RealtimeSettings) -> None:
        """Apply a validated settings snapshot."""

    async def feed_audio(self, pcm: bytes) -> None:
        """Submit signed little-endian mono PCM at the configured input rate."""

    async def clear_audio(self) -> None:
        """Drop the current uncommitted input."""

    async def commit_audio(self) -> str:
        """Commit manually buffered audio and return its transcript."""

    async def generate(self, request: ResponseRequest, sink: ResponseSink) -> None:
        """Generate one response and wait for its output to finish."""

    async def interrupt(self) -> None:
        """Stop active generation and playback."""

    async def close(self) -> None:
        """Release all resources for this connection."""
