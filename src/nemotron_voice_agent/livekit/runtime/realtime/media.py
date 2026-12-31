# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connect mono PCM gateway audio to a headless LiveKit AgentSession."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable

from livekit import rtc
from livekit.agents.voice import io

from nemotron_voice_agent.core.realtime.settings import DEFAULT_PCM_RATE

_PCM_BYTES = 2
_FRAME_MS = 20
_MAX_INPUT_FRAMES = 24


class AudioInput(io.AudioInput):
    """Feed bounded PCM frames and let a manual commit wait for delivery to LiveKit."""

    def __init__(self) -> None:
        """Create an input source for one gateway connection."""
        super().__init__(label="Realtime audio input")
        self._frames: deque[rtc.AudioFrame] = deque()
        self._changed = asyncio.Event()
        self._delivering = False
        self._generation = 0
        self._closed = False
        self._wire_rate = DEFAULT_PCM_RATE
        self._resampler: rtc.AudioResampler | None = None

    async def __anext__(self) -> rtc.AudioFrame:
        """Acknowledge the previous frame when LiveKit asks for the next one."""
        if self._delivering:
            self._delivering = False
            self._changed.set()
        while not self._frames:
            if self._closed:
                raise StopAsyncIteration
            await self._wait_for_change()
        self._delivering = True
        frame = self._frames.popleft()
        self._changed.set()
        return frame

    async def append(self, pcm: bytes, sample_rate: int) -> None:
        """Convert negotiated PCM to the stable sample rate used by native VAD."""
        if len(pcm) % _PCM_BYTES or sample_rate <= 0:
            raise ValueError("Realtime input requires PCM16 samples with a positive sample rate")
        self._require_open()
        if sample_rate != self._wire_rate:
            self._wire_rate = sample_rate
            self._resampler = (
                None if sample_rate == DEFAULT_PCM_RATE else rtc.AudioResampler(sample_rate, DEFAULT_PCM_RATE)
            )
        converter = self._resampler
        packet_bytes = max(1, sample_rate * _FRAME_MS // 1000) * _PCM_BYTES
        generation = self._generation
        for offset in range(0, len(pcm), packet_bytes):
            if generation != self._generation:
                return
            packet = pcm[offset : offset + packet_bytes]
            frame = rtc.AudioFrame(packet, sample_rate, 1, len(packet) // _PCM_BYTES)
            for ready in converter.push(frame) if converter is not None else (frame,):
                await self._queue_frame(ready, generation)

    async def drain(self) -> None:
        """Flush converted audio and wait until LiveKit has taken every frame."""
        self._require_open()
        if self._resampler is not None:
            tail = self._resampler.flush()
            self._reset_converter()
            generation = self._generation
            for frame in tail:
                await self._queue_frame(frame, generation)
        while self._frames or self._delivering:
            await self._wait_for_change()
            self._require_open()

    def clear(self) -> None:
        """Discard input packets which have not entered the SDK."""
        self._generation += 1
        self._frames.clear()
        self._reset_converter()
        self._changed.set()

    def close(self) -> None:
        """Release blocked writers, readers and manual drain waits."""
        self._closed = True
        self.clear()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("LiveKit Realtime audio input closed")

    async def _queue_frame(self, frame: rtc.AudioFrame, generation: int) -> None:
        while len(self._frames) >= _MAX_INPUT_FRAMES and generation == self._generation:
            await self._wait_for_change()
            self._require_open()
        if generation == self._generation:
            self._frames.append(frame)
            self._changed.set()

    def _reset_converter(self) -> None:
        self._resampler = None
        self._wire_rate = DEFAULT_PCM_RATE

    async def _wait_for_change(self) -> None:
        self._changed.clear()
        await self._changed.wait()


class AudioOutput(io.AudioOutput):
    """Stream synthesized PCM to the current response and settle its SDK playout."""

    def __init__(self, sample_rate: int) -> None:
        """Create an unbound sink at the negotiated output rate."""
        super().__init__(
            label="Realtime audio output",
            capabilities=io.AudioOutputCapabilities(pause=False),
            sample_rate=sample_rate,
        )
        self._send: Callable[[bytes], Awaitable[None]] | None = None
        self._generation = 0
        self._duration = 0.0
        self._active = False
        self.error: Exception | None = None

    def bind(self, send: Callable[[bytes], Awaitable[None]], sample_rate: int) -> None:
        """Give the next response its own output callback and sample rate."""
        self.clear_buffer()
        self._send = send
        self._sample_rate = sample_rate
        self.error = None

    def unbind(self) -> None:
        """Drop the response callback once the speech handle exits."""
        self.clear_buffer()
        self._send = None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        """Send one frame and account for only bytes accepted by the sink."""
        send = self._send
        if send is None:
            return
        generation = self._generation
        await super().capture_frame(frame)
        self._active = True
        try:
            await send(bytes(frame.data))
        except Exception as exc:
            if generation == self._generation:
                self.error = exc
                self.clear_buffer()
            raise
        if generation == self._generation:
            if not self._duration:
                self.on_playback_started(created_at=time.time())
            self._duration += frame.duration

    def flush(self) -> None:
        """Tell LiveKit all submitted samples reached the WebSocket sink."""
        super().flush()
        self._finish(interrupted=False)

    def clear_buffer(self) -> None:
        """Invalidate any in-flight frame and release the current speech handle."""
        super().flush()
        self._generation += 1
        self._finish(interrupted=True)

    def _finish(self, *, interrupted: bool) -> None:
        if not self._active:
            return
        duration = self._duration
        self._duration = 0.0
        self._active = False
        self.on_playback_finished(playback_position=duration, interrupted=interrupted)
