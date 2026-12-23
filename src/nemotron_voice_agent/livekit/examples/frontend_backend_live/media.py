# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live audio edges for a roomless LiveKit AgentSession."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

import av
from livekit import rtc
from livekit.agents.voice import io

from nemotron_voice_agent.core.live.protocol import AudioFormat

PCM_BYTES = 2
FRAME_MS = 20
G711_CODECS = {"audio/pcmu": "pcm_mulaw", "audio/pcma": "pcm_alaw"}


class WireAudio:
    """Convert the negotiated Live WebSocket audio to and from mono PCM16."""

    def __init__(self, audio_format: AudioFormat):
        """Build only the codecs needed for the selected format."""
        self.rate = audio_format.rate
        codec = G711_CODECS.get(audio_format.type)
        self.decoder = self._codec(codec, "r") if codec else None
        self.encoder = self._codec(codec, "w") if codec else None

    def _codec(self, name: str, mode: str):
        context = av.CodecContext.create(name, mode)
        context.sample_rate = self.rate
        context.layout = "mono"
        if mode == "w":
            context.format = "s16"
        return context

    def decode(self, data: bytes) -> bytes:
        """Return mono PCM16 at the wire sample rate."""
        if self.decoder is None:
            return data
        return b"".join(
            bytes(frame.planes[0])[: frame.samples * PCM_BYTES] for frame in self.decoder.decode(av.Packet(data))
        )

    def encode(self, data: bytes) -> bytes:
        """Encode mono PCM16 at the wire sample rate."""
        if self.encoder is None:
            return data
        frame = av.AudioFrame(format="s16", layout="mono", samples=len(data) // PCM_BYTES)
        frame.sample_rate = self.rate
        frame.planes[0].update(data)
        return b"".join(bytes(packet) for packet in self.encoder.encode(frame))


class AudioIn(io.AudioInput):
    """Feed caller audio to the SDK, with backpressure and a gateway input clock."""

    def __init__(self, advance_clock: Callable[[int], Awaitable[None]]):
        """Start an empty source for this session."""
        super().__init__(label="Live audio input")
        self._frames: asyncio.Queue[tuple[int, rtc.AudioFrame]] = asyncio.Queue(maxsize=12)
        self._duration = 0.0
        self._muted = False
        self._mute_generation = 0
        self._advance_clock = advance_clock

    async def __anext__(self) -> rtc.AudioFrame:
        """Read the next frame that belongs to the current mute generation."""
        while True:
            generation, frame = await self._frames.get()
            if generation == self._mute_generation:
                return frame

    async def feed(self, frame: rtc.AudioFrame) -> None:
        """Count incoming audio even when muting drops it."""
        generation = self._mute_generation if not self._muted else None
        self._duration += frame.duration
        await self._advance_clock(round(1000 * self._duration))
        if generation is not None and generation == self._mute_generation:
            await self._frames.put((generation, frame))

    def mute(self, muted: bool) -> None:
        """Apply mute and invalidate buffered and in-flight audio."""
        self._muted = muted
        if muted:
            self._mute_generation += 1
            while not self._frames.empty():
                self._frames.get_nowait()


class AudioOut(io.AudioOutput):
    """Pace a live audio sink and report the segment's server-side playback position."""

    def __init__(
        self,
        rate: int,
        send: Callable[[bytes], Awaitable[bool]],
        on_failure: Callable[[], None],
        *,
        paced: bool = True,
    ):
        """Bind a wire or WebRTC sink to the LiveKit audio output interface."""
        super().__init__(
            label="Live audio output", capabilities=io.AudioOutputCapabilities(pause=True), sample_rate=rate
        )
        self.rate, self.send, self.on_failure = rate, send, on_failure
        self._paced = paced
        self._pending = bytearray()
        self._duration = 0.0
        self._due = 0.0
        self._active = False
        self._generation = 0
        self._finish_task: asyncio.Task | None = None
        self._playing = asyncio.Event()
        self._playing.set()

    @property
    def active(self) -> bool:
        """Whether a spoken segment is sending or draining."""
        return self._active

    def pause(self) -> None:
        """Keep captured audio until LiveKit resolves a possible interruption."""
        self._playing.clear()

    def resume(self) -> None:
        """Resume playback of audio after a false interruption."""
        self._playing.set()

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        """Send the synthesized audio in small packets so an interruption can cut it promptly."""
        await super().capture_frame(frame)
        self._active = True
        generation = self._generation
        packet_bytes = self.rate * FRAME_MS // 1000 * PCM_BYTES
        self._pending.extend(bytes(frame.data))
        while len(self._pending) >= packet_bytes:
            packet = bytes(self._pending[:packet_bytes])
            del self._pending[:packet_bytes]
            if not await self._write(packet, generation):
                return

    async def _write(self, packet: bytes, generation: int) -> bool:
        await self._playing.wait()
        if self._paced and (delay := self._due - time.monotonic()) > 0:
            await asyncio.sleep(delay)
            await self._playing.wait()
        if generation != self._generation:
            return False
        try:
            sent = await self.send(packet)
        except (ConnectionError, OSError):
            sent = False
        if generation != self._generation:
            return False
        if not sent:
            self.clear_buffer()
            self.on_failure()
            return False
        if not self._duration:
            self.on_playback_started(created_at=time.time())
        duration = len(packet) / (self.rate * PCM_BYTES)
        self._duration += duration
        self._due = time.monotonic() + duration
        return True

    def flush(self) -> None:
        """Finish once the last submitted audio packet can have played."""
        super().flush()
        if self._active and self._finish_task is None:
            self._finish_task = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        if self._pending:
            tail = bytes(self._pending)
            self._pending.clear()
            if not await self._write(tail, self._generation):
                return
        await asyncio.sleep(max(0.0, self._due - time.monotonic()))
        self._finish_task = None
        self._finish(interrupted=False)

    def clear_buffer(self) -> None:
        """Stop the segment and settle only the audio already sent and paced."""
        super().flush()
        self._generation += 1
        self._pending.clear()
        self._playing.set()
        if self._finish_task is not None:
            if self._finish_task is not asyncio.current_task():
                self._finish_task.cancel()
            self._finish_task = None
        self._finish(interrupted=True)

    def _finish(self, *, interrupted: bool) -> None:
        if not self._active:
            return
        remaining = max(0.0, self._due - time.monotonic())
        position = max(0.0, self._duration - remaining) if interrupted else self._duration
        self._active = False
        self._duration = self._due = 0.0
        self.on_playback_finished(playback_position=position, interrupted=interrupted)
