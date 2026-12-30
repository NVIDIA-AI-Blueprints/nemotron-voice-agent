# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expose the native Silero media clock to the Realtime WebSocket adapter."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache
from typing import cast

from livekit import rtc
from livekit.agents import vad
from livekit.plugins import silero


class RealtimeVAD(silero.VAD):
    """Track stream offsets alongside the native LiveKit speech events."""

    boundary: tuple[vad.VADEventType, int] | None = None
    _observed_stream: _ObservedStream | None = None

    @classmethod
    def connection_factory(cls) -> Callable[[], RealtimeVAD]:
        """Reuse the ONNX session and give each connection its own VAD and events."""
        load_model = cache(cls.load)

        def create() -> RealtimeVAD:
            model = cast(RealtimeVAD, load_model())
            return cls(session=model._onnx_session, opts=replace(model._opts))

        return create

    def stream(self) -> vad.VADStream:
        """Observe this connection's Silero events while LiveKit consumes them."""
        self.boundary = None
        self._observed_stream = _ObservedStream(super().stream(), self)
        return cast(vad.VADStream, self._observed_stream)

    async def clear_audio(self) -> None:
        """Rotate Silero's detector state while keeping LiveKit's iterator active."""
        if self._observed_stream is not None:
            await self._observed_stream.replace(super().stream())


class _ObservedStream:
    """Forward the native VAD stream interface with media-clock observations."""

    def __init__(self, stream: vad.VADStream, detector: RealtimeVAD) -> None:
        self._stream = stream
        self._detector = detector
        self._elapsed = 0.0
        self._received = 0.0
        self._stream_start = 0.0
        self._last_timestamp = 0.0
        self._closed = False

    def push_frame(self, frame: rtc.AudioFrame) -> None:
        self._stream.push_frame(frame)
        self._received += frame.duration

    def flush(self) -> None:
        self._stream.flush()

    def end_input(self) -> None:
        self._stream.end_input()

    async def aclose(self) -> None:
        self._closed = True
        await self._stream.aclose()

    async def replace(self, stream: vad.VADStream) -> None:
        """Discard old detector events and start inference at the cumulative input offset."""
        if self._closed:
            await stream.aclose()
            return
        previous, self._stream = self._stream, stream
        self._elapsed = max(self._elapsed, self._received)
        self._stream_start = self._elapsed
        self._last_timestamp = 0.0
        self._detector.boundary = None
        await previous.aclose()

    def __aiter__(self) -> _ObservedStream:
        return self

    async def __anext__(self) -> vad.VADEvent:
        while True:
            stream = self._stream
            try:
                event = await anext(stream)
            except StopAsyncIteration:
                if stream is self._stream:
                    raise
                continue
            if stream is self._stream:
                break
        self._detector.boundary = None
        if event.type == vad.VADEventType.INFERENCE_DONE:
            previous = self._last_timestamp if event.timestamp > self._last_timestamp else 0.0
            self._elapsed += event.timestamp - previous
            self._last_timestamp = event.timestamp
        elif event.type == vad.VADEventType.START_OF_SPEECH:
            padded_start = self._elapsed - sum(frame.duration for frame in event.frames)
            self._detector.boundary = (event.type, round(max(self._stream_start, padded_start) * 1000))
        elif event.type == vad.VADEventType.END_OF_SPEECH:
            self._detector.boundary = (event.type, round(self._elapsed * 1000))
        return event
