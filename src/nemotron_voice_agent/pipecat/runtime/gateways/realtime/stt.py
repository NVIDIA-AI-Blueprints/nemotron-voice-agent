# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reset the Riva ASR stream at a Pipecat Realtime input boundary."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextvars import ContextVar

from pipecat.frames.frames import Frame, InterimTranscriptionFrame, TranscriptionFinalizedFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.stt import AudioChunkIterator, NvidiaSTTService

from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import (
    RealtimeInputClearFrame,
    RealtimeInputGeneration,
    input_clock,
    stale_input,
)

_riva_response_iterator: ContextVar[AudioChunkIterator | None] = ContextVar("riva_response_iterator", default=None)


class ResettableNvidiaSTTService(NvidiaSTTService):
    """Own the native ASR stream across Realtime input clears."""

    def __init__(self, **kwargs) -> None:
        """Keep track of which Realtime input has reached the native stream."""
        super().__init__(**kwargs)
        self._realtime_input: RealtimeInputGeneration | None = None
        self._stream_generation = 0
        self._stream_has_user_audio = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Discard queued audio from a previous stream and rotate on Realtime clear."""
        if stale_input(frame):
            return
        if self._realtime_input is None:
            self._realtime_input = input_clock(frame)
        if isinstance(frame, RealtimeInputClearFrame):
            await self._clear_realtime_audio(frame.input_generation.current)
        await super().process_frame(frame, direction)

    async def _clear_realtime_audio(self, generation: int) -> None:
        self._reconnect_audio_buffer.clear()
        self._can_reconnect = True
        self._need_reconnect = False
        await self._reset_stt_ttfb_state()
        if self._audio_iterator is None or not self._stream_has_user_audio:
            self._stream_generation = generation
            return
        await self._stop_tasks()
        self._stream_generation = generation
        self._stream_has_user_audio = False
        self._audio_iterator = AudioChunkIterator(self.get_event_loop())
        self._create_keepalive_task()
        self._thread_task = self.create_task(self._thread_task_handler())

    def _response_handler(self, iterator: AudioChunkIterator, config) -> None:
        token = _riva_response_iterator.set(iterator)
        try:
            super()._response_handler(iterator, config)
        finally:
            _riva_response_iterator.reset(token)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        """Link native recognition to the stream that produced it across the worker thread."""
        iterator = _riva_response_iterator.get()
        if self._realtime_input is not None and iterator is not None:
            if iterator is not self._audio_iterator or self._stream_generation != self._realtime_input.current:
                return
            if isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame, TranscriptionFinalizedFrame)):
                self._realtime_input.stamp(frame, self._stream_generation)
        await super().push_frame(frame, direction)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Track input submitted to the current stream."""
        if self._realtime_input is not None:
            self._stream_has_user_audio = True
        async for frame in super().run_stt(audio):
            yield frame
