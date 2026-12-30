"""NVIDIA streaming ASR service that sends larger audio messages.

The transport delivers 32 ms input frames. Forwarding each one as its own gRPC message costs
per-message CPU in Pipecat and in the gRPC client, which adds up with hundreds of sessions on a
worker. ``BatchedNvidiaSTTService`` joins frames into ``batch_ms`` messages before they reach the ASR
stream. Only the ASR input is batched. The audio frames that continue downstream, such as the
ones the voice activity detector reads, keep their original size and timing.
"""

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

_BYTES_PER_SAMPLE = 2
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


class BatchedNvidiaSTTService(ResettableNvidiaSTTService):
    """Drop-in replacement for ``NvidiaSTTService`` that forwards audio in ``batch_ms`` messages.

    A partial batch waits for the next input frame, so it never delays speech by more than ``batch_ms``.
    """

    def __init__(self, *, batch_ms: int, **kwargs) -> None:
        """Create the service.

        Args:
            batch_ms: Length of each audio message sent to ASR, in milliseconds.
            **kwargs: Passed to ``NvidiaSTTService``.
        """
        if batch_ms < 1:
            raise ValueError("batch_ms must be at least 1")
        super().__init__(**kwargs)
        self._batch_ms = batch_ms
        self._pending_pcm = bytearray()

    async def _clear_realtime_audio(self, generation: int) -> None:
        self._pending_pcm.clear()
        await super()._clear_realtime_audio(generation)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Buffer ``audio`` and forward it once a full batch has accumulated."""
        self._pending_pcm.extend(audio)
        batch_bytes = self.sample_rate * _BYTES_PER_SAMPLE * self._batch_ms // 1000
        while len(self._pending_pcm) >= batch_bytes:
            batch = bytes(self._pending_pcm[:batch_bytes])
            del self._pending_pcm[:batch_bytes]
            async for frame in super().run_stt(batch):
                yield frame
        yield None
