# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep segmented NVIDIA Transcribe responses within their Realtime input generation."""

import asyncio

from pipecat.frames.frames import Frame, TranscriptionFrame, VADUserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection

from nemotron_voice_agent.pipecat.shared.nvidia_transcribe_stt import NvidiaTranscribeSTTService

from .input import ASR_SEGMENT_END, RealtimeInputClearFrame, RealtimeInputGeneration, input_clock, stale_input


class RealtimeNvidiaTranscribeSTTService(NvidiaTranscribeSTTService):
    """Own the pending audio segments and transcripts for a Realtime input stream."""

    def __init__(self, **kwargs) -> None:
        """Track the input generation and speech boundary of each transcript."""
        super().__init__(**kwargs)
        self._realtime_input: RealtimeInputGeneration | None = None
        self._segment_generation = 0
        self._segment_ends: dict[int, int] = {}

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Clear pending PCM and abort the previous segmented ASR request on Realtime clear."""
        if stale_input(frame):
            return
        if self._realtime_input is None:
            self._realtime_input = input_clock(frame)
        if isinstance(frame, RealtimeInputClearFrame):
            self._speech_buffer.stop()
            self._segment_ends.clear()
            if self._segment_task is not None:
                await self._cancel_segment_task()
                self._segment_queue = asyncio.Queue()
                self._segment_task = self.create_task(self._segment_task_handler())
            self._segment_generation = frame.input_generation.current
        elif self._realtime_input is not None and isinstance(frame, VADUserStoppedSpeakingFrame):
            end_id = frame.broadcast_sibling_id if direction == FrameDirection.UPSTREAM else frame.id
            if end_id is not None:
                self._segment_ends[self._segment_count] = end_id
                if len(self._segment_ends) > 64:
                    self._segment_ends.pop(next(iter(self._segment_ends)))
        await super().process_frame(frame, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        """Suppress a delayed response from the dequeued segment after its input is cleared."""
        if self._realtime_input is not None and isinstance(frame, TranscriptionFrame):
            if self._segment_generation != self._realtime_input.current:
                return
            self._realtime_input.stamp(frame, self._segment_generation)
            if (end_id := self._segment_ends.pop(self._transcribing_segment, None)) is not None:
                frame.metadata[ASR_SEGMENT_END] = end_id
        await super().push_frame(frame, direction)
