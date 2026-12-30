# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103

"""ASR input batching."""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from pipecat.frames.frames import InputAudioRawFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.stt import AudioChunkIterator, NvidiaSTTService

from nemotron_voice_agent.pipecat.runtime.gateways.realtime.batched_stt import RealtimeBatchedNvidiaSTTService
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import (
    RealtimeInputClearFrame,
    RealtimeInputGeneration,
    stale_input,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.stt import _riva_response_iterator
from nemotron_voice_agent.pipecat.shared.batched_stt import BatchedNvidiaSTTService

SAMPLE_RATE = 16000
FRAME = bytes(SAMPLE_RATE * 2 * 32 // 1000)


def _service() -> BatchedNvidiaSTTService:
    service = object.__new__(BatchedNvidiaSTTService)
    service._pending_pcm = bytearray()
    service._batch_ms = 160
    service._init_sample_rate = SAMPLE_RATE
    service._sample_rate = SAMPLE_RATE
    return service


class BatchedSttTests(unittest.IsolatedAsyncioTestCase):
    async def feed(self, service: BatchedNvidiaSTTService, frames: list[bytes]) -> list[bytes]:
        sent: list[bytes] = []

        async def forward(_self, audio: bytes):
            sent.append(audio)
            yield None

        with patch.object(NvidiaSTTService, "run_stt", forward):
            for frame in frames:
                async for _ in service.run_stt(frame):
                    pass
        return sent

    async def test_batch_length_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            BatchedNvidiaSTTService(batch_ms=0)

    async def test_five_32_ms_frames_become_one_160_ms_message(self) -> None:
        sent = await self.feed(_service(), [FRAME] * 5)

        self.assertEqual([len(audio) for audio in sent], [SAMPLE_RATE * 2 * 160 // 1000])

    async def test_nothing_is_sent_before_a_full_batch(self) -> None:
        sent = await self.feed(_service(), [FRAME] * 4)

        self.assertEqual(sent, [])

    async def test_audio_is_not_lost_or_reordered(self) -> None:
        frames = [bytes([n]) * len(FRAME) for n in range(10)]

        sent = await self.feed(_service(), frames)

        self.assertEqual(b"".join(sent), b"".join(frames))

    async def test_realtime_clear_rotates_stream_and_invalidates_a_late_riva_response(self) -> None:
        service = RealtimeBatchedNvidiaSTTService(api_key="stub", batch_ms=160)
        loop = asyncio.get_running_loop()
        old_stream = AudioChunkIterator(loop)
        service._audio_iterator = old_stream
        service._stream_has_user_audio = True
        service._pending_pcm.extend(b"uncleared")
        clock = RealtimeInputGeneration()
        old_frame = clock.stamp(InputAudioRawFrame(audio=FRAME, sample_rate=SAMPLE_RATE, num_channels=1))
        clock.current += 1
        sent = AsyncMock()

        def close_unstarted(coroutine):
            coroutine.close()

        with (
            patch.object(NvidiaSTTService, "process_frame", new_callable=AsyncMock) as native_process,
            patch.object(NvidiaSTTService, "push_frame", sent),
            patch.object(service, "get_event_loop", return_value=loop),
            patch.object(service, "_create_keepalive_task"),
            patch.object(service, "create_task", side_effect=close_unstarted),
        ):
            await service.process_frame(old_frame, FrameDirection.DOWNSTREAM)
            native_process.assert_not_awaited()
            clear = clock.stamp(RealtimeInputClearFrame(clock))
            await service.process_frame(clear, FrameDirection.DOWNSTREAM)
            native_process.assert_awaited_once_with(clear, FrameDirection.DOWNSTREAM)
            self.assertTrue(old_stream.closed)
            self.assertIsNot(service._audio_iterator, old_stream)
            self.assertEqual(service._pending_pcm, b"")

            late = _riva_response_iterator.set(old_stream)
            try:
                await service.push_frame(TranscriptionFrame(text="old", user_id="", timestamp=""))
                sent.assert_not_awaited()
            finally:
                _riva_response_iterator.reset(late)

            current = _riva_response_iterator.set(service._audio_iterator)
            try:
                transcript = TranscriptionFrame(text="fresh", user_id="", timestamp="")
                await service.push_frame(transcript)
                sent.assert_awaited_once_with(transcript, FrameDirection.DOWNSTREAM)
                clock.current += 1
                self.assertTrue(stale_input(transcript))
            finally:
                _riva_response_iterator.reset(current)


if __name__ == "__main__":
    unittest.main()
