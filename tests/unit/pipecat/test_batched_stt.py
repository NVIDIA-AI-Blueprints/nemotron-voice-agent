# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103

"""ASR input batching."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from pipecat.services.nvidia.stt import NvidiaSTTService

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


if __name__ == "__main__":
    unittest.main()
