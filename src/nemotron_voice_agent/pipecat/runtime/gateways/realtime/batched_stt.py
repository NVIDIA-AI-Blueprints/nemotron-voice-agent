# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Combine streaming ASR batching with Realtime input resets."""

from nemotron_voice_agent.pipecat.runtime.gateways.realtime.stt import ResettableNvidiaSTTService
from nemotron_voice_agent.pipecat.shared.batched_stt import BatchedNvidiaSTTService


class RealtimeBatchedNvidiaSTTService(BatchedNvidiaSTTService, ResettableNvidiaSTTService):
    """Batch Realtime ASR input and discard partial batches on clear."""

    async def _clear_realtime_audio(self, generation: int) -> None:
        self._pending_pcm.clear()
        await super()._clear_realtime_audio(generation)
