"""NVIDIA streaming ASR service that sends larger audio messages.

The transport delivers 32 ms input frames. Forwarding each one as its own gRPC message costs
per-message CPU in Pipecat and in the gRPC client, which adds up with hundreds of sessions on a
worker. ``BatchedNvidiaSTTService`` joins frames into ``batch_ms`` messages before they reach the ASR
stream. Only the ASR input is batched. The audio frames that continue downstream, such as the
ones the voice activity detector reads, keep their original size and timing.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator

from pipecat.frames.frames import Frame
from pipecat.services.nvidia.stt import NvidiaSTTService

_BYTES_PER_SAMPLE = 2


class BatchedNvidiaSTTService(NvidiaSTTService):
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
