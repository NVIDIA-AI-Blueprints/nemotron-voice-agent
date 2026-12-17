# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA streaming ASR that keeps its blocking gRPC readers off the default executor.

``NvidiaSTTService`` reads each session's gRPC response stream on a thread from
``asyncio.to_thread``. That thread blocks for the whole session, and it comes from the
event loop's default executor, which is capped at 32 threads and is shared with every
other blocking call in the worker, including the service readiness probes run before a
WebSocket is accepted. Once a worker holds 32 sessions, a new session's readiness probe
waits for a free thread until its timeout expires, even though every model is healthy.

This module provides:

* ``IsolatedNvidiaSTTService``: reads the stream on a dedicated ``nva-asr-stream`` pool,
  so the default executor stays free for readiness probes and other short blocking work.
* ``AsrStreamSlots``: a per-worker-process count of sessions that may hold an ASR stream
  (``MAX_STREAMS_PER_WORKER``). The server reserves a slot before it accepts a
  WebSocket, so an overloaded worker answers HTTP 503 instead of accepting a session whose
  ASR reader can never start.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from loguru import logger
from pipecat.services.nvidia.stt import NvidiaSTTService

# Most concurrent ASR streams one worker process admits. It is also the size of the reader pool.
MAX_STREAMS_PER_WORKER = 64

# A reconnect starts the replacement reader before the cancelled one has unwound, so the
# pool is slightly larger than the admission cap.
_RECONNECT_HEADROOM = 8


class AsrStreamSlots:
    """Count sessions that hold an ASR stream in this process.

    The count is touched only from the event loop, so it needs no lock.
    """

    def __init__(self, capacity: int) -> None:
        """Create the counter.

        Args:
            capacity: Most sessions that may hold a slot at once.
        """
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self.active = 0

    def try_acquire(self) -> bool:
        """Reserve a slot, returning ``False`` when the worker is at capacity."""
        if self.active >= self.capacity:
            return False
        self.active += 1
        return True

    def release(self) -> None:
        """Return a slot reserved by ``try_acquire``."""
        if self.active > 0:
            self.active -= 1


_slots: AsrStreamSlots | None = None


def get_asr_stream_slots() -> AsrStreamSlots:
    """Return this process's slot counter, creating it on first use."""
    global _slots
    if _slots is None:
        _slots = AsrStreamSlots(MAX_STREAMS_PER_WORKER)
    return _slots


_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


def _asr_stream_executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=MAX_STREAMS_PER_WORKER + _RECONNECT_HEADROOM,
                thread_name_prefix="nva-asr-stream",
            )
        return _executor


class IsolatedNvidiaSTTService(NvidiaSTTService):
    """``NvidiaSTTService`` that reads its gRPC response stream on a dedicated thread pool."""

    async def _thread_task_handler(self) -> None:
        iterator = self._audio_iterator
        if iterator is None:
            return
        config = self._config
        await self.get_event_loop().run_in_executor(_asr_stream_executor(), self._response_handler, iterator, config)


async def reject_at_capacity(websocket, slots: AsrStreamSlots) -> None:
    """Refuse a WebSocket before accepting it because this worker has no free ASR stream slot.

    Sends HTTP 503 when the server supports WebSocket denial responses. Otherwise ASGI would turn a close before
    accept into HTTP 403, which clients do not read as overload, so the socket is accepted and closed with 1013
    (try again later) without starting a pipeline.
    """
    from starlette.responses import JSONResponse

    logger.warning(f"Rejecting WebSocket: worker ASR stream capacity reached ({slots.active}/{slots.capacity})")
    message = "Voice Agent worker ASR stream capacity reached"
    if "websocket.http.response" in websocket.scope.get("extensions", {}):
        await websocket.send_denial_response(JSONResponse({"info": message}, status_code=503))
    else:
        await websocket.accept()
        await websocket.close(code=1013, reason=message)
