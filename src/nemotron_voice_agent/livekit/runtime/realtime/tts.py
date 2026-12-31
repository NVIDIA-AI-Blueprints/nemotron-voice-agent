# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bound the native NVIDIA synthesis calls owned by a Realtime speech stream."""

import asyncio
import time
from dataclasses import dataclass
from threading import Lock

import grpc
from livekit.agents import APIConnectOptions, APITimeoutError
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS
from livekit.plugins.nvidia.tts import SynthesizeStream, TTSOptions

from nemotron_voice_agent.core.realtime.response_outcome import has_speakable_text
from nemotron_voice_agent.livekit.shared.services import SwitchableTTS


class _SynthesisDeadline:
    """Coordinate RPC ownership between the SDK worker thread and its event loop."""

    def __init__(self, timeout: float) -> None:
        self._loop = asyncio.get_running_loop()
        self._timeout = timeout
        self._lock = Lock()
        self._call: grpc.Call | None = None
        self._last_audio = 0.0
        self._attempt = 0
        self.closed = False
        self.expired = False

    def begin(self, call: grpc.Call) -> bool:
        with self._lock:
            if self.closed:
                call.cancel()
                return False
            self._call = call
            self._attempt += 1
            attempt = self._attempt
            self._last_audio = time.monotonic()
            self.expired = False
        self._loop.call_soon_threadsafe(self._check, attempt)
        return True

    def audio_received(self) -> None:
        with self._lock:
            self._last_audio = time.monotonic()

    def finish(self) -> None:
        with self._lock:
            self._call = None

    def close(self) -> None:
        with self._lock:
            self.closed = True
            call = self._call
        if call is not None:
            call.cancel()

    def _check(self, attempt: int) -> None:
        with self._lock:
            call = self._call
            if self.closed or call is None or self._attempt != attempt:
                return
            remaining = self._timeout - (time.monotonic() - self._last_audio)
            if remaining <= 0:
                self.expired = True
        if remaining <= 0:
            call.cancel()
        else:
            self._loop.call_later(remaining, self._check, attempt)


@dataclass
class _SynthesisOptions(TTSOptions):
    deadline: _SynthesisDeadline


class _RealtimeSynthesizeStream(SynthesizeStream):
    def __init__(self, *, tts: SwitchableTTS, conn_options: APIConnectOptions, opts: _SynthesisOptions):
        super().__init__(tts=tts, conn_options=conn_options, opts=opts)
        self._deadline = opts.deadline

    async def aclose(self) -> None:
        """Retire this stream's RPCs before releasing its native playout tasks."""
        self._deadline.close()
        await super().aclose()


class RealtimeNvidiaTTS(SwitchableTTS):
    """Keep native streaming and release stalled or interrupted synthesis RPCs."""

    def stream(self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> SynthesizeStream:
        """Open a native stream with a separate audio deadline for this reply."""
        opts = _SynthesisOptions(**vars(self._opts), deadline=_SynthesisDeadline(conn_options.timeout))
        return _RealtimeSynthesizeStream(tts=self, conn_options=conn_options, opts=opts)

    def _synthesize(self, text: str, opts: TTSOptions):
        if not has_speakable_text(text):
            return
        if not isinstance(opts, _SynthesisOptions):
            yield from super()._synthesize(text, opts)
            return
        deadline = opts.deadline
        if deadline.closed:
            return
        call = super()._synthesize(text, opts)
        if not deadline.begin(call):
            return
        try:
            for response in call:
                if response.audio:
                    deadline.audio_received()
                yield response
        except grpc.RpcError:
            if deadline.expired:
                raise APITimeoutError("No audio received from NVIDIA Speech", retryable=False) from None
            if not deadline.closed:
                raise
        finally:
            deadline.finish()
