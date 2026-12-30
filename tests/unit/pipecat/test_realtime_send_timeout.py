# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

"""A Realtime client that stops reading must not hold a reply open."""

from __future__ import annotations

import asyncio
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from pipecat.frames.frames import TTSStoppedFrame
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_output import BaseOutputTransport

from nemotron_voice_agent.pipecat.runtime.gateways.realtime import transport as transport_module
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transport import (
    create_realtime_transport,
    realtime_lifecycle_observer,
)

_SEND_LIMIT_SECS = 0.05


class _FakeSocket:
    """WebSocket double whose send can be made to wait for ever, like a peer that stopped reading."""

    def __init__(self, *, stalled: bool = False, stalled_close: bool = False) -> None:
        self.stalled = stalled
        self.stalled_close = stalled_close
        self.sent: list[str] = []
        self.send_attempts = 0
        self.close_calls: list[dict[str, Any]] = []
        self.headers: dict[str, str] = {}

    async def send_text(self, data: str) -> None:
        self.send_attempts += 1
        if self.stalled:
            await asyncio.Event().wait()
        self.sent.append(data)

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self.close_calls.append({"code": code, "reason": reason})
        if self.stalled_close:
            await asyncio.Event().wait()


def _build(socket: _FakeSocket):
    transport = create_realtime_transport(
        socket,  # type: ignore[arg-type]
        session_view={
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": 24000}},
                "output": {"format": {"type": "audio/pcm", "rate": 24000}},
            }
        },
    )
    transport._params.audio_out_write_timeout_secs = _SEND_LIMIT_SECS
    return transport, transport._realtime_serializer


class RealtimeSendTimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_healthy_client_is_unaffected(self) -> None:
        socket = _FakeSocket()
        _transport, ser = _build(socket)
        await ser.emit({"type": "response.output_audio.delta", "delta": "AAAA"})
        self.assertEqual(len(socket.sent), 1)
        self.assertEqual(socket.close_calls, [])

    async def test_stalled_send_gives_up_and_closes_the_connection(self) -> None:
        socket = _FakeSocket(stalled=True)
        _transport, ser = _build(socket)
        await asyncio.wait_for(ser.emit({"type": "response.output_audio.delta", "delta": "AAAA"}), timeout=2)
        self.assertEqual(len(socket.close_calls), 1)
        self.assertEqual(socket.close_calls[0]["code"], 1011)

    async def test_later_sends_are_skipped_after_a_stall(self) -> None:
        socket = _FakeSocket(stalled=True)
        _transport, ser = _build(socket)
        await asyncio.wait_for(ser.emit({"type": "response.output_audio.delta", "delta": "AAAA"}), timeout=2)
        await asyncio.wait_for(ser.emit({"type": "response.done"}), timeout=2)
        self.assertEqual(socket.send_attempts, 1)
        self.assertEqual(len(socket.close_calls), 1)

    async def test_sends_queued_behind_a_stalled_send_do_not_wait_again(self) -> None:
        socket = _FakeSocket(stalled=True)
        _transport, ser = _build(socket)
        events = [{"type": "response.output_audio.delta", "delta": "AAAA"} for _ in range(5)]
        started = asyncio.get_running_loop().time()
        await asyncio.wait_for(asyncio.gather(*(ser.emit(e) for e in events)), timeout=2)
        elapsed = asyncio.get_running_loop().time() - started
        self.assertEqual(socket.send_attempts, 1)
        self.assertLess(elapsed, _SEND_LIMIT_SECS * 3)

    async def test_a_close_that_never_finishes_is_bounded(self) -> None:
        socket = _FakeSocket(stalled=True, stalled_close=True)
        _transport, ser = _build(socket)
        with patch.object(transport_module, "_CLOSE_TIMEOUT_SECS", 0.05):
            await asyncio.wait_for(ser.emit({"type": "response.done"}), timeout=2)
        self.assertEqual(len(socket.close_calls), 1)

    async def test_end_of_reply_finishes_when_the_client_stopped_reading(self) -> None:
        socket = _FakeSocket(stalled=True)
        transport, ser = _build(socket)
        ser.conversation.begin_response()
        observer = realtime_lifecycle_observer(transport)
        await asyncio.wait_for(
            observer.on_push_frame(
                FramePushed(
                    source=MagicMock(spec=BaseOutputTransport),
                    destination=MagicMock(),
                    frame=TTSStoppedFrame(),
                    direction=FrameDirection.DOWNSTREAM,
                    timestamp=0,
                )
            ),
            timeout=2,
        )
        self.assertEqual(len(socket.close_calls), 1)
        self.assertEqual(socket.send_attempts, 1)


if __name__ == "__main__":
    unittest.main()
