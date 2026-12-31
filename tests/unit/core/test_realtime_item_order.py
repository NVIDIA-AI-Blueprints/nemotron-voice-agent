# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise predecessor IDs at the ordered Realtime socket writer."""

import asyncio
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from nemotron_voice_agent.core.realtime.events import (
    SERVER_AUDIO_CLEARED,
    SERVER_AUDIO_COMMITTED,
    SERVER_ITEM_ADDED,
    SERVER_ITEM_CREATED,
    SERVER_ITEM_DONE,
    SERVER_OUTPUT_ITEM_ADDED,
    server_event,
)
from nemotron_voice_agent.core.realtime.gateway import _Session


def _item(item_id: str, *, status: str = "completed", kind: str = "message") -> dict:
    return {"id": item_id, "type": kind, "status": status}


class RealtimeItemOrderTests(IsolatedAsyncioTestCase):
    """Serialize public item order independently of event producers."""

    async def test_audio_commit_and_delayed_completion_retain_original_predecessors(self) -> None:
        """Cover both dialects when unrelated items interleave with an audio commitment."""
        for beta in (False, True):
            with self.subTest(beta=beta):
                socket = AsyncMock()
                session = _Session(socket, AsyncMock, beta=beta, tool_timeout_secs=5)
                call = _item("call", status="in_progress", kind="function_call")
                await session.emit(server_event(SERVER_ITEM_CREATED, item=_item("user")))
                await session.emit(server_event(SERVER_ITEM_CREATED, item=call))
                response_event = server_event(SERVER_OUTPUT_ITEM_ADDED, item=call)
                await session.emit(response_event)
                await session.emit(server_event(SERVER_AUDIO_COMMITTED, item_id="audio"))
                await session.emit(server_event(SERVER_AUDIO_CLEARED))
                await session.emit(server_event(SERVER_ITEM_CREATED, item=_item("result", kind="function_call_output")))
                await session.emit(server_event(SERVER_ITEM_CREATED, item=_item("audio")))
                await session.emit(server_event(SERVER_ITEM_DONE, item={**call, "status": "completed"}))
                await session.emit(server_event(SERVER_ITEM_CREATED, item=_item("assistant")))

                item_events = []
                for call_args in socket.send_text.await_args_list:
                    packet = json.loads(call_args.args[0])
                    if packet["type"] in (SERVER_OUTPUT_ITEM_ADDED, SERVER_AUDIO_CLEARED):
                        self.assertNotIn("previous_item_id", packet)
                    else:
                        item_id = (
                            packet["item_id"] if packet["type"] == SERVER_AUDIO_COMMITTED else packet["item"]["id"]
                        )
                        item_events.append((packet["type"], item_id, packet["previous_item_id"]))

                if beta:
                    expected = [
                        (SERVER_ITEM_CREATED, "user", None),
                        (SERVER_ITEM_CREATED, "call", "user"),
                        (SERVER_AUDIO_COMMITTED, "audio", "call"),
                        (SERVER_ITEM_CREATED, "result", "audio"),
                        (SERVER_ITEM_CREATED, "audio", "call"),
                        (SERVER_ITEM_CREATED, "assistant", "result"),
                    ]
                else:
                    expected = [
                        (SERVER_ITEM_ADDED, "user", None),
                        (SERVER_ITEM_DONE, "user", None),
                        (SERVER_ITEM_ADDED, "call", "user"),
                        (SERVER_AUDIO_COMMITTED, "audio", "call"),
                        (SERVER_ITEM_ADDED, "result", "audio"),
                        (SERVER_ITEM_DONE, "result", "audio"),
                        (SERVER_ITEM_ADDED, "audio", "call"),
                        (SERVER_ITEM_DONE, "audio", "call"),
                        (SERVER_ITEM_DONE, "call", "user"),
                        (SERVER_ITEM_ADDED, "assistant", "result"),
                        (SERVER_ITEM_DONE, "assistant", "result"),
                    ]
                self.assertEqual(item_events, expected)
                self.assertEqual(session._item_order._pending, {})

    async def test_interleaving_does_not_advance_past_a_cancelled_write(self) -> None:
        """Keep a delivered GA add even if its paired done is cancelled."""
        for cancelled_kind in (SERVER_ITEM_ADDED, SERVER_ITEM_DONE):
            with self.subTest(cancelled_kind=cancelled_kind):
                await self._check_interleaved_cancel(cancelled_kind)

    async def _check_interleaved_cancel(self, cancelled_kind: str) -> None:
        blocked = asyncio.Event()
        next_send_started = asyncio.Event()
        packets = []

        async def send(payload: str) -> None:
            packet = json.loads(payload)
            if packet["item"]["id"] == "first" and packet["type"] == cancelled_kind:
                blocked.set()
                await asyncio.Future()
            packets.append(packet)

        socket = AsyncMock()
        socket.send_text.side_effect = send
        session = _Session(socket, AsyncMock, beta=False, tool_timeout_secs=5)

        async def send_next() -> None:
            next_send_started.set()
            await session.emit(server_event(SERVER_ITEM_CREATED, item=_item("next")))

        first = asyncio.create_task(session.emit(server_event(SERVER_ITEM_CREATED, item=_item("first"))))
        await asyncio.wait_for(blocked.wait(), 1)
        next_item = asyncio.create_task(send_next())
        await asyncio.wait_for(next_send_started.wait(), 1)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        await asyncio.wait_for(next_item, 1)
        preceding = None if cancelled_kind == SERVER_ITEM_ADDED else "first"
        self.assertEqual([packet["previous_item_id"] for packet in packets[-2:]], [preceding, preceding])
        if preceding is not None:
            socket.send_text.side_effect = lambda payload: packets.append(json.loads(payload))
            await session.emit(server_event(SERVER_ITEM_DONE, item=_item("first")))
            self.assertIsNone(packets[-1]["previous_item_id"])
        self.assertEqual(session._item_order._pending, {})
