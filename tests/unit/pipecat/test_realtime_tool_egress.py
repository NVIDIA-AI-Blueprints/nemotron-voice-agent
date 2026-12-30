# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise cancellation across the Pipecat Realtime SDK tool publication lifecycle."""

import asyncio
import base64
import json
from contextlib import nullcontext
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from fastapi import WebSocket
from pipecat.frames.frames import LLMTextFrame, TTSAudioRawFrame, TTSStartedFrame
from pipecat.processors.frame_processor import FrameDirection
from websockets.exceptions import ConnectionClosedError

from nemotron_voice_agent.core.realtime import lifecycle
from nemotron_voice_agent.pipecat.examples.generic import pipeline
from nemotron_voice_agent.pipecat.runtime.gateways.realtime import transport
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.serializer import RealtimeFrameSerializer
from tests.unit.pipecat import test_realtime_generic_e2e as fixture
from tests.unit.realtime_sdk import TOOL, TOOL_ARGUMENTS, TOOL_NAME, receive_until

_RETIRED_CALL = "call-retired"
_RECOVERY_CALL = "call-recovery"
_PLAYED_PREFIX = "First, I can look up the order."
_RECOVERY_REPLY = "The replacement order lookup said it shipped."
_ITEM_ADDED = "conversation.item.added"
_ITEM_DONE = "conversation.item.done"
_OUTPUT_ADDED = "response.output_item.added"
_OUTPUT_DONE = "response.output_item.done"
_ARGUMENTS_DELTA = "response.function_call_arguments.delta"
_ARGUMENTS_DONE = "response.function_call_arguments.done"


class _EarlyTextToSpeech(fixture.FakeTextToSpeech):
    """Emit the first response's audio while the model is still deciding whether to call a tool."""

    async def process_frame(self, frame, direction):
        """Allow the playback cut to arrive before the later tool announcement."""
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, LLMTextFrame) and frame.text == _PLAYED_PREFIX:
            context_id = f"early-{frame.id}"
            await self.push_frame(TTSStartedFrame(context_id=context_id))
            await self.push_frame(
                TTSAudioRawFrame(audio=b"\x00\x08" * 2205, sample_rate=22050, num_channels=1, context_id=context_id)
            )
        await super().process_frame(frame, direction)


def _tool_event(event):
    return event.get("call_id", event.get("item", {}).get("call_id")) == _RETIRED_CALL


def _tool_round(call_id):
    packet = fixture.tool_chunk(0, TOOL_NAME, TOOL_ARGUMENTS)
    packet.choices[0].delta.tool_calls[0].id = call_id
    return (packet, fixture.chunk({}, "tool_calls"))


class RealtimeClientToolEgressTests(IsolatedAsyncioTestCase):
    """Settle the events that reached the client and keep the socket usable."""

    async def test_cancel_before_tool_write_does_not_publish_the_retired_item(self):
        """A tool that never entered the writer has no announcement or terminal entry."""
        await self._check_tool_cancellation(expected_events=())

    async def test_cancel_during_tool_write_finishes_only_announced_items(self):
        """Include delivered arguments and finish each item only if its matching announcement was sent."""
        cases = (
            (_ITEM_ADDED, (_ITEM_ADDED, _ITEM_DONE)),
            (_ARGUMENTS_DELTA, (_ITEM_ADDED, _OUTPUT_ADDED, _ARGUMENTS_DELTA, _OUTPUT_DONE, _ITEM_DONE)),
            (
                _ARGUMENTS_DONE,
                (_ITEM_ADDED, _OUTPUT_ADDED, _ARGUMENTS_DELTA, _ARGUMENTS_DONE, _OUTPUT_DONE, _ITEM_DONE),
            ),
            (_OUTPUT_DONE, (_ITEM_ADDED, _OUTPUT_ADDED, _ARGUMENTS_DELTA, _ARGUMENTS_DONE, _OUTPUT_DONE, _ITEM_DONE)),
        )
        for pause_at, expected_events in cases:
            with self.subTest(pause_at=pause_at):
                await self._check_tool_cancellation(expected_events=expected_events, pause_at=pause_at)

    async def test_cancel_closes_when_a_tool_write_cannot_settle(self):
        """Close promptly instead of guessing about a tool whose write is unresolved."""
        await self._check_tool_cancellation(expected_events=(_ITEM_ADDED,), pause_at=_ITEM_ADDED, write_timeout=True)

    async def test_active_audio_cut_does_not_publish_a_retired_tool(self):
        """Truncation preserves media terminal ordering while discarding an unpublished tool."""
        await self._check_tool_cancellation(expected_events=(), truncate=True)

    async def _check_tool_cancellation(self, *, expected_events, pause_at=None, truncate=False, write_timeout=False):
        publication_held = asyncio.Event()
        release_publication = asyncio.Event()
        cancellation_entered = asyncio.Event()
        allow_tool = asyncio.Event()
        written = []
        requests = []
        responses = iter(
            (
                _tool_round(_RETIRED_CALL),
                _tool_round(_RECOVERY_CALL),
                (fixture.chunk({"content": _RECOVERY_REPLY}, "stop"),),
            )
        )
        original_send = WebSocket.send_text
        original_emit = lifecycle.emit_with_aliases
        original_cancel = RealtimeFrameSerializer._cancel_active_response

        async def hold_publication():
            publication_held.set()
            await release_publication.wait()

        async def send(websocket, data):
            await original_send(websocket, data)
            packet = json.loads(data)
            written.append(packet)
            if packet["type"] == pause_at and _tool_event(packet) and not publication_held.is_set():
                await hold_publication()

        async def emit(writer, event):
            if pause_at is None and event["type"] == lifecycle.SERVER_ITEM_CREATED and _tool_event(event):
                await hold_publication()
            await original_emit(writer, event)

        async def cancel(serializer, response_id):
            cancellation_entered.set()
            return await original_cancel(serializer, response_id)

        async def complete(llm, context):
            params = await llm.get_llm_adapter().get_llm_invocation_params(
                context, system_instruction=llm._settings.system_instruction, convert_developer_to_user=False
            )
            requests.append(llm.build_chat_completion_params(params)["messages"])
            first = len(requests) == 1
            packets = next(responses)

            async def stream():
                if truncate and first:
                    yield fixture.chunk({"content": _PLAYED_PREFIX})
                    await allow_tool.wait()
                for packet in packets:
                    yield packet

            return stream()

        route = fixture.RealtimeClientToolsEndToEndTests()
        self.addCleanup(route.doCleanups)
        timeout = (
            patch.object(transport, "ANNOUNCEMENT_WRITE_TIMEOUT", 0.05, create=True) if write_timeout else nullcontext()
        )
        with (
            timeout,
            patch.object(WebSocket, "send_text", send),
            patch.object(lifecycle, "emit_with_aliases", emit),
            patch.object(RealtimeFrameSerializer, "_cancel_active_response", cancel),
            patch.object(fixture, "FakeTextToSpeech", _EarlyTextToSpeech if truncate else fixture.FakeTextToSpeech),
        ):
            async with route.connected_pipeline("generic-assistant", pipeline, complete) as connection:
                try:
                    await receive_until(connection, "session.created")
                    await connection.session.update(session={"type": "realtime", "tools": [TOOL]})
                    await receive_until(connection, "session.updated")
                    await connection.response.create()
                    response_id = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                    if truncate:
                        audio = (await receive_until(connection, "response.output_audio.delta"))[-1]
                        self.assertEqual(audio["response_id"], response_id)
                        self.assertGreaterEqual(len(base64.b64decode(audio["delta"])), 20 * 48)
                        allow_tool.set()
                    await asyncio.wait_for(publication_held.wait(), timeout=3)
                    if truncate:
                        await connection.conversation.item.truncate(
                            item_id=audio["item_id"], content_index=0, audio_end_ms=20
                        )
                    else:
                        await connection.response.cancel(response_id=response_id)
                    await asyncio.wait_for(cancellation_entered.wait(), timeout=3)
                    if write_timeout:
                        async with asyncio.timeout(2):
                            with self.assertRaises(ConnectionClosedError) as aborted:
                                await receive_until(connection, "response.done", raw=True)
                        self.assertEqual(aborted.exception.rcvd.code, 1011)
                        self.assertEqual(
                            tuple(packet["type"] for packet in written if _tool_event(packet)), expected_events
                        )
                        return
                    if pause_at is not None:
                        release_publication.set()
                    done = (await receive_until(connection, "response.done", raw=True))[-1]
                    terminal = done["response"]
                    self.assertEqual((terminal["id"], terminal["status"]), (response_id, "cancelled"))
                    if truncate:
                        cutoff = (await receive_until(connection, "conversation.item.truncated"))[-1]
                        self.assertEqual((cutoff["item_id"], cutoff["audio_end_ms"]), (audio["item_id"], 20))
                    release_publication.set()
                    await self._check_recovery(connection, response_id, requests)
                    tool_packets = [packet for packet in written if _tool_event(packet)]
                    self.assertEqual(tuple(packet["type"] for packet in tool_packets), expected_events)
                    self.assertTrue(all(written.index(packet) < written.index(done) for packet in tool_packets))
                    self._assert_tool_terminal(terminal, tool_packets, expected_events)
                finally:
                    allow_tool.set()
                    release_publication.set()

    async def _check_recovery(self, connection, retired_response_id, requests):
        await connection.conversation.item.create(
            item={"type": "function_call_output", "call_id": _RETIRED_CALL, "output": "Retired output"},
            event_id="retired-tool-result",
        )
        error = (await receive_until(connection, "error"))[-1]["error"]
        self.assertIn(error["code"], {"invalid_item", "client_tool_call_cancelled"})
        self.assertEqual((error["event_id"], error["param"]), ("retired-tool-result", "item.call_id"))
        await connection.response.create()
        recovered = (await receive_until(connection, "response.done"))[-1]["response"]
        self.assertNotEqual(recovered["id"], retired_response_id)
        self.assertEqual(recovered["status"], "completed")
        self.assertEqual(recovered["output"][0]["call_id"], _RECOVERY_CALL)
        output = '{"status":"shipped"}'
        await connection.conversation.item.create(
            item={"type": "function_call_output", "call_id": _RECOVERY_CALL, "output": output}
        )
        ack = (await receive_until(connection, "conversation.item.done"))[-1]["item"]
        self.assertEqual((ack["call_id"], ack["output"]), (_RECOVERY_CALL, output))
        await connection.response.create()
        events = await receive_until(connection, "response.done")
        spoken = events[-1]["response"]
        self.assertEqual(spoken["status"], "completed")
        self.assertEqual(spoken["output"][0]["content"][0]["transcript"], _RECOVERY_REPLY)
        self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))
        self.assertIn({"role": "tool", "tool_call_id": _RECOVERY_CALL, "content": output}, requests[-1])

    def _assert_tool_terminal(self, terminal, packets, expected_events):
        tool_entries = [item for item in terminal["output"] if item["type"] == "function_call"]
        if _OUTPUT_ADDED not in expected_events:
            self.assertEqual(tool_entries, [])
            return
        (tool,) = tool_entries
        self.assertEqual(tool["call_id"], _RETIRED_CALL)
        tool_status = "completed" if _ARGUMENTS_DONE in expected_events else "incomplete"
        self.assertEqual(tool["status"], tool_status)
        delta = next(packet["delta"] for packet in packets if packet["type"] == _ARGUMENTS_DELTA)
        self.assertEqual(tool["arguments"], delta)
        for packet in packets:
            self.assertEqual(packet.get("item_id", packet.get("item", {}).get("id")), tool["id"])
            if packet["type"] in {_ITEM_DONE, _OUTPUT_DONE}:
                self.assertEqual(packet["item"]["status"], tool_status)
                self.assertEqual(packet["item"]["arguments"], delta)
