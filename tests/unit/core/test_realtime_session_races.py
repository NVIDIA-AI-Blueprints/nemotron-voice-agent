# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordering and buffer ownership checks for the shared Realtime session."""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

from loguru import logger
from starlette.types import Message

from nemotron_voice_agent.core.realtime.conversation import ConversationState
from nemotron_voice_agent.core.realtime.gateway import _Session, create_realtime_router
from nemotron_voice_agent.core.realtime.lifecycle import (
    announce_function_call,
    announce_response,
    emit_finish_from_snapshot,
)
from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError
from nemotron_voice_agent.core.realtime.settings import RealtimeSettings
from nemotron_voice_agent.core.realtime.tool_calls import ClientToolCalls


class _RealtimeSocket:
    """Drive the public route with controlled ASGI receive and send edges."""

    def __init__(self, adapter: AsyncMock):
        self.incoming: asyncio.Queue[tuple[Message, asyncio.Event]] = asyncio.Queue()
        self.outgoing: asyncio.Queue[Message] = asyncio.Queue()
        self.send = AsyncMock(side_effect=self.outgoing.put)
        router = create_realtime_router(lambda: adapter)
        scope = {"type": "websocket", "path": "/v1/realtime", "headers": [], "query_string": b""}
        self.deliver({"type": "websocket.connect"})
        self.task = asyncio.create_task(router(scope, self.receive, self.send))

    def deliver(self, message: Message) -> asyncio.Event:
        received = asyncio.Event()
        self.incoming.put_nowait((message, received))
        return received

    def event(self, kind: str, **fields) -> asyncio.Event:
        return self.deliver({"type": "websocket.receive", "text": json.dumps({"type": kind, **fields})})

    async def receive(self) -> Message:
        message, received = await self.incoming.get()
        received.set()
        return message

    async def next_packet(self) -> Message:
        return await asyncio.wait_for(self.outgoing.get(), 1)

    async def close(self) -> None:
        if not self.task.done():
            self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)


class RealtimeSocketRaceTests(unittest.IsolatedAsyncioTestCase):
    """Exercise the ASGI route when an adapter or the transport stops progressing."""

    async def test_cancel_only_finishes_assistant_parts_that_reached_the_socket(self) -> None:
        """Each cancellation terminal has its matching announcement on the wire."""
        for stalled in ("conversation.item.added", "response.output_item.added", "response.content_part.added"):
            with self.subTest(stalled=stalled):
                announcing = asyncio.Event()
                stopped, release = asyncio.Event(), asyncio.Event()

                async def generate(_request, output):
                    await output.text("Unsent reply.")

                adapter = AsyncMock()
                adapter.generate.side_effect = generate
                adapter.interrupt.side_effect = stopped.set
                socket = _RealtimeSocket(adapter)

                async def send(packet, socket=socket, stalled=stalled, announcing=announcing, release=release):
                    await socket.outgoing.put(packet)
                    if packet.get("text") and json.loads(packet["text"])["type"] == stalled:
                        announcing.set()
                        await release.wait()

                socket.send.side_effect = send
                try:
                    socket.event("session.update", session={})
                    socket.event("response.create")
                    await asyncio.wait_for(announcing.wait(), 1)
                    socket.event("response.cancel")
                    await asyncio.wait_for(stopped.wait(), 1)
                    release.set()
                    events = []
                    while True:
                        packet = await socket.next_packet()
                        if "text" in packet:
                            events.append(json.loads(packet["text"]))
                            if events[-1]["type"] == "response.done":
                                break
                    types = [item["type"] for item in events]
                    self.assertEqual("conversation.item.done" in types, "conversation.item.added" in types)
                    self.assertEqual("response.output_item.done" in types, "response.output_item.added" in types)
                    self.assertEqual("response.content_part.done" in types, "response.content_part.added" in types)
                    self.assertEqual("response.output_audio.done" in types, "response.content_part.added" in types)
                    response = events[-1]["response"]
                    self.assertEqual(response["status"], "cancelled")
                    self.assertEqual(bool(response["output"]), "response.output_item.added" in types)
                    self.assertTrue(
                        all(
                            bool(item["content"]) == (stalled == "response.content_part.added")
                            for item in response["output"]
                        )
                    )
                    self.assertNotIn("response.output_audio.delta", types)
                    item_id = next(
                        event["item"]["id"] for event in events if event["type"] == "conversation.item.added"
                    )
                    session = adapter.start.await_args.args[1]
                    self.assertEqual(
                        session.state.assistant_items[item_id].audio_announced, "response.content_part.added" in types
                    )
                    socket.event("conversation.item.truncate", item_id=item_id, content_index=0, audio_end_ms=0)
                    cut = json.loads((await socket.next_packet())["text"])
                    self.assertEqual(
                        (cut["type"], cut.get("item_id"), cut.get("audio_end_ms")),
                        ("conversation.item.truncated", item_id, 0),
                    )
                finally:
                    release.set()
                    await socket.close()

    async def test_cancel_skips_an_announcement_that_has_not_entered_the_socket_writer(self) -> None:
        """An unsent announcement cannot produce ghost events or provider context."""
        generation_started, begin_announcement = asyncio.Event(), asyncio.Event()
        announcing, stopped = asyncio.Event(), asyncio.Event()
        original_emit = _Session.emit

        async def track_emit(session, event, **kwargs):
            if event["type"] == "conversation.item.created":
                announcing.set()
            await original_emit(session, event, **kwargs)

        async def generate(_request, output):
            generation_started.set()
            await begin_announcement.wait()
            await output.function_call("call-1", "lookup", '{"place":"fixture"}')

        adapter = AsyncMock()
        adapter.generate.side_effect = generate
        adapter.interrupt.side_effect = stopped.set
        socket = _RealtimeSocket(adapter)
        try:
            with patch.object(_Session, "emit", track_emit):
                socket.event("session.update", session={"tools": [{"type": "function", "name": "lookup"}]})
                socket.event("response.create")
                await asyncio.wait_for(generation_started.wait(), 1)
                session = adapter.start.await_args.args[1]
                async with session.write_lock:
                    begin_announcement.set()
                    await asyncio.wait_for(announcing.wait(), 1)
                    socket.event("response.cancel")
                    await asyncio.wait_for(stopped.wait(), 1)
                adapter.generate.side_effect = None
                socket.event("response.create")
                finished = []
                while len(finished) < 2:
                    packet = await socket.next_packet()
                    if "text" not in packet:
                        continue
                    event = json.loads(packet["text"])
                    self.assertNotIn(event["type"], {"conversation.item.added", "response.output_item.done"})
                    if event["type"] == "response.done":
                        finished.append(event["response"])
                self.assertEqual(finished[0]["status"], "cancelled")
                self.assertEqual(finished[0]["output"], [])
                self.assertFalse(adapter.generate.await_args.args[0].messages)
        finally:
            await socket.close()

    async def test_cancel_closes_when_the_active_announcement_write_fails_or_times_out(self) -> None:
        """An unresolved announcement must not delay interruption or invent terminal events."""
        for write_fails in (False, True):
            with self.subTest(write_fails=write_fails):
                announcing, stopped = asyncio.Event(), asyncio.Event()

                async def generate(_request, output):
                    await output.text("Unsent reply.")

                adapter = AsyncMock()
                adapter.generate.side_effect = generate
                adapter.interrupt.side_effect = stopped.set
                socket = _RealtimeSocket(adapter)

                async def send(packet, socket=socket, announcing=announcing, stopped=stopped, write_fails=write_fails):
                    if packet.get("text") and json.loads(packet["text"])["type"] == "response.output_item.added":
                        announcing.set()
                        await stopped.wait()
                        if write_fails:
                            raise RuntimeError("controlled metadata send failure")
                        await asyncio.Future()
                    await socket.outgoing.put(packet)

                socket.send.side_effect = send
                try:
                    with patch("nemotron_voice_agent.core.realtime.gateway._ANNOUNCEMENT_WRITE_TIMEOUT", 0.1):
                        socket.event("session.update", session={})
                        socket.event("response.create")
                        await asyncio.wait_for(announcing.wait(), 1)
                        socket.event("response.cancel")
                        await asyncio.wait_for(stopped.wait(), 1)
                        while True:
                            packet = await socket.next_packet()
                            if packet["type"] == "websocket.close":
                                break
                            if "text" in packet:
                                event = json.loads(packet["text"])
                                self.assertNotIn(event["type"], {"response.output_item.done", "response.done"})
                        self.assertEqual(packet["code"], 1011)
                        await asyncio.wait_for(socket.task, 1)
                finally:
                    await socket.close()

    async def test_native_interruption_preserves_the_accepted_output_of_an_in_flight_tool_announcement(self) -> None:
        """A client receipt releases a stuck function publication and enters the next request."""
        announcing, submitted = asyncio.Event(), asyncio.Event()
        original_stage = ClientToolCalls.stage_output

        async def generate(_request, output):
            await output.function_call("call-1", "lookup", '{"place":"fixture"}')

        def observe_stage(calls, **kwargs):
            original_stage(calls, **kwargs)
            submitted.set()

        adapter = AsyncMock()
        adapter.generate.side_effect = generate
        socket = _RealtimeSocket(adapter)

        async def send(packet):
            await socket.outgoing.put(packet)
            if packet.get("text") and json.loads(packet["text"])["type"] == "response.function_call_arguments.done":
                announcing.set()
                await asyncio.Future()

        socket.send.side_effect = send
        try:
            with patch.object(ClientToolCalls, "stage_output", observe_stage):
                socket.event("session.update", session={"tools": [{"type": "function", "name": "lookup"}]})
                socket.event("response.create")
                await asyncio.wait_for(announcing.wait(), 1)
                socket.event(
                    "conversation.item.create",
                    item={"type": "function_call_output", "call_id": "call-1", "output": "Exact tool result"},
                )
                await asyncio.wait_for(submitted.wait(), 1)
                session = adapter.start.await_args.args[1]
                await asyncio.wait_for(session.speech_started(), 1)
            adapter.generate.side_effect = None
            socket.event("response.create")
            finished, client_results = [], []
            while len(finished) < 2:
                packet = await socket.next_packet()
                event = json.loads(packet["text"]) if "text" in packet else {}
                if event.get("type") == "conversation.item.added" and event["item"]["type"] == "function_call_output":
                    client_results.append(event["item"]["output"])
                if event.get("type") == "response.done":
                    finished.append(event["response"])
            self.assertEqual(client_results, ["Exact tool result"])
            self.assertEqual(finished[0]["status"], "cancelled")
            self.assertEqual(finished[0]["output"][0]["status"], "completed")
            history = adapter.generate.await_args.args[0].messages
            self.assertEqual(history[0]["tool_calls"][0]["id"], "call-1")
            self.assertEqual(history[1], {"role": "tool", "tool_call_id": "call-1", "content": "Exact tool result"})
        finally:
            await socket.close()

    async def test_cancel_reports_arguments_the_client_received_without_publishing_the_tool(self) -> None:
        """Finishing an in-flight delta does not authorize execution of a partial call."""
        announcing, stopped, release, rejected = (asyncio.Event() for _ in range(4))
        original_reject = _Session.reject

        async def observe_reject(session, error):
            if error.code == "invalid_item":
                rejected.set()
            await original_reject(session, error)

        async def generate(_request, output):
            await output.function_call("call-1", "lookup", '{"id":1}')

        adapter = AsyncMock()
        adapter.generate.side_effect = generate
        adapter.interrupt.side_effect = stopped.set
        socket = _RealtimeSocket(adapter)

        async def send(packet):
            await socket.outgoing.put(packet)
            if packet.get("text") and json.loads(packet["text"])["type"] == "response.function_call_arguments.delta":
                announcing.set()
                await release.wait()

        socket.send.side_effect = send
        try:
            with patch.object(_Session, "reject", observe_reject):
                socket.event("session.update", session={"tools": [{"type": "function", "name": "lookup"}]})
                socket.event("response.create")
                await asyncio.wait_for(announcing.wait(), 1)
                socket.event(
                    "conversation.item.create",
                    item={"type": "function_call_output", "call_id": "call-1", "output": "Unsolicited result"},
                )
                await asyncio.wait_for(rejected.wait(), 1)
                session = adapter.start.await_args.args[1]
                interrupting = asyncio.create_task(session.speech_started())
                await asyncio.wait_for(stopped.wait(), 1)
                release.set()
                await asyncio.wait_for(interrupting, 1)
            while True:
                packet = await socket.next_packet()
                event = json.loads(packet["text"]) if "text" in packet else {}
                self.assertNotEqual(event.get("type"), "response.function_call_arguments.done")
                if event.get("type") == "response.done":
                    break
            (call,) = event["response"]["output"]
            self.assertEqual((call["status"], call["arguments"]), ("incomplete", '{"id":1}'))
            self.assertFalse(session.messages)
        finally:
            release.set()
            await socket.close()

    async def test_active_cutoff_keeps_the_context_of_a_tool_delivered_during_cancellation(self) -> None:
        """Clear the truncated transcript after settling a simultaneous tool send."""
        stopped, release = asyncio.Event(), asyncio.Event()

        async def generate(_request, output):
            await output.text("The caller interrupted this reply.")
            await output.audio(b"\x01\x00" * 2400)
            await output.function_call("call-1", "lookup", "{}")

        adapter = AsyncMock()
        adapter.generate.side_effect = generate
        adapter.interrupt.side_effect = stopped.set
        socket = _RealtimeSocket(adapter)

        async def send(packet):
            await socket.outgoing.put(packet)
            if packet.get("text") and json.loads(packet["text"])["type"] == "response.function_call_arguments.done":
                await release.wait()

        async def receive(kind: str) -> dict:
            while True:
                packet = await socket.next_packet()
                event = json.loads(packet["text"]) if "text" in packet else {}
                if event.get("type") in (kind, "error"):
                    return event

        socket.send.side_effect = send
        try:
            socket.event("session.update", session={"tools": [{"type": "function", "name": "lookup"}]})
            socket.event("response.create")
            audio = await receive("response.output_audio.delta")
            await receive("response.function_call_arguments.done")
            socket.event("conversation.item.truncate", item_id=audio["item_id"], content_index=0, audio_end_ms=50)
            await asyncio.wait_for(stopped.wait(), 1)
            release.set()
            self.assertEqual((await receive("conversation.item.truncated"))["type"], "conversation.item.truncated")
            adapter.generate.side_effect = None
            socket.event("response.create")
            self.assertEqual((await receive("response.done"))["type"], "response.done")
            history = adapter.generate.await_args.args[0].messages
            self.assertIsNone(history[0]["content"])
            self.assertEqual(history[0]["tool_calls"][0]["id"], "call-1")
            self.assertEqual(json.loads(history[1]["content"]), {"error": "client_tool_call_cancelled"})
        finally:
            release.set()
            await socket.close()

    async def test_failed_audio_reply_retains_only_speech_already_sent(self) -> None:
        """A zero-audio failure excludes unheard text from the next provider request."""
        for sent_audio, delivered_tool, speech_failed in (
            (False, False, False),
            (True, False, False),
            (False, True, False),
            (True, True, True),
        ):
            with self.subTest(sent_audio=sent_audio, delivered_tool=delivered_tool, speech_failed=speech_failed):
                marker = "private fixture content"
                adapter = AsyncMock()
                seen_requests = []
                result_received = asyncio.Event()

                async def generate(
                    request,
                    output,
                    sent_audio=sent_audio,
                    delivered_tool=delivered_tool,
                    marker=marker,
                    seen_requests=seen_requests,
                    result_received=result_received,
                    speech_failed=speech_failed,
                ):
                    seen_requests.append(request.messages)
                    if len(seen_requests) == 1:
                        await output.text("Part of the reply.")
                        if sent_audio:
                            await output.audio(b"\0\0" * 240)
                        if delivered_tool:
                            await output.function_call("call-1", "lookup", "{}")
                            await result_received.wait()
                        if speech_failed:
                            output.speech_failed()
                        raise RuntimeError(marker)
                    await output.text("Next reply.")
                    await output.audio(b"\0\0" * 240)

                adapter.generate.side_effect = generate
                log = []
                listener = logger.add(log.append, diagnose=True)
                socket = _RealtimeSocket(adapter)
                try:
                    socket.event("session.update", session={"tools": [{"type": "function", "name": "lookup"}]})
                    socket.event("response.create")
                    done = []
                    while len(done) < 2:
                        packet = await socket.next_packet()
                        event = json.loads(packet["text"]) if "text" in packet else {}
                        if event.get("type") == "response.function_call_arguments.done":
                            socket.event(
                                "conversation.item.create",
                                item={"type": "function_call_output", "call_id": "call-1", "output": "Verified fact"},
                            )
                        if event.get("item", {}).get("type") == "function_call_output":
                            result_received.set()
                        if event.get("type") == "response.done":
                            done.append(event["response"])
                            if len(done) == 1:
                                socket.event("response.create")
                    self.assertEqual([response["status"] for response in done], ["failed", "completed"])
                    history = seen_requests[1]
                    if delivered_tool:
                        self.assertIsNone(history[0]["content"])
                        self.assertEqual(history[0]["tool_calls"][0]["id"], "call-1")
                        self.assertEqual(history[1]["content"], "Verified fact")
                    elif sent_audio:
                        self.assertEqual(history[0]["content"], "Part of the reply.")
                    else:
                        self.assertFalse(history)
                    self.assertNotIn(marker, json.dumps(done))
                    self.assertNotIn(marker, "".join(log))
                finally:
                    logger.remove(listener)
                    await socket.close()

    async def test_truncate_waits_for_the_audio_write_the_client_already_received(self) -> None:
        """Wait for needed PCM while ignoring unrelated backpressure and failed writes."""
        original_truncate = _Session._truncate
        for blocked_packet, write_fails in ((1, False), (2, False), (1, True)):
            with self.subTest(blocked_packet=blocked_packet, write_fails=write_fails):
                await self._check_truncate_during_audio_write(original_truncate, blocked_packet, write_fails)

    async def _check_truncate_during_audio_write(self, original_truncate, blocked_packet, write_fails):
        release = asyncio.Event()
        truncating = asyncio.Event()

        async def track_truncate(session, message):
            truncating.set()
            await original_truncate(session, message)

        async def generate(_request, output):
            await output.text("The client interrupted this answer.")
            await output.audio(b"\x01\x00" * 2400)
            await output.audio(b"\x02\x00" * 2400)
            await asyncio.Future()

        adapter = AsyncMock()
        adapter.generate.side_effect = generate
        socket = _RealtimeSocket(adapter)
        sent_audio = 0

        async def send(packet):
            nonlocal sent_audio
            await socket.outgoing.put(packet)
            if packet.get("text") and json.loads(packet["text"])["type"] == "response.output_audio.delta":
                sent_audio += 1
                if sent_audio == blocked_packet:
                    await release.wait()
                    if write_fails:
                        raise RuntimeError("Controlled audio write failure")

        socket.send.side_effect = send
        try:
            socket.event("session.update", session={})
            socket.event("response.create")
            received_audio = 0
            while received_audio < blocked_packet:
                packet = await socket.next_packet()
                event = json.loads(packet["text"]) if "text" in packet else {}
                if event.get("type") == "response.output_audio.delta":
                    received_audio += 1
            with patch.object(_Session, "_truncate", track_truncate):
                socket.event("conversation.item.truncate", item_id=event["item_id"], content_index=0, audio_end_ms=100)
                await asyncio.wait_for(truncating.wait(), 1)
                if blocked_packet == 1:
                    release.set()
                received = []
                while True:
                    received.append(json.loads((await socket.next_packet())["text"]))
                    if received[-1]["type"] in {"error", "conversation.item.truncated"}:
                        break
            if write_fails:
                self.assertEqual(received[-1]["type"], "error", received[-1])
                self.assertEqual(received[-1]["error"]["code"], "invalid_truncate")
            else:
                self.assertEqual(received[-1]["type"], "conversation.item.truncated", received[-1])
                self.assertEqual(received[-1]["audio_end_ms"], 100)
                self.assertEqual(received[-2]["type"], "response.done")
                self.assertEqual(received[-2]["response"]["status"], "cancelled")
        finally:
            release.set()
            await socket.close()

    async def test_cancel_during_start_closes_the_unpublished_adapter(self) -> None:
        """Close the adapter even when no session update has completed."""
        for parent_cancelled, cleanup_fails in ((False, False), (True, False), (False, True)):
            with self.subTest(parent_cancelled=parent_cancelled, cleanup_fails=cleanup_fails):
                started = asyncio.Event()
                adapter = AsyncMock()
                if cleanup_fails:
                    adapter.close.side_effect = RuntimeError("controlled startup cleanup failure")

                async def start(_settings, _sink, started=started):
                    started.set()
                    await asyncio.Event().wait()

                adapter.start.side_effect = start
                socket = _RealtimeSocket(adapter)
                self.addAsyncCleanup(socket.close)
                socket.event("session.update", session={})
                await asyncio.wait_for(started.wait(), 1)
                if parent_cancelled:
                    socket.task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(socket.task, 1)
                else:
                    socket.deliver({"type": "websocket.disconnect", "code": 1000})
                    await asyncio.wait_for(socket.task, 1)
                adapter.close.assert_awaited_once()
                sent = [call.args[0] for call in socket.send.await_args_list]
                self.assertEqual([packet["type"] for packet in sent], ["websocket.accept", "websocket.send"])
                self.assertEqual(json.loads(sent[-1]["text"])["type"], "session.created")

    async def test_peer_disconnect_preempts_dispatch_without_running_the_queued_command(self) -> None:
        """An active adapter operation cannot conceal a peer disconnect."""
        started = asyncio.Event()
        cancelled = asyncio.Event()
        adapter = AsyncMock()

        async def feed(_pcm):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        adapter.feed_audio.side_effect = feed
        socket = _RealtimeSocket(adapter)
        self.addAsyncCleanup(socket.close)
        socket.event("session.update", session={})
        socket.event("input_audio_buffer.append", audio="AAA=")
        await asyncio.wait_for(started.wait(), 1)
        pending = socket.event("input_audio_buffer.clear")
        await asyncio.wait_for(pending.wait(), 1)
        adapter.clear_audio.assert_not_awaited()
        socket.deliver({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(socket.task, 1)
        self.assertTrue(cancelled.is_set())
        adapter.clear_audio.assert_not_awaited()
        adapter.close.assert_awaited_once()

    async def test_queued_command_runs_in_order_after_the_active_command(self) -> None:
        """Queued audio commands preserve their order during an adapter wait."""
        started = asyncio.Event()
        release = asyncio.Event()
        adapter = AsyncMock()

        async def feed(_pcm):
            started.set()
            await release.wait()

        adapter.feed_audio.side_effect = feed
        socket = _RealtimeSocket(adapter)
        self.addAsyncCleanup(socket.close)
        socket.event("session.update", session={})
        socket.event("input_audio_buffer.append", audio="AAA=")
        await asyncio.wait_for(started.wait(), 1)
        pending = socket.event("input_audio_buffer.clear")
        await asyncio.wait_for(pending.wait(), 1)
        adapter.clear_audio.assert_not_awaited()

        release.set()
        self.assertEqual((await socket.next_packet())["type"], "websocket.accept")
        events = [json.loads((await socket.next_packet())["text"])["type"] for _ in range(3)]
        self.assertEqual(events, ["session.created", "session.updated", "input_audio_buffer.cleared"])
        adapter.clear_audio.assert_awaited_once()
        socket.deliver({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(socket.task, 1)

    async def test_pending_command_overflow_closes_without_dispatching_queued_commands(self) -> None:
        """Report overload instead of silently dropping a queued client event."""
        started = asyncio.Event()
        adapter = AsyncMock()

        async def feed(_pcm):
            started.set()
            await asyncio.Event().wait()

        adapter.feed_audio.side_effect = feed
        with patch("nemotron_voice_agent.core.realtime.gateway._MAX_PENDING_EVENTS", 1):
            socket = _RealtimeSocket(adapter)
            self.addAsyncCleanup(socket.close)
            socket.event("session.update", session={})
            socket.event("input_audio_buffer.append", audio="AAA=")
            await asyncio.wait_for(started.wait(), 1)
            socket.event("input_audio_buffer.clear")
            socket.event("input_audio_buffer.clear")
            await asyncio.wait_for(socket.task, 1)

        self.assertEqual(socket.send.await_args.args[0], {"type": "websocket.close", "code": 1013, "reason": ""})
        adapter.clear_audio.assert_not_awaited()
        adapter.close.assert_awaited_once()

    async def test_background_failure_finishes_its_close_without_a_peer_event(self) -> None:
        """A native failure retains its terminal egress before the idle reader is stopped."""
        closing = asyncio.Event()
        release = asyncio.Event()
        adapter = AsyncMock()
        socket = _RealtimeSocket(adapter)
        self.addAsyncCleanup(socket.close)

        async def send(packet: Message) -> None:
            if packet["type"] == "websocket.close":
                closing.set()
                await release.wait()
            await socket.outgoing.put(packet)

        socket.send.side_effect = send
        socket.event("session.update", session={})
        await socket.next_packet()
        await socket.next_packet()
        await socket.next_packet()
        sink = adapter.start.await_args.args[1]
        failure = asyncio.create_task(sink.failed())
        try:
            await asyncio.wait_for(closing.wait(), 1)
            self.assertFalse(socket.task.done())
            adapter.close.assert_not_awaited()
        finally:
            release.set()
            await asyncio.wait_for(failure, 1)
        await asyncio.wait_for(socket.task, 1)
        error = json.loads((await socket.next_packet())["text"])
        self.assertEqual((error["type"], error["error"]["code"]), ("error", "runtime_error"))
        self.assertEqual((await socket.next_packet())["code"], 1011)
        adapter.close.assert_awaited_once()


class RealtimeSessionRaceTests(unittest.IsolatedAsyncioTestCase):
    """Check protocol behavior at deliberately stalled write and media edges."""

    async def test_playback_limit_counts_only_the_audio_sent_in_the_negotiated_dialect(self) -> None:
        """A hidden wire alias cannot extend the receiver's playback duration."""
        transcript = "The caller heard this entire message."

        async def generate(_request, sink) -> None:
            await sink.text(transcript)
            await sink.audio(b"\x01\x00" * 2400)

        for beta, delta_type in ((False, "response.output_audio.delta"), (True, "response.audio.delta")):
            with self.subTest(beta=beta):
                adapter = AsyncMock()
                adapter.generate.side_effect = generate
                socket = AsyncMock()
                session = _Session(socket, lambda adapter=adapter: adapter, beta=beta, tool_timeout_secs=1)
                session.adapter = adapter
                try:
                    await session.dispatch({"type": "response.create"})
                    await asyncio.wait_for(session.response_task, 1)
                    item_id = session.output.item_id
                    types = [json.loads(call.args[0])["type"] for call in socket.send_text.await_args_list]
                    self.assertEqual(
                        [kind for kind in types if kind in {"response.output_audio.delta", "response.audio.delta"}],
                        [delta_type],
                    )
                    truncate = {"type": "conversation.item.truncate", "item_id": item_id, "content_index": 0}
                    with self.assertRaises(RealtimeProtocolError) as caught:
                        await session.dispatch({**truncate, "audio_end_ms": 101})
                    self.assertEqual(caught.exception.param, "audio_end_ms")
                    await session.dispatch({**truncate, "audio_end_ms": 100})
                    self.assertEqual(session.messages[-1]["content"], transcript)
                finally:
                    await session.close()

    async def test_truncate_acknowledges_after_the_items_in_flight_terminal_events(self) -> None:
        """A pending snapshot cannot put the old transcript after a cutoff acknowledgement."""
        terminal_started = asyncio.Event()
        release = asyncio.Event()
        events = []

        async def send_text(packet: str) -> None:
            event = json.loads(packet)
            if event["type"] == "response.output_audio.done":
                terminal_started.set()
                await release.wait()
            events.append(event)

        async def generate(_request, sink) -> None:
            await sink.text("This reply is being truncated.")
            await sink.audio(b"\x01\x00" * 2400)

        adapter = AsyncMock()
        adapter.generate.side_effect = generate
        socket = AsyncMock()
        socket.send_text.side_effect = send_text
        session = _Session(socket, lambda: adapter, beta=False, tool_timeout_secs=1)
        session.adapter = adapter
        try:
            await session.dispatch({"type": "response.create"})
            await asyncio.wait_for(terminal_started.wait(), 1)
            item_id = session.output.item_id
            cut = asyncio.create_task(
                session.dispatch(
                    {"type": "conversation.item.truncate", "item_id": item_id, "content_index": 0, "audio_end_ms": 5}
                )
            )
            await asyncio.sleep(0)
            self.assertFalse(cut.done())
            self.assertTrue(session.state.assistant_items[item_id].transcript_removed)
            self.assertFalse(session.messages)
            release.set()
            await asyncio.wait_for(asyncio.gather(session.response_task, cut), 1)
            self.assertEqual([event["type"] for event in events[-2:]], ["response.done", "conversation.item.truncated"])
            adapter.interrupt.assert_not_awaited()
        finally:
            release.set()
            await session.close()

    async def test_response_requested_during_commit_uses_the_current_transcript(self) -> None:
        """A client may send response.create as soon as the commit reaches it."""
        dispatched = asyncio.Event()
        release = asyncio.Event()

        async def send_text(packet: str) -> None:
            if json.loads(packet)["type"] == "input_audio_buffer.committed":
                dispatched.set()
                await release.wait()

        adapter = AsyncMock()
        socket = AsyncMock()
        socket.send_text.side_effect = send_text
        session = _Session(socket, lambda: adapter, beta=False, tool_timeout_secs=1)
        session.adapter = adapter
        session.settings = RealtimeSettings(auto_response=False)
        publishing = asyncio.create_task(session.transcript("This is the committed utterance."))
        await asyncio.wait_for(dispatched.wait(), 1)
        responding = asyncio.create_task(session.dispatch({"type": "response.create"}))
        await asyncio.sleep(0)
        release.set()
        await asyncio.wait_for(asyncio.gather(publishing, responding), 1)
        await asyncio.wait_for(session.response_task, 1)

        request = adapter.generate.await_args.args[0]
        self.assertEqual(request.messages[-1], {"role": "user", "content": "This is the committed utterance."})
        await session.close()

    async def test_input_format_change_invalidates_buffered_pcm(self) -> None:
        """A format change discards the previous native audio batch."""
        adapter = AsyncMock()
        session = _Session(AsyncMock(), lambda: adapter, beta=False, tool_timeout_secs=1)
        await session.dispatch({"type": "session.update", "session": {"audio": {"input": {"turn_detection": None}}}})
        await session.dispatch({"type": "input_audio_buffer.append", "audio": "AAA="})
        await session.dispatch({"type": "session.update", "session": {"audio": {"input": {"format": {"rate": 16000}}}}})
        with self.assertRaises(RealtimeProtocolError) as caught:
            await session.dispatch({"type": "input_audio_buffer.commit"})
        self.assertEqual(caught.exception.code, "input_audio_buffer_commit_empty")
        adapter.commit_audio.assert_not_awaited()
        await session.close()

    async def test_vad_uses_native_offsets_for_batched_input(self) -> None:
        """A complete PCM batch leaves the two native timestamps distinct."""
        adapter = AsyncMock()
        socket = AsyncMock()
        session = _Session(socket, lambda: adapter, beta=False, tool_timeout_secs=1)
        await session.dispatch({"type": "session.update", "session": {}})
        session.state.add_input_audio(48_000, 24_000)
        await session.speech_started(offset_ms=96)
        await session.speech_stopped(offset_ms=704)

        start, stop = (json.loads(call.args[0]) for call in socket.send_text.await_args_list[-2:])
        self.assertEqual(start["audio_start_ms"], 96)
        self.assertEqual(stop["audio_end_ms"], 704)
        self.assertEqual(start["item_id"], stop["item_id"])
        await session.close()

    async def test_concurrent_text_and_media_announce_one_ordered_item(self) -> None:
        """Content-part events cannot overtake an item whose write is pending."""
        state = ConversationState()
        first_item = asyncio.Event()
        release = asyncio.Event()
        emitted = []

        async def emit(event: dict) -> None:
            emitted.append(event["type"])
            if event["type"] == "conversation.item.created":
                first_item.set()
                await release.wait()

        first = asyncio.create_task(announce_response(state, emit))
        await asyncio.wait_for(first_item.wait(), 1)
        second = asyncio.create_task(announce_response(state, emit))
        await asyncio.sleep(0)
        try:
            self.assertEqual(emitted, ["response.created", "conversation.item.created"])
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(first, second), 1)
        self.assertEqual(
            emitted,
            [
                "response.created",
                "conversation.item.created",
                "response.output_item.added",
                "response.content_part.added",
            ],
        )

    async def test_queued_media_announcement_cannot_open_or_join_a_later_response(self) -> None:
        """A cancelled generation stays invalid even while media waits for the announcement lock."""
        for begin_next in (False, True):
            with self.subTest(begin_next=begin_next):
                state = ConversationState()
                state.begin_response()
                owner = state.response_generation
                waiting = asyncio.Event()
                emit = AsyncMock()

                async def announce_queued_media(state, emit, owner, waiting):
                    waiting.set()
                    return await announce_response(state, emit, generation=owner)

                async with state.announcement_lock:
                    queued = asyncio.create_task(announce_queued_media(state, emit, owner, waiting))
                    await asyncio.wait_for(waiting.wait(), 1)
                    self.assertFalse(queued.done())
                    state.complete_response("cancelled")
                    state.reset_response_slot(generation=owner)
                    next_id = state.begin_response()[0] if begin_next else None

                self.assertEqual(await asyncio.wait_for(queued, 1), ("", False))
                emit.assert_not_awaited()
                self.assertEqual(state.response_id, next_id)
                self.assertFalse(state.output_item_announced)

                if next_id is not None:
                    self.assertEqual(
                        await announce_response(state, emit, generation=state.response_generation), (next_id, False)
                    )
                    self.assertTrue(state.output_item_announced)

    async def test_partial_function_egress_is_incomplete_when_cancelled(self) -> None:
        """A cancelled response cannot report a partially written call as complete."""
        state = ConversationState()
        sending = asyncio.Event()
        never_release = asyncio.Event()
        events = []

        async def emit(event: dict) -> None:
            events.append(event)
            if event["type"] == "response.output_item.added":
                sending.set()
                await never_release.wait()

        writing = asyncio.create_task(
            announce_function_call(state, emit, call_id="call-1", name="lookup", arguments='{"id":1}')
        )
        await asyncio.wait_for(sending.wait(), 1)
        snapshot = state.complete_response("cancelled")
        self.assertIsNotNone(snapshot)
        writing.cancel()
        await asyncio.gather(writing, return_exceptions=True)
        await emit_finish_from_snapshot(snapshot, emit)
        done = events[-1]["response"]
        self.assertEqual((done["status"], done["output"][0]["status"]), ("cancelled", "incomplete"))
        self.assertEqual(done["output"][0]["arguments"], "")
        kinds = [event["type"] for event in events]
        self.assertLess(kinds.index("conversation.item.created"), kinds.index("conversation.item.done"))

    async def test_terminal_context_error_after_vad_closes_the_socket(self) -> None:
        """VAD-driven generation uses the same terminal error behavior as client events."""
        adapter = AsyncMock()
        socket = AsyncMock()
        session = _Session(socket, lambda: adapter, beta=False, tool_timeout_secs=1)
        session.adapter = adapter
        session.tools.call_emitted(call_id="call-1", name="lookup", response_id="response-1")
        session.tools.call_delivery_confirmed("call-1")
        session.tools.response_finished(response_id="response-1", status="completed")
        session.tools.stage_output(call_id="call-1", output="result")
        session.tools.mark_result_applied("call-1", applied=False)
        await session.transcript("my next question")
        socket.close.assert_awaited_once_with(code=1011)
        sent = json.loads(socket.send_text.await_args.args[0])
        self.assertEqual(sent["error"]["code"], "client_tool_context_unavailable")
        adapter.generate.assert_not_awaited()
        await session.close()

    async def test_barge_in_interrupts_an_in_flight_audio_write(self) -> None:
        """Speech start stops native output even while audio holds the socket writer."""
        audio_started = asyncio.Event()
        never_release = asyncio.Event()
        events = []

        async def send_text(packet: str) -> None:
            event = json.loads(packet)
            events.append(event)
            if event["type"] == "response.output_audio.delta":
                audio_started.set()
                await never_release.wait()

        async def generate(_request, sink) -> None:
            await sink.audio(b"\x00\x08")

        adapter = AsyncMock()
        adapter.generate.side_effect = generate
        socket = AsyncMock()
        socket.send_text.side_effect = send_text
        session = _Session(socket, lambda: adapter, beta=False, tool_timeout_secs=1)
        session.adapter = adapter
        try:
            await session.dispatch({"type": "response.create"})
            await asyncio.wait_for(audio_started.wait(), 1)
            await asyncio.wait_for(session.speech_started(), 1)
            adapter.interrupt.assert_awaited_once()
            kinds = [event["type"] for event in events]
            self.assertLess(kinds.index("input_audio_buffer.speech_started"), kinds.index("response.done"))
            self.assertEqual(events[-1]["response"]["status"], "cancelled")
        finally:
            await session.close()
