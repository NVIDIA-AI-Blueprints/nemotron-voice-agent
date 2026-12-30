# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protect acknowledged Pipecat conversation items at the native cancellation boundary."""

import asyncio
import base64
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from fastapi import WebSocket
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterruptionFrame,
    LLMMessagesAppendFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.frame_processor import FrameDirection

from nemotron_voice_agent.pipecat.examples.generic import pipeline
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.observer import RealtimeLifecycleObserver
from tests.unit.pipecat import test_realtime_generic_e2e as generic_fixture
from tests.unit.pipecat.test_realtime_generic_e2e import FakeSpeechToText, chunk
from tests.unit.realtime_sdk import receive_until


class RealtimeHistoryAcknowledgmentTests(IsolatedAsyncioTestCase):
    """Keep acknowledged history ordered through Realtime interruptions."""

    async def test_clear_during_commit_write_preserves_the_committed_audio_item(self) -> None:
        """Settle the committed item on the first clear and keep the next transcript separate."""
        failure_type = "conversation.item.input_audio_transcription.failed"
        previous = "The earlier utterance."
        replacement = "The replacement utterance."
        transcripts = iter((previous, replacement))
        writing_commit = asyncio.Event()
        clear_applied = asyncio.Event()
        release_commit = asyncio.Event()
        first_stop_finished = asyncio.Event()

        class ScriptedASR(FakeSpeechToText):
            """Deliver a distinct finalized transcript on each input packet."""

            async def process_frame(self, frame, direction):
                """Model the normal ASR and VAD input sequence."""
                await super().process_frame(frame, direction)
                if isinstance(frame, InputAudioRawFrame) and direction == FrameDirection.DOWNSTREAM:
                    await self.push_frame(VADUserStartedSpeakingFrame())
                    await self.push_frame(
                        TranscriptionFrame(text=next(transcripts), user_id="user", timestamp="", finalized=True)
                    )
                    await self.push_frame(VADUserStoppedSpeakingFrame())

        send_text = WebSocket.send_text
        on_input_cleared = RealtimeLifecycleObserver.on_input_cleared
        handle_frame = RealtimeLifecycleObserver._handle_frame

        async def delay_first_commit(websocket, payload):
            if json.loads(payload)["type"] == "input_audio_buffer.committed" and not writing_commit.is_set():
                writing_commit.set()
                await release_commit.wait()
            await send_text(websocket, payload)

        async def record_clear(observer):
            await on_input_cleared(observer)
            clear_applied.set()

        async def record_stop(observer, frame):
            await handle_frame(observer, frame)
            if isinstance(frame, UserStoppedSpeakingFrame):
                first_stop_finished.set()

        async def complete(_model, _context):
            async def held_reply():
                await asyncio.Future()
                yield chunk({}, "stop")

            return held_reply()

        fixture = generic_fixture.RealtimeClientToolsEndToEndTests()
        self.addCleanup(fixture.doCleanups)
        with (
            patch.object(WebSocket, "send_text", delay_first_commit),
            patch.object(RealtimeLifecycleObserver, "on_input_cleared", record_clear),
        ):
            async with fixture.connected_pipeline(
                "generic-assistant", pipeline, complete, stt=ScriptedASR, frame_observer=record_stop
            ) as connection:
                try:
                    await receive_until(connection, "session.created")
                    await connection.session.update(session={"type": "realtime"})
                    await receive_until(connection, "session.updated")
                    pcm = base64.b64encode(b"\x04\x00" * 960).decode()
                    await connection.input_audio_buffer.append(audio=pcm)
                    await asyncio.wait_for(writing_commit.wait(), 3)
                    await connection.input_audio_buffer.clear()
                    await asyncio.wait_for(clear_applied.wait(), 3)
                    release_commit.set()
                    events = await receive_until(connection, "input_audio_buffer.cleared", raw=True)
                    await asyncio.wait_for(first_stop_finished.wait(), 3)
                    if not any(event["type"] == failure_type for event in events):
                        events.extend(await receive_until(connection, failure_type, raw=True))
                    committed_id = next(
                        event["item_id"] for event in events if event["type"] == "input_audio_buffer.committed"
                    )
                    [old_failure] = [event for event in events if event["type"] == failure_type]
                    self.assertEqual(
                        (old_failure["item_id"], old_failure["error"]["code"]),
                        (committed_id, "input_audio_buffer_cleared"),
                    )
                    await connection.input_audio_buffer.append(audio=pcm)
                    events.extend(
                        await receive_until(
                            connection, "conversation.item.input_audio_transcription.completed", raw=True
                        )
                    )
                finally:
                    release_commit.set()

        old_commit, new_commit = [event for event in events if event["type"] == "input_audio_buffer.committed"]
        old_id, new_id = old_commit["item_id"], new_commit["item_id"]
        self.assertNotEqual(old_id, new_id)
        self.assertIsNone(old_commit["previous_item_id"])
        self.assertEqual(new_commit["previous_item_id"], old_id)
        for item_id, prior_id in ((old_id, None), (new_id, old_id)):
            item_events = [event for event in events if event.get("item", {}).get("id") == item_id]
            self.assertEqual(
                [event["type"] for event in item_events], ["conversation.item.added", "conversation.item.done"]
            )
            self.assertEqual([event["previous_item_id"] for event in item_events], [prior_id, prior_id])
        old_terminals = [
            event
            for event in events
            if event.get("item_id") == old_id
            and event["type"].startswith("conversation.item.input_audio_transcription.")
        ]
        self.assertEqual(old_terminals, [old_failure])
        old_item_done = next(
            event for event in events if event["type"] == "conversation.item.done" and event["item"]["id"] == old_id
        )
        self.assertLess(events.index(old_item_done), events.index(old_failure))
        self.assertEqual((events[-1]["item_id"], events[-1]["transcript"]), (new_id, replacement))

    async def test_acknowledged_assistant_seed_survives_cancellation(self) -> None:
        """Keep a queued seed in the first provider request after the cancellation."""
        assistant = {"role": "assistant", "content": "The caller chose the autumn menu."}
        user = {"role": "user", "content": "What menu did I choose?"}
        seed_applying = asyncio.Event()
        release_seed = asyncio.Event()
        cut_applied = asyncio.Event()
        first_provider_entered = asyncio.Event()
        context_requests = []
        process_user_frame = LLMUserAggregator.process_frame

        async def held_history_append(aggregator, frame, direction):
            if isinstance(frame, LLMMessagesAppendFrame) and frame.messages == [assistant]:
                seed_applying.set()
                await release_seed.wait()
            await process_user_frame(aggregator, frame, direction)
            if isinstance(frame, InterruptionFrame):
                cut_applied.set()

        async def complete(_model, context):
            first_request = not context_requests
            context_requests.append([message for message in context.get_messages() if message["role"] != "system"])

            async def replay():
                if first_request:
                    first_provider_entered.set()
                    await asyncio.Future()
                yield chunk({"content": "You chose the autumn menu."})
                yield chunk({}, "stop")

            return replay()

        fixture = generic_fixture.RealtimeClientToolsEndToEndTests()
        self.addCleanup(fixture.doCleanups)
        with patch.object(LLMUserAggregator, "process_frame", held_history_append):
            async with fixture.connected_pipeline("generic-assistant", pipeline, complete) as connection:
                try:
                    await receive_until(connection, "session.created")
                    await connection.session.update(session={"type": "realtime"})
                    await receive_until(connection, "session.updated")
                    await connection.response.create()
                    first = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                    await asyncio.wait_for(first_provider_entered.wait(), 3)

                    for message, text_type in ((assistant, "output_text"), (user, "input_text")):
                        content = [{"type": text_type, "text": message["content"]}]
                        await connection.conversation.item.create(
                            item={"type": "message", "role": message["role"], "content": content}
                        )
                        item = (await receive_until(connection, "conversation.item.done"))[-1]["item"]
                        self.assertEqual((item["role"], item["content"]), (message["role"], content))
                    await asyncio.wait_for(seed_applying.wait(), 3)

                    await connection.response.cancel(response_id=first)
                    response = (await receive_until(connection, "response.done"))[-1]["response"]
                    self.assertEqual((response["id"], response["status"]), (first, "cancelled"))
                    await asyncio.wait_for(cut_applied.wait(), 3)

                    release_seed.set()
                    await connection.response.create()
                    response = (await receive_until(connection, "response.done"))[-1]["response"]
                    self.assertEqual(response["status"], "completed")
                    self.assertNotEqual(response["id"], first)
                finally:
                    release_seed.set()

        self.assertEqual(context_requests, [[], [assistant, user]])
