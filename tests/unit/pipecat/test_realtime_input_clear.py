# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Realtime audio clear across the WebSocket and native Pipecat user turn."""

# ruff: noqa: D101, D102

import asyncio
import base64
import contextlib
import io
import json
import os
import unittest
import wave
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADState
from pipecat.frames.frames import (
    InputAudioRawFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator, LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.llm import NvidiaLLMService
from pipecat.services.nvidia.omni.llm import NvidiaOmniLLMService
from pipecat.turns.user_start.vad_user_turn_start_strategy import VADUserTurnStartStrategy
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from websockets.asyncio.client import connect

from nemotron_voice_agent.pipecat.examples.generic import pipeline
from nemotron_voice_agent.pipecat.examples.omni_assistant import pipeline as omni_pipeline
from nemotron_voice_agent.pipecat.runtime import server
from nemotron_voice_agent.pipecat.runtime.gateways.realtime import nvidia_streaming_llm
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import RealtimeInputClearFrame
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.observer import RealtimeLifecycleObserver
from nemotron_voice_agent.pipecat.runtime.utils import clear_service_context, set_active_services
from nemotron_voice_agent.sidecars.vllm_streaming_input.realtime import normalize_item
from tests.unit.pipecat import test_realtime_generic_e2e as gateway_fixture
from tests.unit.pipecat.test_realtime_generic_e2e import FakeSpeechToText, FakeTextToSpeech, chunk
from tests.unit.realtime_sdk import loopback_server, realtime_sdk_connection, receive_until


class SpeechAfterClear(FakeSpeechToText):
    cleared = False

    async def process_frame(self, frame, direction) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, RealtimeInputClearFrame):
            self.cleared = True
        if direction != FrameDirection.DOWNSTREAM or not isinstance(frame, InputAudioRawFrame):
            return
        await self.push_frame(VADUserStartedSpeakingFrame())
        if self.cleared:
            await self.push_frame(TranscriptionFrame(text="Second utterance", user_id="", timestamp="", finalized=True))
            await self.push_frame(VADUserStoppedSpeakingFrame())


class SpeechMissingFinal(FakeSpeechToText):
    turns = 0

    async def process_frame(self, frame, direction) -> None:
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM or not isinstance(frame, InputAudioRawFrame):
            return
        self.turns += 1
        await self.push_frame(VADUserStartedSpeakingFrame())
        if self.turns == 2:
            await self.push_frame(TranscriptionFrame(text="Second utterance", user_id="", timestamp="", finalized=True))
        await self.push_frame(VADUserStoppedSpeakingFrame())


@contextlib.asynccontextmanager
async def _streaming_model_sidecar():
    provider = FastAPI()
    committed_text = []
    system_messages = []
    answer = "The sidecar heard the second utterance."

    @provider.websocket("/v1/realtime")
    async def respond(socket: WebSocket) -> None:
        await socket.accept()
        await socket.send_json({"type": "session.created"})
        pending = ""
        last_input = ""
        responses = 0
        try:
            while True:
                event = await socket.receive_json()
                match event["type"]:
                    case "conversation.item.create":
                        item = normalize_item(event["item"])
                        if item.get("role") == "system":
                            system_messages.append("".join(part["text"] for part in item["content"]))
                    case "input_text.append":
                        pending += event["text"]
                    case "input_text.clear":
                        pending = ""
                    case "input_text.commit":
                        last_input, pending = pending, ""
                        committed_text.append(last_input)
                    case "response.create":
                        responses += 1
                        response_id = f"resp_sidecar_{responses}"
                        text = answer if last_input == "Second utterance" else "Please repeat that."
                        await socket.send_json({"type": "response.created", "response": {"id": response_id}})
                        await socket.send_json(
                            {"type": "response.output_text.delta", "response_id": response_id, "delta": text}
                        )
                        await socket.send_json(
                            {"type": "response.done", "response": {"id": response_id, "status": "completed"}}
                        )
        except WebSocketDisconnect:
            return

    async with loopback_server(provider) as port:

        def redirect(_uri, **kwargs):
            return connect(f"ws://127.0.0.1:{port}/v1/realtime", **kwargs)

        with patch.object(nvidia_streaming_llm, "connect", redirect):
            yield committed_text, system_messages, answer


class RealtimeInputClearTests(unittest.IsolatedAsyncioTestCase):
    async def test_omni_clear_discards_only_audio_that_has_not_reached_the_model(self) -> None:
        for clear_during_commit in (False, True):
            with self.subTest(clear_during_commit=clear_during_commit):
                await self._assert_omni_clear_preserves_committed_audio(clear_during_commit)

    async def _assert_omni_clear_preserves_committed_audio(self, clear_during_commit: bool) -> None:
        discarded_audio = b"\x11\x11" * 1600
        next_audio = b"\x22\x22" * 1600
        silence = bytes(320)
        buffered = asyncio.Event()
        native_starts = asyncio.Queue()
        model_input = asyncio.get_running_loop().create_future()
        release_model = asyncio.Event()
        commit_writing = asyncio.Event()
        clear_applied = asyncio.Event()
        release_commit = asyncio.Event()
        route = gateway_fixture.RealtimeClientToolsEndToEndTests()
        self.addCleanup(route.doCleanups)
        handle_input = NvidiaOmniLLMService._handle_input_audio
        start_buffering = NvidiaOmniLLMService._start_buffering_speech
        send_text = WebSocket.send_text
        on_input_cleared = RealtimeLifecycleObserver.on_input_cleared

        async def hold_commit(websocket, payload):
            if clear_during_commit and json.loads(payload)["type"] == "input_audio_buffer.committed":
                commit_writing.set()
                await release_commit.wait()
            await send_text(websocket, payload)

        async def track_clear(observer):
            await on_input_cleared(observer)
            if commit_writing.is_set():
                clear_applied.set()

        def track_input(service, frame):
            handle_input(service, frame)
            if frame.audio == discarded_audio:
                buffered.set()

        async def detect_audio(_analyzer, buffer):
            return VADState.SPEAKING if any(buffer) else VADState.QUIET

        def track_start(service):
            already_speaking = service._audio_user_speaking
            start_buffering(service)
            if not already_speaking:
                native_starts.put_nowait(None)

        async def complete(llm, _context):
            part = next(part for part in llm._active_turn_parts if part["type"] == "input_audio")
            with wave.open(io.BytesIO(base64.b64decode(part["input_audio"]["data"]))) as wav:
                model_input.set_result(wav.readframes(wav.getnframes()))
            await release_model.wait()

            async def replay():
                yield chunk({"content": "<transcript>Second utterance</transcript><response>I heard you.</response>"})
                yield chunk({}, "stop")

            return replay()

        strategies = UserTurnStrategies(
            start=[VADUserTurnStartStrategy()],
            stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0, wait_for_transcript=False)],
        )
        with (
            patch.object(SileroVADAnalyzer, "analyze_audio", detect_audio),
            patch.object(NvidiaOmniLLMService, "_handle_input_audio", track_input),
            patch.object(NvidiaOmniLLMService, "_start_buffering_speech", track_start),
            patch.object(omni_pipeline, "_build_user_turn_strategies", return_value=strategies),
            patch.object(WebSocket, "send_text", hold_commit),
            patch.object(RealtimeLifecycleObserver, "on_input_cleared", track_clear),
        ):
            async with route.connected_pipeline(
                "omni-assistant", omni_pipeline, complete, recipe="single-gpu"
            ) as connection:
                try:
                    await receive_until(connection, "session.created")
                    await connection.send(
                        {
                            "type": "session.update",
                            "session": {
                                "type": "realtime",
                                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}},
                            },
                        }
                    )
                    await receive_until(connection, "session.updated")
                    await connection.input_audio_buffer.append(audio=base64.b64encode(discarded_audio).decode())
                    first = (await receive_until(connection, "input_audio_buffer.speech_started"))[-1]
                    await asyncio.wait_for(buffered.wait(), 2)
                    await asyncio.wait_for(native_starts.get(), 2)
                    await connection.input_audio_buffer.clear()
                    discarded = await receive_until(connection, "input_audio_buffer.cleared")
                    self.assertFalse(any(event["type"] == "input_audio_buffer.committed" for event in discarded))

                    await connection.input_audio_buffer.append(audio=base64.b64encode(next_audio).decode())
                    second = (await receive_until(connection, "input_audio_buffer.speech_started"))[-1]
                    self.assertNotEqual(first["item_id"], second["item_id"])
                    await asyncio.wait_for(native_starts.get(), 2)
                    for _ in range(3):
                        await connection.input_audio_buffer.append(audio=base64.b64encode(next_audio).decode())
                    await connection.input_audio_buffer.append(audio=base64.b64encode(silence).decode())
                    if clear_during_commit:
                        await asyncio.wait_for(commit_writing.wait(), 3)
                        await connection.input_audio_buffer.clear()
                        await asyncio.wait_for(clear_applied.wait(), 3)
                        release_commit.set()
                    committed = (await receive_until(connection, "input_audio_buffer.committed"))[-1]
                    self.assertEqual(committed["item_id"], second["item_id"])
                    received = await asyncio.wait_for(model_input, 2)
                    self.assertTrue(received.startswith(next_audio * 4))
                    self.assertNotIn(discarded_audio, received)

                    if not clear_during_commit:
                        await connection.input_audio_buffer.clear()
                    cleared_after_commit = await receive_until(connection, "input_audio_buffer.cleared")
                    self.assertFalse(
                        any(
                            event["type"] == "conversation.item.input_audio_transcription.failed"
                            for event in cleared_after_commit
                        )
                    )
                    release_model.set()
                    finished = await receive_until(connection, "response.done")
                    self.assertEqual(finished[-1]["response"]["status"], "completed")
                    self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in finished))
                    self.assertEqual(
                        [
                            (event["item_id"], event["transcript"])
                            for event in finished
                            if event["type"] == "conversation.item.input_audio_transcription.completed"
                        ],
                        [(second["item_id"], "Second utterance")],
                    )
                finally:
                    release_commit.set()
                    release_model.set()

    @contextlib.asynccontextmanager
    async def streaming_session(self, stt, *, stop_timeout=None, llm_streaming=False):
        async def answer(_llm, _context):
            async def replay():
                yield chunk({"role": "assistant", "content": "I heard the second utterance."})
                yield chunk({}, "stop")

            return replay()

        self.addCleanup(set_active_services, None)
        self.addCleanup(clear_service_context)
        with contextlib.ExitStack() as patches:
            patches.enter_context(
                patch.dict(
                    os.environ,
                    {
                        "SERVICE_RECIPE": "single-gpu" if llm_streaming else "cloud",
                        "NVIDIA_API_KEY": "test-key",
                        "ENABLE_WELCOME_MESSAGE": "false",
                        "USE_SILERO_VAD_TURN_DETECTION": "true",
                    },
                )
            )
            registry = server.examples_registry
            patches.enter_context(
                patch.object(registry, "_SELECTION", registry._parse_selection("generic-assistant", registry.EXAMPLES))
            )
            patches.enter_context(patch.object(pipeline, "RealtimeBatchedNvidiaSTTService", stt))
            patches.enter_context(patch.object(pipeline, "NvidiaTTSService", FakeTextToSpeech))
            patches.enter_context(patch.object(NvidiaLLMService, "get_chat_completions", answer))
            patches.enter_context(patch.object(server, "_ensure_services_ready_for_connection", AsyncMock()))
            patches.enter_context(
                patch(
                    "nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway.resolve_realtime_tts_voice",
                    return_value=None,
                )
            )
            if stop_timeout is not None:
                build_params = pipeline.build_user_aggregator_params

                def fast_timeout(*args, **kwargs):
                    params = build_params(*args, **kwargs)
                    params.user_turn_stop_timeout = stop_timeout
                    return params

                patches.enter_context(patch.object(pipeline, "build_user_aggregator_params", fast_timeout))
            async with realtime_sdk_connection(server.create_app(realtime_only=True)) as connection:
                await receive_until(connection, "session.created")
                session = {"type": "realtime", "prompt": {"id": "generic_assistant"}}
                if llm_streaming:
                    session["nvidia"] = {"llm_id": "self-hosted:nemotron-lightning", "llm_streaming": True}
                await connection.session.update(session=session)
                await receive_until(connection, "session.updated")
                yield connection

    async def test_clear_restarts_the_vad_turn_without_committing_the_first_audio(self) -> None:
        async with self.streaming_session(SpeechAfterClear) as connection:
            sample = base64.b64encode(bytes(1920)).decode("ascii")
            await connection.input_audio_buffer.append(audio=sample)
            first_start = (await receive_until(connection, "input_audio_buffer.speech_started"))[-1]
            await connection.input_audio_buffer.clear()
            cleared = await receive_until(connection, "input_audio_buffer.cleared")
            self.assertFalse(any(event["type"] == "input_audio_buffer.committed" for event in cleared))

            await connection.input_audio_buffer.append(audio=sample)
            events = await receive_until(connection, "response.done")
            started = [event["item_id"] for event in events if event["type"] == "input_audio_buffer.speech_started"]
            committed = [event["item_id"] for event in events if event["type"] == "input_audio_buffer.committed"]
            transcripts = [
                (event["item_id"], event["transcript"])
                for event in events
                if event["type"] == "conversation.item.input_audio_transcription.completed"
            ]
            self.assertEqual(len(started), 1)
            self.assertNotEqual(started[0], first_start["item_id"])
            self.assertEqual(started, committed)
            self.assertEqual(transcripts, [(started[0], "Second utterance")])

    async def test_missing_streaming_final_keeps_next_transcript_on_its_own_item(self) -> None:
        for llm_streaming in (False, True):
            with self.subTest(llm_streaming=llm_streaming):
                await self._assert_missing_streaming_final(llm_streaming=llm_streaming)

    async def _assert_missing_streaming_final(self, *, llm_streaming: bool) -> None:
        async with contextlib.AsyncExitStack() as stack:
            sidecar = await stack.enter_async_context(_streaming_model_sidecar()) if llm_streaming else None
            connection = await stack.enter_async_context(
                self.streaming_session(SpeechMissingFinal, stop_timeout=0.1, llm_streaming=llm_streaming)
            )
            sample = base64.b64encode(bytes(1920)).decode("ascii")
            await connection.input_audio_buffer.append(audio=sample)
            committed = await receive_until(connection, "input_audio_buffer.committed")
            first_id = committed[-1]["item_id"]

            await connection.input_audio_buffer.append(audio=sample)
            events = await receive_until(connection, "conversation.item.input_audio_transcription.completed")
            [second_id] = [event["item_id"] for event in events if event["type"] == "input_audio_buffer.committed"]
            self.assertNotEqual(first_id, second_id)
            failed = [
                event["item_id"]
                for event in events
                if event["type"] == "conversation.item.input_audio_transcription.failed"
            ]
            completed = [
                (event["item_id"], event["transcript"])
                for event in events
                if event["type"] == "conversation.item.input_audio_transcription.completed"
            ]
            self.assertEqual(failed, [first_id])
            self.assertEqual(completed, [(second_id, "Second utterance")])
            if sidecar is not None:
                committed_text, system_messages, answer = sidecar
                while True:
                    events.extend(await receive_until(connection, "response.done"))
                    response = events[-1]["response"]
                    if response["status"] == "completed" and any(
                        part.get("transcript") == answer
                        for item in response["output"]
                        for part in item.get("content", [])
                    ):
                        break
                pcm = b"".join(
                    base64.b64decode(event["delta"])
                    for event in events
                    if event["type"] == "response.output_audio.delta" and event["response_id"] == response["id"]
                )
                self.assertEqual(committed_text[-1], "Second utterance")
                recovery = LLMUserAggregatorParams().empty_user_turn
                self.assertTrue(set(system_messages) & {recovery.idle_prompt, recovery.interrupted_prompt})
                self.assertTrue(any(pcm))

    async def test_clear_while_the_native_streaming_result_callback_is_pending(self) -> None:
        callback_waiting = asyncio.Event()
        release_callback = asyncio.Event()
        callback_finished = asyncio.Event()
        run_handler = LLMUserAggregator._run_handler

        async def hold_empty_callback(aggregator, event_name, handler, *args, **kwargs):
            if event_name != "on_user_turn_stopped" or args[-1].content:
                await run_handler(aggregator, event_name, handler, *args, **kwargs)
                return
            callback_waiting.set()
            await release_callback.wait()
            await run_handler(aggregator, event_name, handler, *args, **kwargs)
            callback_finished.set()

        with patch.object(LLMUserAggregator, "_run_handler", hold_empty_callback):
            async with self.streaming_session(SpeechMissingFinal, stop_timeout=0.1) as connection:
                try:
                    sample = base64.b64encode(bytes(1920)).decode("ascii")
                    await connection.input_audio_buffer.append(audio=sample)
                    committed = await receive_until(connection, "input_audio_buffer.committed")
                    first_id = committed[-1]["item_id"]
                    await asyncio.wait_for(callback_waiting.wait(), timeout=2)
                    await connection.input_audio_buffer.clear()
                    cleared = await receive_until(connection, "input_audio_buffer.cleared")
                    [failure] = [
                        event
                        for event in cleared
                        if event["type"] == "conversation.item.input_audio_transcription.failed"
                    ]
                    self.assertEqual(failure["item_id"], first_id)
                    self.assertEqual(failure["error"]["code"], "input_audio_buffer_cleared")

                    release_callback.set()
                    await asyncio.wait_for(callback_finished.wait(), timeout=2)
                    await connection.input_audio_buffer.append(audio=sample)
                    events = await receive_until(connection, "conversation.item.input_audio_transcription.completed")
                    [second_id] = [
                        event["item_id"] for event in events if event["type"] == "input_audio_buffer.committed"
                    ]
                    self.assertNotEqual(second_id, first_id)
                    self.assertEqual(events[-1]["item_id"], second_id)
                    self.assertEqual(events[-1]["transcript"], "Second utterance")
                    self.assertFalse(
                        any(event["type"] == "conversation.item.input_audio_transcription.failed" for event in events)
                    )
                finally:
                    release_callback.set()

    async def test_clear_detaches_an_in_progress_native_stop_from_the_next_turn(self) -> None:
        for from_watchdog in (True, False):
            with self.subTest(from_watchdog=from_watchdog):
                await self._assert_clear_during_native_stop(from_watchdog=from_watchdog)

    async def _assert_clear_during_native_stop(self, *, from_watchdog: bool) -> None:
        stop_task = asyncio.get_running_loop().create_future()
        release_stop = asyncio.Event()
        finish_second_turn = asyncio.Event()
        original_stopped = SpeechTimeoutUserTurnStopStrategy.handle_user_turn_stopped

        async def pause_first_stop(strategy):
            if not stop_task.done():
                stop_task.set_result(asyncio.current_task())
                await release_stop.wait()
            await original_stopped(strategy)

        class SpeechAcrossStop(FakeSpeechToText):
            turns = 0

            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if direction != FrameDirection.DOWNSTREAM or not isinstance(frame, InputAudioRawFrame):
                    return
                self.turns += 1
                await self.push_frame(VADUserStartedSpeakingFrame())
                if self.turns == 2:
                    await finish_second_turn.wait()
                    await self.push_frame(TranscriptionFrame("Second utterance", "", "", finalized=True))
                elif not from_watchdog:
                    await self.push_frame(TranscriptionFrame("First utterance", "", "", finalized=True))
                await self.push_frame(VADUserStoppedSpeakingFrame())

        with patch.object(SpeechTimeoutUserTurnStopStrategy, "handle_user_turn_stopped", pause_first_stop):
            async with self.streaming_session(SpeechAcrossStop, stop_timeout=0.1) as connection:
                try:
                    sample = base64.b64encode(bytes(1920)).decode("ascii")
                    await connection.input_audio_buffer.append(audio=sample)
                    first = await receive_until(connection, "input_audio_buffer.speech_started")
                    old_stop = await asyncio.wait_for(stop_task, timeout=2)
                    await connection.input_audio_buffer.clear()
                    await receive_until(connection, "input_audio_buffer.cleared")

                    await connection.input_audio_buffer.append(audio=sample)
                    second = await receive_until(connection, "input_audio_buffer.speech_started")
                    second_id = second[-1]["item_id"]
                    self.assertNotEqual(first[-1]["item_id"], second_id)
                    release_stop.set()
                    await asyncio.wait_for(asyncio.gather(old_stop, return_exceptions=True), timeout=2)
                    finish_second_turn.set()

                    events = second + await receive_until(
                        connection, "conversation.item.input_audio_transcription.completed"
                    )
                    commits = [event["item_id"] for event in events if event["type"] == "input_audio_buffer.committed"]
                    self.assertEqual(commits, [second_id])
                    self.assertEqual(events[-1]["item_id"], second_id)
                    self.assertEqual(events[-1]["transcript"], "Second utterance")
                    self.assertFalse(
                        any(event["type"] == "conversation.item.input_audio_transcription.failed" for event in events)
                    )
                finally:
                    release_stop.set()
                    finish_second_turn.set()
