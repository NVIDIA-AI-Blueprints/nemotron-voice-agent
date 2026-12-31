# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107

"""Exercise SDK client tools through Generic and Multilingual Realtime pipelines."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import os
import unittest
import wave
from unittest.mock import AsyncMock, patch

from openai.types.chat import ChatCompletionChunk
from openai.types.realtime import SessionUpdatedEvent
from pipecat.audio.utils import create_file_resampler
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    ErrorFrame,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator, LLMUserAggregator
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.nvidia.llm import NvidiaLLMService

from nemotron_voice_agent.core.realtime.commands import MAX_AUDIO_BYTES
from nemotron_voice_agent.pipecat.examples.generic import pipeline as generic_pipeline
from nemotron_voice_agent.pipecat.examples.multilingual import pipeline as multilingual_pipeline
from nemotron_voice_agent.pipecat.examples.omni_assistant import pipeline as omni_pipeline
from nemotron_voice_agent.pipecat.runtime import server
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.history import RealtimeAssistantAggregator
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.llm import RealtimeNvidiaLLMService
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.nvidia_streaming_llm import NvidiaStreamingLLMService
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.observer import RealtimeLifecycleObserver
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.omni import RealtimeNvidiaOmniLLMService
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.serializer import RealtimeFrameSerializer
from nemotron_voice_agent.pipecat.runtime.utils import clear_service_context, set_active_services
from tests.unit.realtime_sdk import (
    TOOL,
    TOOL_ARGUMENTS,
    TOOL_NAME,
    assert_client_message_encoding,
    assert_client_tool_round,
    assert_conversation_item_is_atomic,
    assert_text_history_seeding,
    assert_transcription_selector_validation,
    realtime_raw_connection,
    realtime_sdk_connection,
    receive_until,
)


class FakeSpeechToText(FrameProcessor):
    def __init__(self, **_kwargs) -> None:
        super().__init__()

    async def process_frame(self, frame, direction) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class ScriptedSpeechToText(FakeSpeechToText):
    async def process_frame(self, frame, direction) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, InputAudioRawFrame):
            await self.push_frame(VADUserStartedSpeakingFrame())
            await self.push_frame(
                TranscriptionFrame(text="Please include the order date.", user_id="user", timestamp="", finalized=True)
            )
            await self.push_frame(VADUserStoppedSpeakingFrame())


class FakeTextToSpeech(FrameProcessor):
    def __init__(self, **_kwargs) -> None:
        super().__init__()
        self._speaking = False

    async def process_frame(self, frame, direction) -> None:
        await super().process_frame(frame, direction)
        if (
            direction == FrameDirection.DOWNSTREAM
            and isinstance(frame, LLMTextFrame)
            and any(char.isalnum() for char in frame.text)
        ):
            self._speaking = True
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, LLMFullResponseEndFrame) and self._speaking:
            self._speaking = False
            context_id = f"speech-{frame.id}"
            await self.push_frame(TTSStartedFrame(context_id=context_id))
            await self.push_frame(
                TTSAudioRawFrame(audio=b"\x00\x08" * 2205, sample_rate=22050, num_channels=1, context_id=context_id)
            )
            await self.push_frame(TTSStoppedFrame(context_id=context_id))
        await self.push_frame(frame, direction)


def chunk(delta: dict, finish_reason: str | None = None) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "scripted",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
    )


def tool_chunk(index: int, name: str, arguments: dict) -> ChatCompletionChunk:
    return chunk(
        {
            "tool_calls": [
                {
                    "index": index,
                    "id": f"call-{index}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ]
        }
    )


class RealtimeClientToolsEndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def test_utf8_json_and_malformed_bytes_before_and_after_handoff(self) -> None:
        async with self.connected_pipeline(
            "generic-assistant", generic_pipeline, AsyncMock(), connection_factory=realtime_raw_connection
        ) as connection:
            await assert_client_message_encoding(connection)

    async def test_conversation_item_rejects_unsupported_placement_and_parts(self) -> None:
        async with self.connected_pipeline("generic-assistant", generic_pipeline, AsyncMock()) as connection:
            await assert_conversation_item_is_atomic(connection)

    async def test_conversation_item_seeds_assistant_text(self) -> None:
        requests = []

        async def complete(_service, context):
            requests.append([message for message in context.get_messages() if message["role"] != "system"])

            async def reply():
                yield chunk({"content": "Blue was your choice."})
                yield chunk({}, "stop")

            return reply()

        async with self.connected_pipeline("generic-assistant", generic_pipeline, complete) as connection:
            history = await assert_text_history_seeding(connection)
        self.assertEqual(requests, [history])

    async def test_omni_seeds_two_independent_audio_items_without_live_ingress(self) -> None:
        requests = []
        live_ingress = []
        omni_process_frame = RealtimeNvidiaOmniLLMService.process_frame

        async def inspect_ingress(service, frame, direction):
            if isinstance(frame, InputAudioRawFrame):
                live_ingress.append(frame)
            await omni_process_frame(service, frame, direction)

        async def complete(service, context):
            params = await service.get_llm_adapter().get_llm_invocation_params(context, convert_developer_to_user=False)
            requests.append([message for message in params["messages"] if message["role"] != "system"])

            async def reply():
                yield chunk({"content": "I heard both clips."})
                yield chunk({}, "stop")

            return reply()

        clips = (b"\x00\x10\x00\x08" * 240, b"\x00\xf0\x00\xf8" * 240)
        async with contextlib.AsyncExitStack() as stack:
            stack.enter_context(patch.object(RealtimeNvidiaOmniLLMService, "process_frame", inspect_ingress))
            connection = await stack.enter_async_context(
                self.connected_pipeline("omni-assistant", omni_pipeline, complete)
            )
            await receive_until(connection, "session.created")
            await connection.session.update(
                session={"type": "realtime", "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}}}}
            )
            await receive_until(connection, "session.updated")

            async def create_item(item_id, role, content, **kwargs):
                await connection.conversation.item.create(
                    item={"id": item_id, "type": "message", "role": role, "content": content}, **kwargs
                )

            oversized = base64.b64encode(b"\x00" * (MAX_AUDIO_BYTES + 2)).decode()
            invalid_parts = (
                ([{"type": "input_audio", "audio": "%%%"}], "invalid_audio", "item.content[0].audio"),
                ([{"type": "input_audio", "audio": "AA=="}], "invalid_audio", "item.content[0].audio"),
                ([{"type": "input_audio", "audio": oversized}], "input_buffer_overflow", "item.content[0].audio"),
                (
                    [
                        {"type": "input_text", "text": "Leave out this prefix."},
                        {"type": "input_audio", "audio": "AAA="},
                    ],
                    "invalid_item",
                    "item.content",
                ),
            )
            for index, (parts, code, param) in enumerate(invalid_parts):
                event_id = f"malformed-history-{index}"
                await create_item("history-audio-0", "user", parts, event_id=event_id)
                [rejected] = await receive_until(connection, "error")
                error = rejected["error"]
                self.assertEqual((error["code"], error["event_id"], error["param"]), (code, event_id, param))
            for index, pcm in enumerate(clips):
                item_id = f"history-audio-{index}"
                content = {
                    "type": "input_audio",
                    "audio": base64.b64encode(pcm).decode(),
                    "transcript": f"Clip {index}",
                }
                await create_item(item_id, "user", [content])
                events = await receive_until(connection, "conversation.item.done")
                self.assertEqual(
                    [event["type"] for event in events], ["conversation.item.added", "conversation.item.done"]
                )
                self.assertEqual(events[-1]["item"]["id"], item_id)
                self.assertEqual(
                    events[-1]["item"]["content"], [{"type": "input_audio", "transcript": f"Clip {index}"}]
                )
                if index == 0:
                    assistant = [{"type": "output_text", "text": "That was the first clip."}]
                    await create_item("history-assistant", "assistant", assistant)
                    events = await receive_until(connection, "conversation.item.done")
                    self.assertEqual(events[-1]["item"]["content"], assistant)
            self.assertEqual(requests, [])
            self.assertEqual(live_ingress, [])

            await connection.response.create()
            events = await receive_until(connection, "response.done")
            self.assertEqual(events[-1]["response"]["status"], "completed")
            self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))

        self.assertEqual(len(requests), 1)
        first, assistant, second = requests[0]
        self.assertEqual(assistant, {"role": "assistant", "content": "That was the first clip."})
        for message, clip in zip((first, second), clips, strict=True):
            self.assertEqual(message["role"], "user")
            [part] = message["content"]
            self.assertEqual(part["type"], "audio_url")
            prefix, encoded = part["audio_url"]["url"].split(",", 1)
            self.assertEqual(prefix, "data:audio/wav;base64")
            with wave.open(io.BytesIO(base64.b64decode(encoded))) as wav:
                self.assertEqual(
                    (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()), (16000, 1, 2, 320)
                )
                self.assertEqual(wav.readframes(320), await create_file_resampler().resample(clip, 24000, 16000))
        self.assertEqual(live_ingress, [])

    async def test_transcription_selector_validation_before_and_after_setup(self) -> None:
        async with self.connected_pipeline("generic-assistant", generic_pipeline, AsyncMock()) as connection:
            await assert_transcription_selector_validation(connection)

    async def test_pcm_aliases_acknowledge_canonical_formats_and_preserve_rates(self) -> None:
        async with self.connected_pipeline("generic-assistant", generic_pipeline, AsyncMock()) as connection:
            await receive_until(connection, "session.created")

            async def update(session):
                await connection.send({"type": "session.update", "session": session})
                return (await receive_until(connection, "session.updated", raw=True))[-1]

            initial = await update({"input_audio_format": "pcm16", "output_audio_format": "pcm16"})
            SessionUpdatedEvent.model_validate(initial)
            audio = initial["session"]["audio"]
            self.assertEqual(audio["input"]["format"], {"type": "audio/pcm", "rate": 24000})
            self.assertEqual(audio["output"]["format"], {"type": "audio/pcm", "rate": 24000})

            negotiated = await update(
                {
                    "audio": {
                        "input": {"format": {"type": "pcm16", "rate": 16000}},
                        "output": {"format": {"type": "pcm16", "rate": 48000}},
                    }
                }
            )
            format_only = await update({"audio": {"input": {"format": "pcm16"}}, "output_audio_format": "pcm16"})
            for updated in (negotiated, format_only):
                audio = updated["session"]["audio"]
                self.assertEqual(audio["input"]["format"], {"type": "audio/pcm", "rate": 16000})
                self.assertEqual(audio["output"]["format"], {"type": "audio/pcm", "rate": 48000})

            standard = {"type": "pcm16", "rate": 24000}
            final = await update({"audio": {"input": {"format": standard}, "output": {"format": standard}}})
            SessionUpdatedEvent.model_validate(final)

    async def test_active_response_rejects_pcm_rate_changes_and_allows_idle_renegotiation(self) -> None:
        """Keep the active response's wire rate fixed until it settles."""
        release = asyncio.Event()
        default = {"type": "audio/pcm", "rate": 24000}
        requested = {"type": "audio/pcm", "rate": 16000}

        async def complete(_llm, _context):
            async def replay():
                yield chunk({"content": "The open response keeps its audio rate."})
                await release.wait()
                yield chunk({}, "stop")

            return replay()

        async with self.connected_pipeline("generic-assistant", generic_pipeline, complete) as connection:
            try:
                await receive_until(connection, "session.created")
                await connection.session.update(session={"type": "realtime"})
                await receive_until(connection, "session.updated")
                await connection.response.create()
                response = (await receive_until(connection, "response.created"))[-1]["response"]
                for side in ("input", "output"):
                    await connection.send(
                        {
                            "type": "session.update",
                            "event_id": f"change-{side}",
                            "session": {"audio": {side: {"format": requested}}},
                        }
                    )
                    error = (await receive_until(connection, "error", raw=True))[-1]["error"]
                    self.assertEqual(
                        (error["code"], error["event_id"], error["param"]),
                        ("invalid_session", f"change-{side}", f"session.audio.{side}.format.rate"),
                    )

                echo = {"audio": {side: {"format": "pcm16"} for side in ("input", "output")}}
                await connection.send({"type": "session.update", "session": echo})
                updated = (await receive_until(connection, "session.updated", raw=True))[-1]["session"]
                self.assertEqual(updated["audio"]["input"]["format"], default)
                self.assertEqual(updated["audio"]["output"]["format"], default)

                release.set()
                events = await receive_until(connection, "response.done")
                self.assertEqual(events[-1]["response"]["id"], response["id"])
                self.assertEqual(events[-1]["response"]["status"], "completed")
                self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))

                rates = {"audio": {side: {"format": requested} for side in ("input", "output")}}
                await connection.send({"type": "session.update", "session": rates})
                updated = (await receive_until(connection, "session.updated", raw=True))[-1]["session"]
                self.assertEqual(updated["audio"]["input"]["format"], requested)
                self.assertEqual(updated["audio"]["output"]["format"], requested)
            finally:
                release.set()

    async def test_pcm_rate_change_rechecks_after_voice_lookup_before_publishing(self) -> None:
        """An automatic response can start while the voice catalog is being read."""
        lookup_started = asyncio.Event()
        release = asyncio.Event()
        original_view = {
            "voice": "Current voice",
            "audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "Current voice"}},
        }
        serializer = RealtimeFrameSerializer(
            session_view=original_view, runtime_config={"tts_voice_id": "Current voice"}
        )
        emit = AsyncMock()
        serializer.set_emit(emit)

        async def lookup(*_args, **_kwargs):
            lookup_started.set()
            await release.wait()
            return "Resolved voice"

        update = {
            "type": "session.update",
            "event_id": "change-voice-and-rate",
            "session": {"audio": {"output": {"voice": "New voice", "format": {"type": "audio/pcm", "rate": 16000}}}},
        }
        with patch("nemotron_voice_agent.pipecat.runtime.gateways.realtime.serializer.asyncio.to_thread", lookup):
            pending = asyncio.create_task(serializer.deserialize(json.dumps(update)))
            try:
                await asyncio.wait_for(lookup_started.wait(), 1)
                serializer.conversation.begin_response()
            finally:
                release.set()
            self.assertIsNone(await asyncio.wait_for(pending, 1))
        self.assertEqual(serializer._session_view, original_view)
        self.assertEqual(serializer._runtime_config["tts_voice_id"], "Current voice")
        emit.assert_awaited_once()
        error = emit.await_args.args[0]["error"]
        self.assertEqual(
            (error["code"], error["event_id"], error["param"]),
            ("invalid_session", "change-voice-and-rate", "session.audio.output.format.rate"),
        )

    async def test_generic_mixed_tool_response_waits_for_client_continuation(self) -> None:
        await self.run_client_tool_round("generic-assistant", generic_pipeline)

    async def test_multilingual_tool_result_survives_reminded_request_context(self) -> None:
        await self.run_client_tool_round("multilingual-assistant", multilingual_pipeline)

    async def test_vad_preserves_the_transcript_without_using_pending_client_output(self) -> None:
        await self.run_client_tool_round("generic-assistant", generic_pipeline, voice_while_pending=True)

    async def test_cancelled_provider_tool_cannot_publish_on_the_following_response(self) -> None:
        await self.run_client_tool_round("generic-assistant", generic_pipeline, cancel_before_publication=True)

    async def test_cancelling_the_response_preserves_an_acknowledged_client_tool_result(self) -> None:
        published, release_observer = asyncio.Event(), asyncio.Event()
        publish_call = RealtimeLifecycleObserver._emit_client_function_call
        requests: list[list[dict]] = []
        result = ' {"status": "shipped", "recipient": "雪"}\n'

        async def hold_after_publication(observer, **kwargs):
            await publish_call(observer, **kwargs)
            published.set()
            await release_observer.wait()

        async def get_completions(llm, context):
            params = await llm.get_llm_adapter().get_llm_invocation_params(
                context, system_instruction=llm._settings.system_instruction, convert_developer_to_user=False
            )
            requests.append(llm.build_chat_completion_params(params)["messages"])
            first = len(requests) == 1

            async def replay():
                if first:
                    yield tool_chunk(0, TOOL_NAME, TOOL_ARGUMENTS)
                    yield chunk({}, "tool_calls")
                else:
                    yield chunk({"role": "assistant", "content": "Your order shipped."})
                    yield chunk({}, "stop")

            return replay()

        with patch.object(RealtimeLifecycleObserver, "_emit_client_function_call", hold_after_publication):
            async with self.connected_pipeline("generic-assistant", generic_pipeline, get_completions) as connection:
                try:
                    await receive_until(connection, "session.created")
                    await connection.session.update(session={"type": "realtime", "tools": [TOOL]})
                    await receive_until(connection, "session.updated")
                    await connection.response.create()
                    first_id = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                    call = (await receive_until(connection, "response.function_call_arguments.done"))[-1]
                    self.assertEqual(call["response_id"], first_id)
                    await receive_until(connection, "conversation.item.done")
                    await asyncio.wait_for(published.wait(), timeout=3)

                    output = {"type": "function_call_output", "call_id": call["call_id"], "output": result}
                    await connection.conversation.item.create(item={**output, "id": "item_accepted_result"})
                    receipt = (await receive_until(connection, "conversation.item.done"))[-1]["item"]
                    self.assertEqual(
                        (receipt["id"], receipt["call_id"], receipt["output"]),
                        ("item_accepted_result", call["call_id"], result),
                    )

                    await connection.response.cancel(response_id=first_id)
                    cancelled = (await receive_until(connection, "response.done"))[-1]["response"]
                    self.assertEqual((cancelled["id"], cancelled["status"]), (first_id, "cancelled"))
                    release_observer.set()
                    await connection.conversation.item.create(item={**output, "id": "item_duplicate_result"})
                    duplicate = (await receive_until(connection, "error"))[-1]["error"]

                    await connection.response.create()
                    next_response = (await receive_until(connection, "response.done"))[-1]["response"]
                    self.assertEqual(next_response["status"], "completed")
                    self.assertNotEqual(next_response["id"], first_id)
                finally:
                    release_observer.set()

        self.assertEqual(len(requests), 2)
        outputs = [message["content"] for message in requests[1] if message.get("tool_call_id") == call["call_id"]]
        self.assertEqual(outputs, [result])
        self.assertEqual(duplicate["code"], "duplicate_call_output")

    async def test_cancelling_before_model_entry_drops_only_the_cancelled_run(self) -> None:
        for example, pipeline, streaming in (
            ("generic-assistant", generic_pipeline, False),
            ("generic-assistant", generic_pipeline, True),
            ("multilingual-assistant", multilingual_pipeline, False),
            ("omni-assistant", omni_pipeline, False),
        ):
            with self.subTest(example=example, streaming=streaming):
                await self.assert_queued_run_cancelled(example, pipeline, streaming=streaming)

    async def test_omni_cancelling_at_its_turn_queue_drops_only_the_cancelled_run(self) -> None:
        await self.assert_queued_run_cancelled("omni-assistant", omni_pipeline, streaming=False, hold_omni_queue=True)

    async def test_delayed_emotion_filtered_text_keeps_its_cancelled_response(self) -> None:
        queued = asyncio.Event()
        release_old = asyncio.Event()
        handled_old = asyncio.Event()
        replacement_entered = asyncio.Event()
        release_replacement = asyncio.Event()
        handle_frame = RealtimeLifecycleObserver._handle_frame
        calls = 0

        async def observe(observer, frame):
            if isinstance(frame, LLMTextFrame) and frame.text == "Discarded speech. ":
                queued.set()
                await release_old.wait()
                await handle_frame(observer, frame)
                handled_old.set()
            else:
                await handle_frame(observer, frame)

        async def complete(_llm, _context):
            nonlocal calls
            calls += 1
            first = calls == 1

            async def replay():
                if first:
                    yield chunk({"content": "Discarded speech. [Voice emotion: happy]"})
                    await asyncio.Future()
                else:
                    replacement_entered.set()
                    await release_replacement.wait()
                    yield chunk({"content": "The new response."})
                    yield chunk({}, "stop")

            return replay()

        async with self.connected_pipeline(
            "generic-assistant", generic_pipeline, complete, frame_observer=observe, recipe="single-gpu"
        ) as connection:
            try:
                await receive_until(connection, "session.created")
                await connection.session.update(
                    session={
                        "type": "realtime",
                        "nvidia": {
                            "llm_id": "self-hosted:nemotron-lightning",
                            "audio_turn_detection": True,
                            "audio_decisions_id": "self-hosted:dialog-dcn-1",
                        },
                    }
                )
                await receive_until(connection, "session.updated")
                await connection.response.create()
                [*_, created] = await receive_until(connection, "response.created")
                original = created["response"]["id"]
                await asyncio.wait_for(queued.wait(), 3)
                await connection.response.cancel(response_id=original)
                cancelled = (await receive_until(connection, "response.done"))[-1]["response"]
                self.assertEqual((cancelled["id"], cancelled["status"]), (original, "cancelled"))

                await connection.response.create()
                [*_, created] = await receive_until(connection, "response.created")
                replacement = created["response"]["id"]
                self.assertNotEqual(replacement, original)
                await asyncio.wait_for(replacement_entered.wait(), 3)
                release_old.set()
                await asyncio.wait_for(handled_old.wait(), 3)
                release_replacement.set()
                events = await receive_until(connection, "response.done")
                response = events[-1]["response"]
                self.assertEqual((response["id"], response["status"]), (replacement, "completed"))
                self.assertEqual(response["output"][0]["content"][0]["transcript"], "The new response.")
                self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))
            finally:
                release_old.set()
                release_replacement.set()

    async def test_queued_server_tool_result_cannot_restart_a_cancelled_response(self) -> None:
        for cancel, deferred in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(cancel=cancel, deferred=deferred):
                await self.assert_server_tool_result_ownership(cancel=cancel, deferred=deferred)

    async def assert_server_tool_result_ownership(self, *, cancel: bool, deferred: bool) -> None:
        result_queued = asyncio.Event()
        resume_result = asyncio.Event()
        result_settled = asyncio.Event()
        resume_interrupt = asyncio.Event()
        continuation_processed = asyncio.Event()
        requests = []
        continuation_owners = []
        pause_after_tool_admission = cancel and deferred
        assistant_type = LLMAssistantAggregator if pause_after_tool_admission else RealtimeAssistantAggregator
        handle_result = assistant_type._handle_function_call_result
        process_model_frame = RealtimeNvidiaLLMService.process_frame
        cancel_response = RealtimeFrameSerializer._emit_cancelled_response

        async def hold_result(aggregator, frame):
            if frame.function_name != "calculate_bmi":
                await handle_result(aggregator, frame)
                return
            result_queued.set()
            await resume_result.wait()
            if deferred:
                aggregator._bot_speaking = True
            await handle_result(aggregator, frame)
            if deferred:
                self.assertTrue(aggregator._push_context_on_bot_stopped_speaking)
                await aggregator.queue_frame(BotStoppedSpeakingFrame())
            result_settled.set()

        async def hold_interrupt(serializer):
            finished = await cancel_response(serializer)
            await resume_interrupt.wait()
            return finished

        async def observe_model(llm, frame, direction):
            await process_model_frame(llm, frame, direction)
            if direction == FrameDirection.UPSTREAM and isinstance(frame, LLMContextFrame):
                continuation_owners.append(frame.metadata.get(REALTIME_RESPONSE_OWNER))
                continuation_processed.set()

        async def provider(_llm, context):
            requests.append(context.get_messages().copy())

            async def reply():
                if len(requests) == 1:
                    yield tool_chunk(0, "calculate_bmi", {"weight_kg": 70, "height_m": 1.75})
                    yield chunk({}, "tool_calls")
                else:
                    yield chunk({"content": "The model received the tool result."})
                    yield chunk({}, "stop")

            return reply()

        with (
            patch.object(assistant_type, "_handle_function_call_result", hold_result),
            patch.object(RealtimeFrameSerializer, "_emit_cancelled_response", hold_interrupt),
            patch.object(RealtimeNvidiaLLMService, "process_frame", observe_model),
        ):
            async with self.connected_pipeline("generic-assistant", generic_pipeline, provider) as connection:
                try:
                    await receive_until(connection, "session.created")
                    await connection.session.update(session={"type": "realtime", "prompt": {"id": "generic_assistant"}})
                    await receive_until(connection, "session.updated")
                    await connection.conversation.item.create(
                        item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "My BMI?"}]}
                    )
                    await connection.response.create()
                    response_id = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                    await asyncio.wait_for(result_queued.wait(), timeout=5)
                    if cancel:
                        await connection.response.cancel(response_id=response_id)
                        terminal = (await receive_until(connection, "response.done"))[-1]["response"]
                        self.assertEqual((terminal["id"], terminal["status"]), (response_id, "cancelled"))
                    resume_result.set()

                    if cancel:
                        await asyncio.wait_for(result_settled.wait(), timeout=5)
                        if pause_after_tool_admission:
                            await asyncio.wait_for(continuation_processed.wait(), timeout=5)
                            self.assertEqual(continuation_owners, [response_id])
                        self.assertEqual(len(requests), 1)
                        resume_interrupt.set()
                        await connection.response.create()
                        next_id = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                        self.assertNotEqual(next_id, response_id)
                        response_id = next_id
                    else:
                        await asyncio.wait_for(continuation_processed.wait(), timeout=5)
                        self.assertEqual(continuation_owners, [response_id])
                    events = await receive_until(connection, "response.done")
                    terminal = events[-1]["response"]
                    self.assertEqual((terminal["id"], terminal["status"]), (response_id, "completed"))
                    self.assertFalse(any(event["type"] == "response.created" for event in events))
                    self.assertEqual(len(requests), 2)
                    self.assertTrue(any(message.get("role") == "tool" for message in requests[-1]))
                    if cancel and not pause_after_tool_admission:
                        self.assertEqual(continuation_owners, [])
                finally:
                    resume_result.set()
                    resume_interrupt.set()

    async def assert_queued_run_cancelled(
        self, example: str, pipeline, *, streaming: bool, hold_omni_queue=False
    ) -> None:
        run_started = asyncio.Event()
        release_run = asyncio.Event()
        old_context_processed = asyncio.Event()
        release_interruption = asyncio.Event()
        requests = []
        handle_run = LLMUserAggregator._handle_llm_run
        model_service = RealtimeNvidiaLLMService
        if streaming:
            model_service = NvidiaStreamingLLMService
        elif pipeline is omni_pipeline:
            model_service = RealtimeNvidiaOmniLLMService
        process_model_frame = model_service.process_frame
        run_requested_turn = RealtimeNvidiaOmniLLMService._run_requested_turn
        finish_cancellation = RealtimeFrameSerializer._emit_cancelled_response

        async def hold_first_run(aggregator, frame):
            if not hold_omni_queue and not run_started.is_set():
                run_started.set()
                await release_run.wait()
            await handle_run(aggregator, frame)

        async def observe_model(llm, frame, direction):
            await process_model_frame(llm, frame, direction)
            if not hold_omni_queue and isinstance(frame, LLMContextFrame):
                old_context_processed.set()

        async def hold_queued_omni_turn(llm, context, response_id):
            first_queued = hold_omni_queue and not run_started.is_set()
            if first_queued:
                run_started.set()
                await release_run.wait()
            await run_requested_turn(llm, context, response_id)
            if first_queued:
                old_context_processed.set()

        async def delay_native_interruption(serializer):
            finished = await finish_cancellation(serializer)
            await release_interruption.wait()
            return finished

        async def get_completions(_llm, context):
            requests.append(context)

            async def replay():
                yield chunk({"content": "The new turn worked."})
                yield chunk({}, "stop")

            return replay()

        with (
            patch.object(LLMUserAggregator, "_handle_llm_run", hold_first_run),
            patch.object(model_service, "process_frame", observe_model),
            patch.object(NvidiaStreamingLLMService, "get_chat_completions", get_completions),
            patch.object(RealtimeNvidiaOmniLLMService, "_run_requested_turn", hold_queued_omni_turn),
            patch.object(RealtimeFrameSerializer, "_emit_cancelled_response", delay_native_interruption),
        ):
            async with self.connected_pipeline(
                example,
                pipeline,
                get_completions,
                recipe="single-gpu" if streaming or pipeline is omni_pipeline else "cloud",
            ) as connection:
                try:
                    await receive_until(connection, "session.created")
                    session = {"type": "realtime"}
                    if streaming:
                        session["nvidia"] = {"llm_id": "self-hosted:nemotron-lightning", "llm_streaming": True}
                    elif pipeline is omni_pipeline:
                        session["nvidia"] = {"pipeline_mode": example}
                    await connection.session.update(session=session)
                    await receive_until(connection, "session.updated")
                    if pipeline is omni_pipeline:
                        await connection.conversation.item.create(
                            item={
                                "type": "message",
                                "role": "user",
                                "content": [{"type": "input_text", "text": "Answer this after the cancellation."}],
                            }
                        )
                        await receive_until(connection, "conversation.item.done")
                    await connection.response.create()
                    first = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                    await asyncio.wait_for(run_started.wait(), timeout=3)
                    await connection.response.cancel(response_id=first)
                    cancelled = (await receive_until(connection, "response.done"))[-1]["response"]
                    self.assertEqual((cancelled["id"], cancelled["status"]), (first, "cancelled"))

                    release_run.set()
                    await asyncio.wait_for(old_context_processed.wait(), timeout=3)
                    self.assertEqual(requests, [])
                    release_interruption.set()

                    await connection.response.create()
                    new = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                    self.assertNotEqual(new, first)
                    done = (await receive_until(connection, "response.done"))[-1]["response"]
                    self.assertEqual((done["id"], done["status"]), (new, "completed"))
                    self.assertEqual(len(requests), 1)
                finally:
                    release_run.set()
                    release_interruption.set()

    async def test_empty_provider_and_tool_cutoffs_have_distinct_sdk_terminal_outcomes(self) -> None:
        cases = [
            ([chunk({}, "stop")], [], "failed", "empty_llm_response", False),
            ([chunk({"content": "..."}), chunk({}, "stop")], [], "failed", "empty_llm_response", False),
            (
                [
                    chunk({"content": "Let me check."}),
                    tool_chunk(0, TOOL_NAME, TOOL_ARGUMENTS),
                    chunk({}, "length"),
                ],
                [TOOL],
                "incomplete",
                "max_output_tokens",
                True,
            ),
            (
                [tool_chunk(0, TOOL_NAME, TOOL_ARGUMENTS), chunk({}, "content_filter")],
                [TOOL],
                "incomplete",
                "content_filter",
                False,
            ),
        ]
        for packets, tools, status, detail, audio_expected in cases:
            with self.subTest(status=status, detail=detail):

                async def get_completions(_llm, _context, packets=packets):
                    async def replay():
                        for packet in packets:
                            yield packet

                    return replay()

                async with self.connected_pipeline(
                    "generic-assistant", generic_pipeline, get_completions
                ) as connection:
                    await receive_until(connection, "session.created")
                    await connection.session.update(session={"type": "realtime", "tools": tools})
                    await receive_until(connection, "session.updated")
                    await connection.response.create()
                    events = await receive_until(connection, "response.done")
                    terminal = events[-1]["response"]
                    self.assertEqual(terminal["status"], status)
                    details = terminal.get("status_details") or {}
                    if status == "failed":
                        self.assertEqual(details["error"]["code"], detail)
                    elif status == "incomplete":
                        self.assertEqual(details["reason"], detail)
                    self.assertFalse(any(item["type"] == "function_call" for item in terminal["output"]))
                    self.assertFalse(any(event["type"].startswith("response.function_call") for event in events))
                    pcm = b"".join(
                        base64.b64decode(event["delta"])
                        for event in events
                        if event["type"] == "response.output_audio.delta"
                    )
                    self.assertEqual(any(pcm), audio_expected)

    async def test_native_models_fail_empty_audio_replies_and_keep_speech(self) -> None:
        """The Streaming Input and Omni adapters use the same no-audio terminal outcome."""
        for example, pipeline, model, selection in (
            (
                "generic-assistant",
                generic_pipeline,
                NvidiaStreamingLLMService,
                {"llm_id": "self-hosted:nemotron-lightning", "llm_streaming": True},
            ),
            ("omni-assistant", omni_pipeline, RealtimeNvidiaOmniLLMService, {"pipeline_mode": "omni-assistant"}),
        ):
            with self.subTest(example=example):
                await self._check_native_empty_output(example, pipeline, model, selection)

    async def _check_native_empty_output(self, example, pipeline, model, selection) -> None:
        empty_replies = ((), (" \n", "  "), ("…", "!?!"))
        responses = iter((*empty_replies, ("...", "The next turn works.")))
        models = []

        async def complete(llm, _context):
            models.append(type(llm))
            parts = next(responses)

            async def stream():
                for part in parts:
                    yield chunk({"content": part})
                yield chunk({}, "stop")

            return stream()

        with patch.object(NvidiaStreamingLLMService, "get_chat_completions", complete):
            async with self.connected_pipeline(example, pipeline, complete, recipe="single-gpu") as connection:
                await receive_until(connection, "session.created")
                await connection.session.update(session={"type": "realtime", "nvidia": selection})
                await receive_until(connection, "session.updated")
                await connection.conversation.item.create(
                    item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Answer me."}]}
                )
                await receive_until(connection, "conversation.item.done")
                for parts in empty_replies:
                    with self.subTest(parts=parts):
                        await connection.response.create()
                        events = await receive_until(connection, "response.done")
                        terminal = events[-1]["response"]
                        self.assertEqual(terminal["status"], "failed")
                        self.assertEqual(terminal["status_details"]["error"]["code"], "empty_llm_response")
                        self.assertEqual(terminal["output"], [])
                        self.assertFalse(any(event["type"] == "response.output_audio.delta" for event in events))

                await connection.response.create()
                events = await receive_until(connection, "response.done")
                self.assertEqual(events[-1]["response"]["status"], "completed")
                self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))
        self.assertEqual(models, [model] * (len(empty_replies) + 1))

    async def test_streaming_catalog_error_and_provider_error_settle_independently(self) -> None:
        """A Streaming Input tool fault can recover, while an actual inference failure still fails."""
        tool_error = asyncio.Event()
        native_push_frame = NvidiaStreamingLLMService.push_frame
        first_model_end = True
        valid_tool = tool_chunk(0, "calculate_bmi", {"weight_kg": 70, "height_m": 1.75})
        valid_tool.choices[0].delta.tool_calls[0].id = "call-valid-bmi"
        responses = iter(
            (
                [tool_chunk(0, "calculate_bmi", {"weight_kg": 70, "height_m": 1e-200}), chunk({}, "tool_calls")],
                [chunk({"content": "That height is too small."}), chunk({}, "stop")],
                [valid_tool, chunk({}, "tool_calls")],
                None,
                [chunk({"content": "A later reply works."}), chunk({}, "stop")],
            )
        )

        async def push_frame(llm, frame, direction=FrameDirection.DOWNSTREAM):
            nonlocal first_model_end
            if first_model_end and isinstance(frame, LLMFullResponseEndFrame):
                first_model_end = False
                await asyncio.wait_for(tool_error.wait(), 2)
            await native_push_frame(llm, frame, direction)
            if isinstance(frame, ErrorFrame) and isinstance(frame.exception, ZeroDivisionError):
                tool_error.set()

        async def complete(_llm, _context):
            packets = next(responses)
            if packets is None:
                raise RuntimeError("The upstream Realtime response failed.")

            async def stream():
                for packet in packets:
                    yield packet

            return stream()

        session = {
            "type": "realtime",
            "prompt": {"id": "generic_assistant"},
            "nvidia": {"llm_id": "self-hosted:nemotron-lightning", "llm_streaming": True},
        }
        with (
            patch.object(NvidiaStreamingLLMService, "get_chat_completions", complete),
            patch.object(NvidiaStreamingLLMService, "push_frame", push_frame),
        ):
            async with self.connected_pipeline(
                "generic-assistant", generic_pipeline, complete, recipe="single-gpu"
            ) as connection:
                await receive_until(connection, "session.created")
                await connection.session.update(session=session)
                await receive_until(connection, "session.updated")
                await connection.conversation.item.create(
                    item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "My BMI?"}]}
                )
                await receive_until(connection, "conversation.item.done")
                for status, audio_expected in (("completed", True), ("failed", False)):
                    with self.subTest(status=status):
                        await connection.response.create()
                        events = await receive_until(connection, "error")
                        self.assertEqual(events[-1]["error"]["code"], "pipeline_error")
                        events.extend(await receive_until(connection, "response.done"))
                        self.assertEqual(events[-1]["response"]["status"], status)
                        self.assertEqual(
                            any(event["type"] == "response.output_audio.delta" for event in events), audio_expected
                        )
                self.assertTrue(tool_error.is_set())
                await connection.response.create()
                events = await receive_until(connection, "response.done")
                self.assertEqual(events[-1]["response"]["status"], "completed")
                self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))

    async def run_client_tool_round(
        self, example: str, pipeline, *, voice_while_pending: bool = False, cancel_before_publication: bool = False
    ) -> None:
        multilingual = pipeline is multilingual_pipeline
        requests: list[list[dict]] = []
        calls = [tool_chunk(0, TOOL_NAME, TOOL_ARGUMENTS)]
        if not multilingual and not cancel_before_publication:
            calls.append(tool_chunk(1, "calculate_bmi", {"weight_kg": 70, "height_m": 1.75}))
        provider_calls = [
            call.model_dump(exclude_unset=True) for packet in calls for call in packet.choices[0].delta.tool_calls
        ]
        reply = "Die Bestellung wurde versandt." if multilingual else "Your order shipped."
        scripted = [
            [chunk({"tool_calls": provider_calls}), chunk({}, "tool_calls")],
            [chunk({"role": "assistant", "content": reply}), chunk({}, "stop")],
        ]
        observing_function = asyncio.Event()
        release_observer = asyncio.Event()
        provider_continued = asyncio.Event()
        handle_frame = RealtimeLifecycleObserver._handle_frame

        async def delay_tool_observer(observer, frame):
            if isinstance(frame, FunctionCallsStartedFrame):
                observing_function.set()
                await release_observer.wait()
            await handle_frame(observer, frame)

        async def get_completions(llm, context):
            params = await llm.get_llm_adapter().get_llm_invocation_params(
                context, system_instruction=llm._settings.system_instruction, convert_developer_to_user=False
            )
            requests.append(llm.build_chat_completion_params(params)["messages"])
            if len(requests) == 2:
                provider_continued.set()
            turn = scripted.pop(0)

            async def replay():
                for item in turn:
                    yield item

            return replay()

        async def speak_with_tool_pending(connection):
            await connection.input_audio_buffer.append(audio=base64.b64encode(b"\x04\x00" * 960).decode("ascii"))
            events = await receive_until(connection, "error")
            self.assertEqual(events[-1]["error"]["code"], "tool_output_pending")
            self.assertNotIn("event_id", events[-1]["error"])
            self.assertFalse(any(event["type"] == "response.created" for event in events))
            return events

        async def cancel_unpublished_call(connection):
            try:
                await receive_until(connection, "session.created")
                await connection.session.update(session={"type": "realtime", "tools": [TOOL]})
                await receive_until(connection, "session.updated")
                await connection.conversation.item.create(
                    item={
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Order status?"}],
                    }
                )
                await connection.response.create()
                first = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                await asyncio.wait_for(observing_function.wait(), timeout=3)
                await connection.response.cancel(response_id=first)
                cancelled = (await receive_until(connection, "response.done"))[-1]["response"]
                self.assertEqual((cancelled["id"], cancelled["status"], cancelled["output"]), (first, "cancelled", []))

                await connection.conversation.item.create(
                    item={"type": "function_call_output", "call_id": "call-0", "output": "Late output"}
                )
                rejected = (await receive_until(connection, "error"))[-1]["error"]
                self.assertEqual(rejected["code"], "invalid_item")

                await connection.response.create()
                second = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                await asyncio.wait_for(provider_continued.wait(), timeout=3)
                release_observer.set()
                events = await receive_until(connection, "response.done")
                self.assertEqual(
                    (events[-1]["response"]["id"], events[-1]["response"]["status"]), (second, "completed")
                )
                self.assertNotEqual(first, second)
                self.assertFalse(any(event["type"].startswith("response.function_call") for event in events))
                self.assertFalse(any(event["type"] == "response.created" for event in events))
            finally:
                release_observer.set()

        async with self.connected_pipeline(
            example,
            pipeline,
            get_completions,
            stt=ScriptedSpeechToText if voice_while_pending else FakeSpeechToText,
            frame_observer=delay_tool_observer if cancel_before_publication else None,
        ) as connection:
            if cancel_before_publication:
                await cancel_unpublished_call(connection)
            else:
                await assert_client_tool_round(
                    connection,
                    lambda: requests,
                    session_patch=None if multilingual else {"prompt": {"id": "generic_assistant"}},
                    before_tool_output=speak_with_tool_pending if voice_while_pending else None,
                )

        if cancel_before_publication:
            self.assertEqual(len(requests), 2)
            cancelled_results = [
                message["content"] for message in requests[1] if message.get("tool_call_id") == "call-0"
            ]
            self.assertEqual(
                [json.loads(result) for result in cancelled_results], [{"error": "client_tool_call_cancelled"}]
            )
        elif multilingual:
            initial_user = next(message for message in reversed(requests[0]) if message["role"] == "user")
            self.assertIn("Reminder: reply only in German", initial_user["content"])
        else:
            tool_messages = {
                message["tool_call_id"]: message["content"] for message in requests[1] if message["role"] == "tool"
            }
            self.assertIn("22.86", tool_messages["call-1"])
        if voice_while_pending:
            self.assertEqual(requests[1][-1], {"role": "user", "content": "Please include the order date."})

    @contextlib.asynccontextmanager
    async def connected_pipeline(
        self,
        example,
        pipeline,
        get_completions,
        *,
        stt=FakeSpeechToText,
        frame_observer=None,
        connection_factory=realtime_sdk_connection,
        recipe="cloud",
    ):
        with contextlib.ExitStack() as patches:
            self.addCleanup(set_active_services, None)
            self.addCleanup(clear_service_context)
            patches.enter_context(
                patch.dict(
                    os.environ,
                    {
                        "SERVICE_RECIPE": recipe,
                        "NVIDIA_API_KEY": "test-key",
                        "ENABLE_WELCOME_MESSAGE": "false",
                        "USE_SILERO_VAD_TURN_DETECTION": "true",
                    },
                )
            )
            registry = server.examples_registry
            patches.enter_context(
                patch.object(registry, "_SELECTION", registry._parse_selection(example, registry.EXAMPLES))
            )
            if pipeline is not omni_pipeline:
                patches.enter_context(patch.object(pipeline, "RealtimeBatchedNvidiaSTTService", stt))
            patches.enter_context(patch.object(pipeline, "NvidiaTTSService", FakeTextToSpeech))
            if pipeline is multilingual_pipeline:
                patches.enter_context(
                    patch.object(pipeline, "_prepare_session_language_codes", AsyncMock(return_value="de-DE,en-US"))
                )
                patches.enter_context(patch.object(pipeline, "resolve_voice_for_language", return_value=None))
            patches.enter_context(patch.object(NvidiaLLMService, "get_chat_completions", get_completions))
            if frame_observer is not None:
                patches.enter_context(patch.object(RealtimeLifecycleObserver, "_handle_frame", frame_observer))
            patches.enter_context(patch.object(server, "_ensure_services_ready_for_connection", AsyncMock()))
            patches.enter_context(
                patch(
                    "nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway.resolve_realtime_tts_voice",
                    return_value=None,
                )
            )
            async with connection_factory(server.create_app()) as connection:
                yield connection
