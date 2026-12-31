# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Realtime input and response ownership across Vision's native worker bus."""

import asyncio
import base64
import json
import os
from contextlib import asynccontextmanager, nullcontext
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from pipecat.frames.frames import (
    InputAudioRawFrame,
    LLMTextFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.llm import NvidiaLLMService

from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents import pipeline
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.speaker.agent import (
    SpeakerDecisionConfig,
    SubagentsSpeakerVisionService,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.transport import (
    agent as transport_agent,
)
from nemotron_voice_agent.pipecat.runtime import server
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.observer import RealtimeLifecycleObserver
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER
from nemotron_voice_agent.pipecat.runtime.utils import clear_service_context, set_active_services
from tests.unit.pipecat.test_realtime_generic_e2e import FakeSpeechToText, FakeTextToSpeech, chunk
from tests.unit.realtime_provider_fixtures import ProviderTurn, provider_app, sse_chunk
from tests.unit.realtime_sdk import loopback_server, realtime_sdk_connection, receive_until


class RealtimeVisionTests(IsolatedAsyncioTestCase):
    """Verify Vision's Speaker respects Realtime input and output boundaries."""

    @asynccontextmanager
    async def _connect(self, asr, provider, *, welcome_enabled: bool, session_fields: dict | None = None):
        example = "vision-assistant-subagents"
        registry = server.examples_registry
        selection = registry._parse_selection(example, registry.EXAMPLES)
        self.addCleanup(set_active_services, None)
        self.addCleanup(clear_service_context)
        with (
            patch.dict(
                os.environ,
                {
                    "SERVICE_RECIPE": "single-gpu",
                    "NVIDIA_API_KEY": "test-key",
                    "ENABLE_WELCOME_MESSAGE": "true" if welcome_enabled else "false",
                },
            ),
            patch.object(registry, "_SELECTION", selection),
            patch.object(pipeline, "_create_asr", return_value=(asr, None)),
            patch.object(transport_agent, "NvidiaTTSService", FakeTextToSpeech),
            patch.object(NvidiaLLMService, "get_chat_completions", provider),
            patch.object(server, "_ensure_services_ready_for_connection", AsyncMock()),
            patch(
                "nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway.resolve_realtime_tts_voice",
                return_value=None,
            ),
        ):
            async with realtime_sdk_connection(server.create_app()) as socket:
                await receive_until(socket, "session.created")
                await socket.session.update(
                    session={
                        "type": "realtime",
                        "nvidia": {"llm_id": "self-hosted:nemotron-super"},
                        **(session_fields or {}),
                    }
                )
                updated = (await receive_until(socket, "session.updated"))[-1]["session"]
                self.assertEqual(updated["nvidia"]["pipeline_mode"], example)
                yield socket

    async def test_realtime_generation_settings_reach_the_vision_speaker(self) -> None:
        """Apply the accepted settings to the native HTTP request and retain omitted defaults."""
        get_completions = NvidiaLLMService.get_chat_completions
        reply = "Vision Speaker is ready."
        extras = {
            "temperature": 0.1,
            "max_tokens": 200,
            "max_completion_tokens": 300,
            "extra_body": {
                "temperature": 0.2,
                "max_tokens": 400,
                "max_completion_tokens": 500,
                "provider_fixture": "kept",
            },
        }
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                app, requests = provider_app(ProviderTurn((sse_chunk({"content": reply}, "stop"),)))
                fields = {"temperature": 0.0, "max_output_tokens": 29} if explicit else {}
                provider_options = (
                    patch.object(pipeline, "parse_json_dict", return_value=extras) if explicit else nullcontext()
                )
                with (
                    patch.dict(os.environ, {"SPEAKER_MAX_TOKENS": "122", "SPEAKER_TEMPERATURE": "0.45"}),
                    patch.object(pipeline, "_speaker_decision_config", return_value=None),
                    provider_options,
                ):
                    async with loopback_server(app) as port:

                        async def provider(speaker, context):
                            self.assertIsInstance(speaker, SubagentsSpeakerVisionService)
                            speaker._client.base_url = f"http://127.0.0.1:{port}/v1"
                            return await get_completions(speaker, context)

                        async with self._connect(
                            FakeSpeechToText(), provider, welcome_enabled=False, session_fields=fields
                        ) as socket:
                            await socket.conversation.item.create(
                                item={
                                    "type": "message",
                                    "role": "user",
                                    "content": [{"type": "input_text", "text": "Answer briefly."}],
                                }
                            )
                            await receive_until(socket, "conversation.item.done")
                            await socket.response.create()
                            events = await receive_until(socket, "response.done")
                            terminal = events[-1]["response"]
                            self.assertEqual(terminal["status"], "completed")
                            self.assertEqual(terminal["output"][0]["content"][0]["transcript"], reply)

                self.assertEqual(len(requests), 1)
                request = requests[0]
                self.assertEqual(request["temperature"], 0.0 if explicit else 0.45)
                self.assertEqual(request["max_tokens"], 29 if explicit else 122)
                self.assertNotIn("max_completion_tokens", request)
                if explicit:
                    self.assertEqual(request["provider_fixture"], "kept")

    async def test_provider_cutoffs_preserve_status_and_skip_deferred_actions(self) -> None:
        """Preserve provider status through both Speaker modes before starting subagent work."""
        for fallback in (False, True):
            with self.subTest(fallback=fallback):
                await self._assert_provider_cutoffs(fallback=fallback)

    async def _assert_provider_cutoffs(self, *, fallback: bool) -> None:
        partial = "I only have part of the answer."
        complete = "I'll check that for you."
        turns = iter(
            (
                ("length", partial),
                ("content_filter", ""),
                ("stop", complete),
            )
        )
        final_request = "Check the kitchen photo."
        transcripts = iter(("Check the lobby photo.", "Check the garden photo.", final_request))

        class ScriptedASR(FakeSpeechToText):
            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if direction != FrameDirection.DOWNSTREAM or not isinstance(frame, InputAudioRawFrame):
                    return
                await self.push_frame(UserStartedSpeakingFrame())
                await self.push_frame(
                    TranscriptionFrame(text=next(transcripts), user_id="user", timestamp="", finalized=True)
                )
                await self.push_frame(UserStoppedSpeakingFrame())

        async def provider(_llm, _context):
            reason, text = next(turns)

            async def stream():
                if text:
                    output = json.dumps({"response": text, "turn_action": "think"}) if fallback else text
                    yield chunk({"content": output})
                yield chunk({}, reason)

            return stream()

        decision_config = None if fallback else SpeakerDecisionConfig(AsyncMock(), "", {}, "", {}, {})
        with (
            patch.object(pipeline, "_speaker_decision_config", return_value=decision_config),
            patch.object(
                SubagentsSpeakerVisionService,
                "_decide_turn",
                new=AsyncMock(return_value=("think", "none", False, False)),
            ),
            patch.object(
                transport_agent.VisionTransportAgent, "queue_thinking", new_callable=AsyncMock
            ) as queue_thinking,
        ):
            async with self._connect(ScriptedASR(), provider, welcome_enabled=False) as socket:
                sample = base64.b64encode(bytes(3840)).decode("ascii")
                for status, reason, transcript in (
                    ("incomplete", "max_output_tokens", None if fallback else partial),
                    ("incomplete", "content_filter", None),
                    ("completed", None, complete),
                ):
                    await socket.input_audio_buffer.append(audio=sample)
                    events = await receive_until(socket, "response.done")
                    terminal = events[-1]["response"]
                    self.assertEqual(terminal["status"], status)
                    self.assertEqual(
                        terminal.get("status_details"), {"type": "incomplete", "reason": reason} if reason else None
                    )
                    audio = any(event["type"] == "response.output_audio.delta" for event in events)
                    self.assertEqual(audio, transcript is not None)
                    if transcript:
                        self.assertEqual(terminal["output"][0]["content"][0]["transcript"], transcript)
                    else:
                        self.assertEqual(terminal["output"], [])
                    if reason:
                        queue_thinking.assert_not_awaited()
                    else:
                        queue_thinking.assert_awaited_once()
                        self.assertTrue(queue_thinking.await_args.args[0].endswith(final_request))

    async def test_clear_discards_uncommitted_transcript_in_speaker(self) -> None:
        """Reset speech already buffered on the far side of the Vision worker bus."""
        discarded = "Discard this unfinished sentence."
        retained = "Answer this fresh sentence."
        before_clear = asyncio.Event()
        user_requests = []
        handle_transcription = LLMUserAggregator._handle_transcription

        class ScriptedASR(FakeSpeechToText):
            audio_count = 0

            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if direction != FrameDirection.DOWNSTREAM or not isinstance(frame, InputAudioRawFrame):
                    return
                self.audio_count += 1
                text = discarded if self.audio_count == 1 else retained
                await self.push_frame(UserStartedSpeakingFrame())
                await self.push_frame(TranscriptionFrame(text=text, user_id="user", timestamp="", finalized=True))
                if self.audio_count == 2:
                    await self.push_frame(UserStoppedSpeakingFrame())

        async def signal_transcription(aggregator, frame):
            await handle_transcription(aggregator, frame)
            if frame.text == discarded:
                before_clear.set()

        async def provider(_llm, context):
            user_requests.append([m["content"] for m in context.get_messages() if m.get("role") == "user"])

            async def stream():
                yield chunk({"content": "I heard you."})
                yield chunk({}, "stop")

            return stream()

        with patch.object(LLMUserAggregator, "_handle_transcription", signal_transcription):
            async with self._connect(ScriptedASR(), provider, welcome_enabled=False) as socket:
                sample = base64.b64encode(bytes(3840)).decode("ascii")
                await socket.input_audio_buffer.append(audio=sample)
                await asyncio.wait_for(before_clear.wait(), timeout=3)
                await socket.input_audio_buffer.clear()
                events = await receive_until(socket, "input_audio_buffer.cleared")
                self.assertFalse(any(event["type"] == "input_audio_buffer.committed" for event in events))
                self.assertFalse(user_requests)
                await socket.input_audio_buffer.append(audio=sample)
                terminal = (await receive_until(socket, "response.done"))[-1]["response"]
                self.assertEqual(terminal["status"], "completed")
                self.assertEqual(user_requests, [[retained]])

    async def test_cancelling_first_speaker_response_unblocks_next_response(self) -> None:
        """Cancel the first provider before playback and deliver old observations after the next starts."""
        for welcome_enabled in (False, True):
            with self.subTest(welcome_enabled=welcome_enabled):
                await self._assert_first_response_cancels_cleanly(welcome_enabled=welcome_enabled)

    async def _assert_first_response_cancels_cleanly(self, *, welcome_enabled: bool) -> None:
        old_text_observed = asyncio.Event()
        release_old_text = asyncio.Event()
        old_provider_cancelled = asyncio.Event()
        next_provider_entered = asyncio.Event()
        release_next_provider = asyncio.Event()
        asr_input = asyncio.Event()
        owners = []
        requests = 0
        old_text = "Discarded speech."
        next_text = "This is the next reply."
        handle_frame = RealtimeLifecycleObserver._handle_frame

        class ObservingSpeechToText(FakeSpeechToText):
            async def process_frame(self, frame, direction):
                if isinstance(frame, InputAudioRawFrame):
                    asr_input.set()
                await super().process_frame(frame, direction)

        async def assert_audio_reaches_asr(socket):
            asr_input.clear()
            await socket.input_audio_buffer.append(audio=base64.b64encode(bytes(3840)).decode("ascii"))
            await asyncio.wait_for(asr_input.wait(), timeout=3)

        async def hold_old_text(observer, frame):
            if isinstance(frame, LLMTextFrame) and frame.text == old_text:
                owners.append(frame.metadata.get(REALTIME_RESPONSE_OWNER))
                old_text_observed.set()
                await release_old_text.wait()
            await handle_frame(observer, frame)

        async def provider(_llm, _context):
            nonlocal requests
            requests += 1
            first = requests == 1

            async def stream():
                if first:
                    yield chunk({"content": old_text})
                    try:
                        await asyncio.Future()
                    except asyncio.CancelledError:
                        old_provider_cancelled.set()
                        raise
                else:
                    next_provider_entered.set()
                    await release_next_provider.wait()
                    yield chunk({"content": next_text})
                    yield chunk({}, "stop")

            return stream()

        with patch.object(RealtimeLifecycleObserver, "_handle_frame", hold_old_text):
            async with self._connect(ObservingSpeechToText(), provider, welcome_enabled=welcome_enabled) as socket:
                try:
                    if not welcome_enabled:
                        await assert_audio_reaches_asr(socket)
                        await socket.response.create()
                    first = (await receive_until(socket, "response.created"))[-1]["response"]["id"]
                    await asyncio.wait_for(old_text_observed.wait(), timeout=3)
                    await socket.response.cancel(response_id=first)
                    cancelled = (await receive_until(socket, "response.done"))[-1]["response"]
                    self.assertEqual(
                        (cancelled["id"], cancelled["status"], cancelled["output"]), (first, "cancelled", [])
                    )
                    await assert_audio_reaches_asr(socket)

                    await socket.response.create()
                    second = (await receive_until(socket, "response.created"))[-1]["response"]["id"]
                    await asyncio.wait_for(old_provider_cancelled.wait(), timeout=3)
                    await asyncio.wait_for(next_provider_entered.wait(), timeout=3)
                    release_old_text.set()
                    release_next_provider.set()
                    events = await receive_until(socket, "response.done")
                    terminal = events[-1]["response"]
                    self.assertEqual((terminal["id"], terminal["status"]), (second, "completed"))
                    self.assertEqual(terminal["output"][0]["content"][0]["transcript"], next_text)
                    self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))
                finally:
                    release_old_text.set()
                    release_next_provider.set()

        self.assertNotEqual(first, second)
        self.assertEqual(owners, [first])
        self.assertEqual(requests, 2)
