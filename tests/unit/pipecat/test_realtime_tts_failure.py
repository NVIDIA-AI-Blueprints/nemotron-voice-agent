# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Realtime response settlement through the native NVIDIA TTS stream."""

import asyncio
import base64
import json
import os
import unittest
from contextlib import ExitStack, asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import grpc
from pipecat.frames.frames import BotStartedSpeakingFrame, TTSStartedFrame, TTSStoppedFrame, TTSTextFrame
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.tts import NvidiaTTSService, NvidiaTTSSynthesisMode
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.websocket.fastapi import FastAPIWebsocketOutputTransport
from riva.client.proto import riva_tts_pb2, riva_tts_pb2_grpc
from starlette.websockets import WebSocket

from nemotron_voice_agent.core.realtime.conversation import ConversationState
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.observer import RealtimeLifecycleObserver
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER
from tests.unit.pipecat import test_realtime_generic_e2e as fixture
from tests.unit.realtime_sdk import receive_until

_ZERO_AUDIO = "Fail before synthesis."
_PARTIAL_AUDIO = "Fail after some synthesis."
_SILENT = "Return a stream without audio."
_HEALTHY = "A healthy synthesis produces audio."
_PRIVATE_DETAIL = "internal gRPC QA detail"


class _SynthesisService(riva_tts_pb2_grpc.RivaSpeechSynthesisServicer):
    def __init__(self) -> None:
        self.partial_delivered = asyncio.Event()
        self.requests: list[str] = []

    async def GetRivaSynthesisConfig(self, request, context):  # noqa: N802
        """Allow the real NVIDIA TTS service to initialize its stub."""
        return riva_tts_pb2.RivaSynthesisConfigResponse()

    async def SynthesizeOnline(self, request_iterator, context):  # noqa: N802
        """Exercise zero, partial, and complete PCM streams."""
        async for request in request_iterator:
            text = request.text.strip()
            self.requests.append(text)
            if text == _ZERO_AUDIO:
                await context.abort(grpc.StatusCode.UNAVAILABLE, _PRIVATE_DETAIL)
            if text == _SILENT:
                continue
            yield riva_tts_pb2.SynthesizeSpeechResponse(audio=b"\x00\x08" * 2205)
            if text == _PARTIAL_AUDIO:
                await self.partial_delivered.wait()
                await context.abort(grpc.StatusCode.UNAVAILABLE, _PRIVATE_DETAIL)


@asynccontextmanager
async def _connected_native_tts(service, mode, complete, *, session=None):
    tts_server = grpc.aio.server()
    riva_tts_pb2_grpc.add_RivaSpeechSynthesisServicer_to_server(service, tts_server)
    address = f"127.0.0.1:{tts_server.add_insecure_port('127.0.0.1:0')}"
    await tts_server.start()
    route = fixture.RealtimeClientToolsEndToEndTests()

    def create_tts(**kwargs):
        kwargs["settings"].synthesis_mode = mode
        kwargs.update(server=address, use_ssl=False, stop_frame_timeout_s=0.25)
        return NvidiaTTSService(**kwargs)

    try:
        with patch.object(fixture, "FakeTextToSpeech", create_tts):
            async with route.connected_pipeline("generic-assistant", fixture.generic_pipeline, complete) as socket:
                await receive_until(socket, "session.created")
                await socket.session.update(session={"type": "realtime", **(session or {})})
                await receive_until(socket, "session.updated")
                yield socket
    finally:
        service.partial_delivered.set()
        await tts_server.stop(0)
        route.doCleanups()


class RealtimeSynthesisFailureTests(unittest.IsolatedAsyncioTestCase):
    """Protect Realtime terminal events through real native synthesis failures."""

    async def test_cascaded_examples_pass_the_configured_tts_idle_timeout_to_the_native_service(self) -> None:
        """Apply the deployment override at native TTS construction on both routes."""
        for example, pipeline in (
            ("generic-assistant", fixture.generic_pipeline),
            ("multilingual-assistant", fixture.multilingual_pipeline),
        ):
            with self.subTest(example=example):
                current = asyncio.get_running_loop().create_future()
                fake_tts = fixture.FakeTextToSpeech

                def capture_tts(current=current, fake_tts=fake_tts, **settings):
                    current.set_result(settings)
                    return fake_tts(**settings)

                route = fixture.RealtimeClientToolsEndToEndTests()
                try:
                    with (
                        patch.dict(os.environ, {"TTS_STOP_FRAME_TIMEOUT_S": "10"}),
                        patch.object(fixture, "FakeTextToSpeech", capture_tts),
                    ):
                        async with route.connected_pipeline(example, pipeline, AsyncMock()) as connection:
                            await receive_until(connection, "session.created")
                            await connection.session.update(session={"type": "realtime"})
                            await receive_until(connection, "session.updated")
                            settings = await asyncio.wait_for(current, timeout=3)
                            self.assertEqual(settings["stop_frame_timeout_s"], 10.0)
                finally:
                    route.doCleanups()

    async def test_realtime_tts_idle_timeout_does_not_affect_the_browser_examples(self) -> None:
        """Preserve the native TTS timeout when the same process serves a browser call."""

        class TTSConstructed(Exception):
            pass

        def check_tts(**kwargs):
            self.assertEqual(NvidiaTTSService(**kwargs)._stop_frame_timeout_s, 3.0)
            raise TTSConstructed

        for example, pipeline in (
            ("generic-assistant", fixture.generic_pipeline),
            ("multilingual-assistant", fixture.multilingual_pipeline),
        ):
            with self.subTest(example=example), ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, {"TTS_STOP_FRAME_TIMEOUT_S": "45"}))
                stack.enter_context(
                    patch.object(pipeline, "create_transport", AsyncMock(return_value=SimpleNamespace()))
                )
                stack.enter_context(patch.object(pipeline, "load_service_entry", return_value={}))
                stack.enter_context(patch.object(pipeline, "nvidia_api_key", return_value="test-key"))
                stack.enter_context(patch.object(pipeline, "NvidiaTTSService", check_tts))
                if pipeline is fixture.multilingual_pipeline:
                    stack.enter_context(
                        patch.object(pipeline, "_prepare_session_language_codes", AsyncMock(return_value="en-US"))
                    )
                    stack.enter_context(patch.object(pipeline, "resolve_voice_for_language", return_value=None))
                with self.assertRaises(TTSConstructed):
                    await pipeline.bot(SimpleNamespace(body={"pipeline_mode": example, "asr_language_code": "en-US"}))

    async def test_synthesis_failure_preserves_received_audio_and_recovers(self) -> None:
        """One terminal settles each failed or recovered native synthesis context."""
        for mode in (NvidiaTTSSynthesisMode.STITCHED, NvidiaTTSSynthesisMode.PER_SENTENCE):
            with self.subTest(mode=mode):
                await self._check_synthesis_failure(mode)

    async def test_punctuation_only_without_synthesis_fails_but_spoken_turn_recovers(self) -> None:
        """A completed model stream may have no spoken output."""
        service = _SynthesisService()
        responses = iter((("…", " !?"), ("...", _HEALTHY)))

        async def complete(_llm, _context):
            parts = next(responses)

            async def stream():
                for text in parts:
                    yield fixture.chunk({"content": text})
                yield fixture.chunk({}, "stop")

            return stream()

        async with _connected_native_tts(service, NvidiaTTSSynthesisMode.STITCHED, complete) as socket:
            await socket.response.create()
            events = await receive_until(socket, "response.done")
            response = events[-1]["response"]
            self.assertEqual(response["status"], "failed")
            self.assertEqual(response["status_details"]["error"]["code"], "empty_llm_response")
            self.assertEqual(response["output"], [])
            self.assertFalse(any(event["type"] == "response.output_audio.delta" for event in events))
            self.assertEqual(service.requests, [])
            self.assertTrue(await self._run_turn(socket, "completed"))
        self.assertEqual(service.requests, [_HEALTHY])

    async def test_addressed_reply_can_explicitly_skip_native_synthesis(self) -> None:
        """The multi-speaker reply filter can finish an intentionally silent turn."""
        service = _SynthesisService()

        async def complete(_llm, _context):
            async def stream():
                yield fixture.chunk({"content": '{"addressed_to_assistant":false,"reply":""}'})
                yield fixture.chunk({}, "stop")

            return stream()

        session = {
            "prompt": {"id": "multi_speaker_assistant"},
            "nvidia": {"asr_id": "nemotron-asr-streaming-english", "asr_speaker_diarization": True},
        }
        async with _connected_native_tts(service, NvidiaTTSSynthesisMode.STITCHED, complete, session=session) as socket:
            await socket.response.create()
            events = await receive_until(socket, "response.done")
            response = events[-1]["response"]
            self.assertEqual(response["status"], "completed")
            self.assertEqual(response["output"], [])
            self.assertFalse(any(event["type"] == "response.output_audio.delta" for event in events))
        self.assertEqual(service.requests, [])

    async def _check_synthesis_failure(self, mode: NvidiaTTSSynthesisMode) -> None:
        service = _SynthesisService()
        responses = iter((_HEALTHY, _ZERO_AUDIO, _PARTIAL_AUDIO, _SILENT, _HEALTHY))

        async def complete(_llm, _context):
            text = next(responses)

            async def stream():
                yield fixture.chunk({"content": text})
                yield fixture.chunk({}, "stop")

            return stream()

        async with _connected_native_tts(service, mode, complete) as socket:
            self.assertTrue(await self._run_turn(socket, "completed"))
            self.assertFalse(await self._run_turn(socket, "failed"))
            self.assertTrue(await self._run_turn(socket, "failed", partial_delivered=service.partial_delivered))
            self.assertFalse(await self._run_turn(socket, "failed"))
            self.assertTrue(await self._run_turn(socket, "completed"))
        self.assertEqual(service.requests, [_HEALTHY, _ZERO_AUDIO, _PARTIAL_AUDIO, _SILENT, _HEALTHY])

    async def test_native_transcript_queued_before_cut_cannot_open_a_response(self) -> None:
        """A client's playback cut retires queued transcript from the old synthesis context."""
        await self._check_native_output_queued_before_cut(TTSTextFrame)

    async def test_native_speaking_queued_before_cut_cannot_open_a_response(self) -> None:
        """A queued native speaking notification cannot replace a cut response."""
        await self._check_native_output_queued_before_cut(BotStartedSpeakingFrame)

    async def test_cancelled_native_synthesis_cannot_join_the_next_response(self) -> None:
        """Defer the first synthesis observation until a new model response is admitted."""
        watching_old_start = asyncio.Event()
        queued_old_stop = asyncio.Event()
        release_old_start = asyncio.Event()
        old_stop_observed = asyncio.Event()
        second_provider_started = asyncio.Event()
        release_second_provider = asyncio.Event()
        old_text = "The retired synthesis speaks."
        new_text = "The next response says Berlin."
        old_context = None
        old_frames = []
        request_count = 0
        observe_frame = RealtimeLifecycleObserver.on_push_frame
        push_tts = NvidiaTTSService.push_frame
        push_output = BaseOutputTransport.push_frame

        async def provider(_llm, _context):
            nonlocal request_count
            request_count += 1
            first = request_count == 1

            async def stream():
                if not first:
                    second_provider_started.set()
                    await release_second_provider.wait()
                yield fixture.chunk({"content": old_text if first else new_text})
                yield fixture.chunk({}, "stop")

            return stream()

        async def observe_with_old_synthesis_held(observer, data):
            nonlocal old_context
            frame = data.frame
            if old_context is None and isinstance(frame, TTSStartedFrame) and isinstance(data.source, NvidiaTTSService):
                old_context = frame.context_id
                watching_old_start.set()
                await release_old_start.wait()
            await observe_frame(observer, data)
            if (
                isinstance(frame, TTSStoppedFrame)
                and frame.context_id == old_context
                and isinstance(data.source, BaseOutputTransport)
            ):
                old_stop_observed.set()

        async def capture_old_synthesis(tts, frame, direction=FrameDirection.DOWNSTREAM):
            await push_tts(tts, frame, direction)
            if (
                old_context is not None
                and isinstance(frame, (TTSTextFrame, TTSStoppedFrame))
                and frame.context_id == old_context
            ):
                old_frames.append(frame)

        async def capture_output_stop(output, frame, direction=FrameDirection.DOWNSTREAM):
            await push_output(output, frame, direction)
            if isinstance(frame, TTSStoppedFrame) and frame.context_id == old_context:
                queued_old_stop.set()

        service = _SynthesisService()
        with (
            patch.object(RealtimeLifecycleObserver, "on_push_frame", observe_with_old_synthesis_held),
            patch.object(NvidiaTTSService, "push_frame", capture_old_synthesis),
            patch.object(BaseOutputTransport, "push_frame", capture_output_stop),
        ):
            async with _connected_native_tts(service, NvidiaTTSSynthesisMode.STITCHED, provider) as socket:
                try:
                    await socket.response.create()
                    first = (await receive_until(socket, "response.created"))[-1]["response"]["id"]
                    await asyncio.wait_for(watching_old_start.wait(), timeout=3)
                    await asyncio.wait_for(queued_old_stop.wait(), timeout=3)
                    await socket.response.cancel(response_id=first)
                    cancelled = (await receive_until(socket, "response.done"))[-1]["response"]
                    self.assertEqual((cancelled["id"], cancelled["status"]), (first, "cancelled"))

                    await socket.response.create()
                    second = (await receive_until(socket, "response.created"))[-1]["response"]["id"]
                    self.assertNotEqual(first, second)
                    await asyncio.wait_for(second_provider_started.wait(), timeout=3)
                    release_old_start.set()
                    await asyncio.wait_for(old_stop_observed.wait(), timeout=3)
                    release_second_provider.set()

                    events = await receive_until(socket, "response.done")
                    terminal = events[-1]["response"]
                    self.assertEqual((terminal["id"], terminal["status"]), (second, "completed"))
                    self.assertEqual(terminal["output"][0]["content"][0]["transcript"], new_text)
                    self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))
                finally:
                    release_old_start.set()
                    release_second_provider.set()

        self.assertEqual(service.requests, [old_text, new_text])
        self.assertTrue(any(isinstance(frame, TTSTextFrame) for frame in old_frames))
        self.assertTrue(all(frame.metadata[REALTIME_RESPONSE_OWNER] == first for frame in old_frames))

    async def _check_native_output_queued_before_cut(self, held_frame: type[BotStartedSpeakingFrame | TTSTextFrame]):
        model_continue = asyncio.Event()
        frame_received = asyncio.Event()
        frame_release = asyncio.Event()
        frame_consumed = asyncio.Event()
        old_sentence = "stale sentence should be suppressed."
        recovery = "The next response says Berlin."
        model_turn = 0
        handle_frame = RealtimeLifecycleObserver._handle_frame

        async def complete(_llm, _context):
            nonlocal model_turn
            model_turn += 1
            first = model_turn == 1

            async def stream():
                if first:
                    yield fixture.chunk({"content": "The story starts with this sentence. The "})
                    await model_continue.wait()
                    yield fixture.chunk({"content": old_sentence})
                else:
                    yield fixture.chunk({"content": recovery})
                yield fixture.chunk({}, "stop")

            return stream()

        async def hold_queued_output(observer, frame):
            match = isinstance(frame, held_frame) and (
                not isinstance(frame, TTSTextFrame) or old_sentence in frame.text
            )
            if not match or frame_received.is_set():
                await handle_frame(observer, frame)
                return
            if isinstance(frame, TTSTextFrame):
                self.assertIsNotNone(frame.context_id)
            frame_received.set()
            await frame_release.wait()
            await handle_frame(observer, frame)
            frame_consumed.set()

        with patch.object(RealtimeLifecycleObserver, "_handle_frame", hold_queued_output):
            async with _connected_native_tts(_SynthesisService(), NvidiaTTSSynthesisMode.STITCHED, complete) as socket:
                try:
                    await socket.response.create()
                    old_id = (await receive_until(socket, "response.created"))[-1]["response"]["id"]
                    audio = (await receive_until(socket, "response.output_audio.delta"))[-1]
                    self.assertEqual(audio["response_id"], old_id)
                    model_continue.set()
                    await asyncio.wait_for(frame_received.wait(), timeout=3)
                    await socket.conversation.item.truncate(item_id=audio["item_id"], content_index=0, audio_end_ms=20)
                    cancelled = (await receive_until(socket, "response.done"))[-1]["response"]
                    self.assertEqual((cancelled["id"], cancelled["status"]), (old_id, "cancelled"))
                    cut = (await receive_until(socket, "conversation.item.truncated"))[-1]
                    self.assertEqual(cut["audio_end_ms"], 20)

                    frame_release.set()
                    await asyncio.wait_for(frame_consumed.wait(), timeout=3)
                    await socket.session.update(session={"type": "realtime"})
                    quiet = await receive_until(socket, "session.updated")
                    self.assertFalse(any(event["type"].startswith("response.") for event in quiet), quiet)

                    await socket.response.create()
                    events = await receive_until(socket, "response.done")
                    terminal = events[-1]["response"]
                    self.assertEqual(terminal["status"], "completed")
                    self.assertNotEqual(terminal["id"], old_id)
                    self.assertEqual(
                        [
                            event["delta"]
                            for event in events
                            if event["type"] == "response.output_audio_transcript.delta"
                        ],
                        [recovery],
                    )
                    self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))
                finally:
                    model_continue.set()
                    frame_release.set()

    async def test_inflight_native_audio_cannot_join_the_next_response(self) -> None:
        """An old PCM write stays retired even after the native interruption handler returns."""
        for reset_first in (False, True):
            with self.subTest(reset_first=reset_first):
                await self._check_inflight_audio_cancellation(reset_first)

    async def test_native_barge_in_retires_inflight_audio_before_the_next_response(self) -> None:
        """The native user aggregator's paired interruption retires old PCM too."""
        await self._check_inflight_audio_cancellation(reset_first=True, native_barge_in=True)

    async def test_playback_cutoff_waits_only_for_audio_it_needs(self) -> None:
        """A delivered packet can still have its socket write awaiting completion."""
        for blocked_packet, write_fails in ((1, False), (2, False), (1, True)):
            with self.subTest(blocked_packet=blocked_packet, write_fails=write_fails):
                await self._check_cutoff_during_audio_write(blocked_packet, write_fails)

    async def _check_cutoff_during_audio_write(self, blocked_packet, write_fails):
        blocked, release_write = asyncio.Event(), asyncio.Event()
        waiting, validating, release_provider = asyncio.Event(), asyncio.Event(), asyncio.Event()
        packets = 0
        send_text = WebSocket.send_text
        wait_for_offset = ConversationState.wait_for_playback_offset
        truncate_audio = ConversationState.truncate_audio

        async def send(socket, data):
            nonlocal packets
            if json.loads(data)["type"] == "response.output_audio.delta":
                packets += 1
                if packets == blocked_packet:
                    if not write_fails:
                        await send_text(socket, data)
                    blocked.set()
                    await release_write.wait()
                    if write_fails:
                        raise RuntimeError("Controlled audio write failure")
                    return
            await send_text(socket, data)

        async def track_wait(state, item_id, end_ms):
            waiting.set()
            await wait_for_offset(state, item_id, end_ms)

        def track_validation(state, item_id, end_ms):
            validating.set()
            return truncate_audio(state, item_id, end_ms)

        async def provider(_llm, _context):
            async def stream():
                yield fixture.chunk({"content": "The first sentence is already being spoken. The "})
                await release_provider.wait()
                yield fixture.chunk({}, "stop")

            return stream()

        with (
            patch.dict(os.environ, {"AUDIO_OUT_10MS_CHUNKS": "5"}),
            patch.object(WebSocket, "send_text", send),
            patch.object(ConversationState, "wait_for_playback_offset", track_wait),
            patch.object(ConversationState, "truncate_audio", track_validation),
        ):
            async with _connected_native_tts(_SynthesisService(), NvidiaTTSSynthesisMode.STITCHED, provider) as socket:
                try:
                    await socket.response.create()
                    added = (await receive_until(socket, "response.output_item.added"))[-1]
                    item_id = added["item"]["id"]
                    if not write_fails:
                        for _ in range(blocked_packet):
                            pcm = (await receive_until(socket, "response.output_audio.delta"))[-1]
                            self.assertEqual(pcm["item_id"], item_id)
                            self.assertGreaterEqual(len(base64.b64decode(pcm["delta"])), 20 * 48)
                    await asyncio.wait_for(blocked.wait(), timeout=3)
                    await socket.conversation.item.truncate(item_id=item_id, content_index=0, audio_end_ms=20)
                    await asyncio.wait_for(waiting.wait(), timeout=3)
                    self.assertEqual(validating.is_set(), blocked_packet == 2)

                    release_write.set()
                    if write_fails:
                        error = (await receive_until(socket, "error"))[-1]
                        self.assertEqual(error["error"]["code"], "invalid_truncate")
                        self.assertEqual(error["error"]["param"], "audio_end_ms")
                    else:
                        events = await receive_until(socket, "conversation.item.truncated")
                        self.assertEqual(events[-2]["type"], "response.done")
                        self.assertEqual(events[-2]["response"]["status"], "cancelled")
                        self.assertEqual(events[-1]["item_id"], item_id)
                        self.assertEqual(events[-1]["audio_end_ms"], 20)
                finally:
                    release_write.set()
                    release_provider.set()

    async def _check_inflight_audio_cancellation(self, reset_first: bool, *, native_barge_in: bool = False) -> None:
        playback_held = asyncio.Event()
        release_playback = asyncio.Event()
        interruption_held = asyncio.Event()
        release_interruption = asyncio.Event()
        native_reset = asyncio.Event()
        old_write_finished = asyncio.Event()
        release_next_voice = asyncio.Event()
        native_start = BaseOutputTransport.MediaSender._bot_started_speaking
        native_interrupt = BaseOutputTransport.MediaSender.handle_interruptions
        native_write = FastAPIWebsocketOutputTransport.write_audio_frame
        model_turn = 0
        native_output = None

        async def hold_playback(sender):
            nonlocal native_output
            if not playback_held.is_set():
                native_output = sender._transport
                playback_held.set()
                await release_playback.wait()
            await native_start(sender)

        async def hold_interruption(sender, frame):
            interruption_held.set()
            await release_interruption.wait()
            await native_interrupt(sender, frame)
            native_reset.set()

        async def observe_write(output, frame):
            result = await native_write(output, frame)
            old_write_finished.set()
            return result

        async def complete(_model, _context):
            nonlocal model_turn
            model_turn += 1
            first = model_turn == 1

            async def stream():
                if not first:
                    await release_next_voice.wait()
                yield fixture.chunk({"content": "The original response." if first else "Only the new response."})
                yield fixture.chunk({}, "stop")

            return stream()

        with (
            patch.object(BaseOutputTransport.MediaSender, "_bot_started_speaking", hold_playback),
            patch.object(BaseOutputTransport.MediaSender, "handle_interruptions", hold_interruption),
            patch.object(FastAPIWebsocketOutputTransport, "write_audio_frame", observe_write),
        ):
            async with _connected_native_tts(_SynthesisService(), NvidiaTTSSynthesisMode.STITCHED, complete) as socket:
                try:
                    await socket.response.create()
                    old_id = (await receive_until(socket, "response.created"))[-1]["response"]["id"]
                    await asyncio.wait_for(playback_held.wait(), timeout=3)
                    if native_barge_in:
                        assert native_output is not None
                        processor = native_output._transport.input()
                        while processor is not None and not isinstance(processor, LLMUserAggregator):
                            processor = processor.next
                        assert processor is not None
                        await processor.broadcast_interruption()
                    else:
                        await socket.response.cancel(response_id=old_id)
                    cancelled = (await receive_until(socket, "response.done"))[-1]["response"]
                    self.assertEqual((cancelled["id"], cancelled["status"]), (old_id, "cancelled"))
                    await asyncio.wait_for(interruption_held.wait(), timeout=3)

                    await socket.response.create()
                    new_id = (await receive_until(socket, "response.created"))[-1]["response"]["id"]
                    self.assertNotEqual(new_id, old_id)
                    if reset_first:
                        release_interruption.set()
                        await asyncio.wait_for(native_reset.wait(), timeout=3)
                    release_playback.set()
                    await asyncio.wait_for(old_write_finished.wait(), timeout=3)
                    await socket.session.update(session={"type": "realtime"})
                    before_new_speech = await receive_until(socket, "session.updated")
                    self.assertFalse(any(event["type"].startswith("response.") for event in before_new_speech))

                    release_interruption.set()
                    release_next_voice.set()
                    events = await receive_until(socket, "response.done")
                    terminal = events[-1]["response"]
                    self.assertEqual((terminal["id"], terminal["status"]), (new_id, "completed"))
                    audio = [event for event in events if event["type"] == "response.output_audio.delta"]
                    self.assertTrue(audio)
                    self.assertTrue(all(event["response_id"] == new_id for event in audio))
                    self.assertEqual(terminal["output"][0]["content"][0]["transcript"], "Only the new response.")
                finally:
                    release_interruption.set()
                    release_playback.set()
                    release_next_voice.set()

    async def _run_turn(self, socket, status: str, *, partial_delivered: asyncio.Event | None = None) -> bytes:
        await socket.response.create()
        events = []
        if partial_delivered is not None:
            events.extend(await receive_until(socket, "response.output_audio.delta"))
            partial_delivered.set()
        events.extend(await receive_until(socket, "response.done"))
        terminal = events[-1]["response"]
        self.assertEqual(terminal["status"], status)
        self.assertEqual(
            [event["response"]["id"] for event in events if event["type"] == "response.created"],
            [terminal["id"]],
        )
        if status == "failed":
            self.assertEqual(terminal["status_details"]["error"]["code"], "provider_error")
        self.assertNotIn(_PRIVATE_DETAIL, json.dumps(events))
        audio = [event for event in events if event["type"] == "response.output_audio.delta"]
        self.assertTrue(all(event["response_id"] == terminal["id"] for event in audio))
        return b"".join(base64.b64decode(event["delta"]) for event in audio)
