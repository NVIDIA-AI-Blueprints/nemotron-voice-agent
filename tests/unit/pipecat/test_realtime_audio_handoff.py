# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103

from __future__ import annotations

import asyncio
import base64
import json
import unittest
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import InputAudioRawFrame, InterruptionFrame, OutputAudioRawFrame, TTSStoppedFrame
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_output import BaseOutputTransport

from nemotron_voice_agent.pipecat.runtime.gateways.realtime.audio import (
    PIPELINE_PCM_RATE,
    AudioResampler,
    decode_base64_audio,
    encode_base64_audio,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.events import (
    SERVER_ERROR,
    SERVER_SESSION_CREATED,
    SERVER_SESSION_UPDATED,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway import handle_realtime_websocket
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import RealtimeInputClearFrame, stale_input
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.lifecycle import announce_response, finish_response
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.observer import RealtimeLifecycleObserver
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.serializer import RealtimeFrameSerializer
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transport import create_realtime_transport
from tests.unit.pipecat.realtime_helpers import FakeWebSocket


async def _resample_with_tail(*packets: bytes) -> bytes:
    """Return the pinned resampler's complete 16 kHz to 24 kHz stream."""
    resampler = create_stream_resampler()
    converted = [await resampler.resample(packet, 16000, 24000) for packet in packets]
    return b"".join(converted) + await resampler.flush()


class AudioHelperTests(unittest.IsolatedAsyncioTestCase):
    async def test_base64_roundtrip(self) -> None:
        raw = b"\x00\x01\x02\x03" * 10
        encoded = encode_base64_audio(raw)
        self.assertEqual(decode_base64_audio(encoded), raw)

    async def test_resample_identity_at_16k(self) -> None:
        resampler = AudioResampler()
        pcm = b"\x00\x00" * 160  # 10ms mono 16-bit at 16k
        out = await resampler.to_pipeline(pcm, PIPELINE_PCM_RATE)
        self.assertEqual(out, pcm)

    async def test_resample_uses_configured_pipeline_rate(self) -> None:
        resampler = AudioResampler()
        pcm = b"\x00\x00" * 80
        with patch.object(resampler, "_uplink") as uplink:
            uplink.resample = AsyncMock(return_value=b"up")
            out = await resampler.to_pipeline(pcm, 24000, pipeline_rate=8000)
        self.assertEqual(out, b"up")
        uplink.resample.assert_awaited_once_with(pcm, 24000, 8000)

        with patch.object(resampler, "_downlink") as downlink:
            downlink.resample = AsyncMock(return_value=b"down")
            out = await resampler.from_pipeline(pcm, 24000, pipeline_rate=8000)
        self.assertEqual(out, b"down")
        downlink.resample.assert_awaited_once_with(pcm, 8000, 24000)

    async def test_reset_replaces_stream_resamplers(self) -> None:
        resampler = AudioResampler()
        uplink_before = resampler._uplink
        downlink_before = resampler._downlink
        resampler.reset()
        self.assertIsNot(resampler._uplink, uplink_before)
        self.assertIsNot(resampler._downlink, downlink_before)

    async def test_downlink_flush_returns_all_samples_in_a_completed_reply(self) -> None:
        resampler = AudioResampler()
        packet = b"\x00\x40" * 3200
        chunks = [await resampler.from_pipeline(packet, 24000) for _ in range(3)]
        tail = await resampler.flush_downlink()
        self.assertTrue(tail)
        self.assertEqual(b"".join(chunks) + tail, await _resample_with_tail(packet, packet, packet))
        self.assertEqual(await resampler.flush_downlink(), b"")

    async def test_downlink_reset_discards_old_audio_without_resetting_input(self) -> None:
        resampler = AudioResampler()
        uplink = resampler._uplink
        await resampler.from_pipeline(b"\x00\x40" * 3200, 24000)
        await resampler.reset_downlink()
        self.assertIs(resampler._uplink, uplink)

        silence = await resampler.from_pipeline(bytes(6400), 24000)
        tail = await resampler.flush_downlink()
        self.assertEqual(silence + tail, await _resample_with_tail(bytes(6400)))


class SerializerAudioTests(unittest.IsolatedAsyncioTestCase):
    async def test_downlink_duration_uses_the_rate_of_a_packet_already_in_flight(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        socket = FakeWebSocket([])
        send_text = socket.send_text

        async def delayed_send(packet):
            if json.loads(packet)["type"] == "response.output_audio.delta":
                started.set()
                await release.wait()
            await send_text(packet)

        socket.send_text = delayed_send
        transport = create_realtime_transport(socket)
        ser = transport._realtime_serializer
        ser.set_assistant_history(MagicMock())
        await announce_response(ser.conversation, ser.emit)
        item_id = ser.conversation.assistant_item_id
        send = asyncio.create_task(
            ser.serialize(OutputAudioRawFrame(audio=b"\x01\x00" * 3200, sample_rate=16000, num_channels=1))
        )
        update_payload = json.dumps(
            {
                "type": "session.update",
                "session": {"audio": {"output": {"format": {"type": "audio/pcm", "rate": 48000}}}},
            }
        )
        try:
            await asyncio.wait_for(started.wait(), 1)
            update = asyncio.create_task(ser.deserialize(update_payload))
            await asyncio.sleep(0)
            self.assertEqual(ser._client_out_rate, 24000)
        finally:
            release.set()
        await asyncio.wait_for(asyncio.gather(send, update), 1)
        self.assertEqual([packet["type"] for packet in socket.sent[-2:]], ["response.output_audio.delta", "error"])
        self.assertEqual(socket.sent[-1]["error"]["code"], "invalid_session")
        packet = socket.sent[-2]
        self.assertNotIn("_nva_output_pcm_rate", packet)
        end_ms = len(base64.b64decode(packet["delta"])) * 1000 // (2 * 24000)
        await finish_response(ser.conversation, ser.emit, status="completed")
        await ser.deserialize(update_payload)
        self.assertEqual(socket.sent[-1]["type"], "session.updated")
        self.assertEqual(ser._client_out_rate, 48000)
        self.assertIsNone(
            await ser.deserialize(
                json.dumps(
                    {
                        "type": "conversation.item.truncate",
                        "item_id": item_id,
                        "content_index": 0,
                        "audio_end_ms": end_ms,
                    }
                )
            )
        )
        self.assertEqual(socket.sent[-1]["type"], "conversation.item.truncated")

    async def test_truncate_losing_cancel_ownership_does_not_interrupt_the_new_turn(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        ser = RealtimeFrameSerializer()
        emit = AsyncMock()
        ser.set_emit(emit)
        ser.set_assistant_history(MagicMock())
        await announce_response(ser.conversation, emit)
        item_id = ser.conversation.assistant_item_id
        ser.record_audio_sent(item_id, encode_base64_audio(bytes(960)), 24000)

        async def delay_discard(_generation):
            started.set()
            await release.wait()

        with patch.object(ser, "discard_output_audio", side_effect=delay_discard):
            cut = asyncio.create_task(
                ser.deserialize(
                    json.dumps(
                        {
                            "type": "conversation.item.truncate",
                            "item_id": item_id,
                            "content_index": 0,
                            "audio_end_ms": 5,
                        }
                    )
                )
            )
            try:
                await asyncio.wait_for(started.wait(), 1)
                await finish_response(ser.conversation, emit, status="completed")
                next_id, _ = await announce_response(ser.conversation, emit)
            finally:
                release.set()
            self.assertIsNone(await asyncio.wait_for(cut, 1))
        self.assertEqual(ser.conversation.response_id, next_id)
        self.assertEqual(ser.conversation.response_status, "in_progress")
        self.assertEqual(emit.await_args.args[0]["type"], "conversation.item.truncated")

    async def test_setup_uses_frame_processor_setup_input_rate(self) -> None:
        ser = RealtimeFrameSerializer()
        setup = MagicMock()
        setup.audio_in_sample_rate = 48000
        setup.audio_out_sample_rate = 24000

        with patch(
            "pipecat.serializers.base_serializer.FrameSerializer.setup",
            new=AsyncMock(),
        ) as base_setup:
            await ser.setup(setup)

        base_setup.assert_awaited_once_with(setup)
        self.assertEqual(ser._pipeline_rate, 48000)

    async def test_append_produces_input_audio_frame(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}}
        )
        ser.set_emit(emit)
        # 20ms of silence at 16kHz s16le mono
        pcm = b"\x00\x00" * 320
        msg = json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode("ascii")})
        frame = await ser.deserialize(msg)
        self.assertIsInstance(frame, InputAudioRawFrame)
        assert isinstance(frame, InputAudioRawFrame)
        self.assertEqual(frame.sample_rate, 16000)
        self.assertEqual(frame.audio, pcm)

    async def test_output_audio_emits_delta_for_in_progress_response(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={"audio": {"output": {"format": {"type": "audio/pcm", "rate": 16000}}}}
        )
        ser.set_emit(emit)
        from nemotron_voice_agent.pipecat.runtime.gateways.realtime.lifecycle import announce_response

        await announce_response(ser.conversation, emit)
        emitted.clear()
        pcm = b"\x00\x00" * 160
        payload = await ser.serialize(OutputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        self.assertIsNone(payload)
        delta = next(e for e in emitted if e["type"] == "response.output_audio.delta")
        self.assertEqual(delta["type"], "response.output_audio.delta")
        types = [e["type"] for e in emitted]
        self.assertNotIn("response.created", types)
        self.assertIn("response.audio.delta", types)

    async def test_output_audio_without_announced_response_is_dropped(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={"audio": {"output": {"format": {"type": "audio/pcm", "rate": 16000}}}}
        )
        ser.set_emit(emit)
        pcm = b"\x00\x00" * 160
        with patch.object(ser._resampler, "from_pipeline", new_callable=AsyncMock) as resample:
            payload = await ser.serialize(OutputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        resample.assert_not_awaited()
        self.assertIsNone(payload)
        self.assertEqual(emitted, [])

    async def test_trailing_output_audio_after_done_is_dropped(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={"audio": {"output": {"format": {"type": "audio/pcm", "rate": 16000}}}}
        )
        ser.set_emit(emit)
        from nemotron_voice_agent.pipecat.runtime.gateways.realtime.lifecycle import announce_response, finish_response

        await announce_response(ser.conversation, emit)
        await finish_response(ser.conversation, emit, status="completed")
        emitted.clear()

        pcm = b"\x00\x00" * 160
        payload = await ser.serialize(OutputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        self.assertIsNone(payload)
        self.assertEqual(emitted, [])
        self.assertIsNone(ser.conversation.response_id)

    async def test_audio_delta_precedes_transport_drained_done_sequence(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={"audio": {"output": {"format": {"type": "audio/pcm", "rate": 16000}}}}
        )
        ser.set_emit(emit)
        observer = RealtimeLifecycleObserver(emit=emit, conversation=ser.conversation)
        from nemotron_voice_agent.pipecat.runtime.gateways.realtime.lifecycle import announce_response

        await announce_response(ser.conversation, emit)
        await ser.serialize(
            OutputAudioRawFrame(
                audio=b"\x00\x00" * 160,
                sample_rate=16000,
                num_channels=1,
            )
        )
        stopped = TTSStoppedFrame()
        for source in (MagicMock(), MagicMock(spec=BaseOutputTransport)):
            await observer.on_push_frame(
                FramePushed(
                    source=source,
                    destination=MagicMock(),
                    frame=stopped,
                    direction=FrameDirection.DOWNSTREAM,
                    timestamp=0,
                )
            )

        types = [event["type"] for event in emitted]
        self.assertLess(
            types.index("response.output_audio.delta"),
            types.index("response.output_audio.done"),
        )
        self.assertLess(
            types.index("response.output_audio.done"),
            types.index("response.done"),
        )
        self.assertNotIn("response.output_text.delta", types)
        self.assertNotIn("response.output_text.done", types)

    async def test_tail_flush_writes_all_samples_before_response_done(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser, observer = self._resampled_output(emit)
        response_id, _ = await announce_response(ser.conversation, emit)
        packet = b"\x00\x40" * 3200
        for _ in range(3):
            await ser.serialize(OutputAudioRawFrame(audio=packet, sample_rate=16000, num_channels=1))
        await self._transport_stopped(observer)

        samples = b"".join(self._response_audio(emitted, response_id))
        self.assertEqual(samples, await _resample_with_tail(packet, packet, packet))
        done_index = next(i for i, event in enumerate(emitted) if event["type"] == "response.done")
        last_delta_index = max(i for i, event in enumerate(emitted) if event["type"] == "response.output_audio.delta")
        self.assertLess(last_delta_index, done_index)

    async def test_cancel_while_final_tail_is_in_flight_preserves_next_turn(self) -> None:
        emitted: list[dict[str, Any]] = []
        tail_send_started = asyncio.Event()
        release_tail_send = asyncio.Event()
        block_tail_send = False

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)
            if (
                block_tail_send
                and event["type"] == "response.output_audio.delta"
                and event["response_id"] == response_id
            ):
                tail_send_started.set()
                await release_tail_send.wait()

        ser, observer = self._resampled_output(emit)
        response_id, _ = await announce_response(ser.conversation, emit)
        await ser.serialize(OutputAudioRawFrame(audio=b"\x00\x40" * 3200, sample_rate=16000, num_channels=1))
        block_tail_send = True
        finish = asyncio.create_task(self._transport_stopped(observer))
        try:
            await asyncio.wait_for(tail_send_started.wait(), timeout=2)
            cancelled = await ser.deserialize(json.dumps({"type": "response.cancel", "response_id": response_id}))
            self.assertIsInstance(cancelled, InterruptionFrame)
            await ser.deserialize(json.dumps({"type": "response.create"}))
            next_id = ser.conversation.response_id
            self.assertIsNotNone(next_id)
            self.assertNotEqual(next_id, response_id)
            await ser.serialize(OutputAudioRawFrame(audio=b"\x00\x40" * 3200, sample_rate=16000, num_channels=1))
            self.assertFalse(self._response_audio(emitted, next_id))
            ser.finish_output_reset(cancelled)
            await ser.serialize(OutputAudioRawFrame(audio=bytes(6400), sample_rate=16000, num_channels=1))
            await observer.on_push_frame(
                FramePushed(
                    source=MagicMock(),
                    destination=MagicMock(),
                    frame=cancelled,
                    direction=FrameDirection.DOWNSTREAM,
                    timestamp=0,
                )
            )
        finally:
            block_tail_send = False
            release_tail_send.set()
            await finish

        assert next_id is not None
        self.assertEqual(ser.conversation.response_id, next_id)
        self.assertEqual(ser.conversation.response_status, "in_progress")
        await self._transport_stopped(observer)

        terminal = [event["response"] for event in emitted if event["type"] == "response.done"]
        self.assertEqual(
            [(reply["id"], reply["status"]) for reply in terminal],
            [
                (response_id, "cancelled"),
                (next_id, "completed"),
            ],
        )
        self.assertEqual(b"".join(self._response_audio(emitted, next_id)), await _resample_with_tail(bytes(6400)))

    async def test_automatic_response_waits_for_output_reset_from_start_of_cancellation(self) -> None:
        for event_type in ("response.cancel", "conversation.item.truncate"):
            with self.subTest(event_type=event_type):
                await self._check_automatic_response_waits_for_output_reset(event_type)

    async def test_output_reset_that_completes_before_observation_needs_no_fence(self) -> None:
        ser = RealtimeFrameSerializer()
        interruption = InterruptionFrame()
        ser.finish_output_reset(interruption)
        ser.reserve_output_reset(interruption, "old-response")
        admitted, _ = await asyncio.wait_for(ser.admit_tool_turn(False), timeout=1)
        self.assertTrue(admitted)
        self.assertIsNone(ser.resetting_response)

    async def _check_automatic_response_waits_for_output_reset(self, event_type: str) -> None:
        terminal_started = asyncio.Event()
        release_terminal = asyncio.Event()
        automatic_started = asyncio.Event()
        events = []

        async def emit(event):
            events.append(event)
            if event["type"] == "response.done":
                terminal_started.set()
                await release_terminal.wait()

        ser, _ = self._resampled_output(emit)
        original_id, _ = await announce_response(ser.conversation, emit)
        request = {"type": event_type, "response_id": original_id}
        if event_type == "conversation.item.truncate":
            item_id = ser.conversation.assistant_item_id
            assert item_id is not None
            ser.set_assistant_history(MagicMock())
            ser.record_audio_sent(item_id, encode_base64_audio(bytes(960)), 24000)
            request = {"type": event_type, "item_id": item_id, "content_index": 0, "audio_end_ms": 10}

        async def automatic_response() -> tuple[bool, str | None]:
            automatic_started.set()
            return await ser.admit_tool_turn(False)

        cancellation = asyncio.create_task(ser.deserialize(json.dumps(request)))
        automatic = None
        try:
            await asyncio.wait_for(terminal_started.wait(), timeout=2)
            automatic = asyncio.create_task(automatic_response())
            await asyncio.wait_for(automatic_started.wait(), timeout=2)
            self.assertEqual(ser.resetting_response, original_id)
            self.assertFalse(automatic.done())
            self.assertEqual(sum(event["type"] == "response.created" for event in events), 1)

            release_terminal.set()
            interruption = await asyncio.wait_for(cancellation, timeout=2)
            assert isinstance(interruption, InterruptionFrame)
            self.assertFalse(automatic.done())
            ser.finish_output_reset(interruption)
            admitted, new_id = await asyncio.wait_for(automatic, timeout=2)
            self.assertTrue(admitted)
            self.assertNotEqual(new_id, original_id)
        finally:
            release_terminal.set()
            ser.close_output()
            await asyncio.gather(cancellation, *([automatic] if automatic is not None else []), return_exceptions=True)

    async def test_failed_tail_write_does_not_leave_response_open(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser, observer = self._resampled_output(emit)
        await announce_response(ser.conversation, emit)
        observer._flush_output_audio = AsyncMock(side_effect=ConnectionError("tail transport write failed"))
        await self._transport_stopped(observer)

        done = [event for event in emitted if event["type"] == "response.done"]
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["response"]["status"], "completed")
        self.assertIsNone(ser.conversation.response_id)

    async def test_aborted_response_discards_the_tail_before_the_next_reply(self) -> None:
        for status in ("cancelled", "failed"):
            with self.subTest(status=status):
                emitted: list[dict[str, Any]] = []

                async def emit(event: dict[str, Any], emitted=emitted) -> None:
                    emitted.append(event)

                ser, observer = self._resampled_output(emit)
                old_id, _ = await announce_response(ser.conversation, emit)
                packet = b"\x00\x40" * 3200
                await ser.serialize(OutputAudioRawFrame(audio=packet, sample_rate=16000, num_channels=1))
                before_abort = self._response_audio(emitted, old_id)
                self.assertLess(len(b"".join(before_abort)), len(await _resample_with_tail(packet)))

                if status == "cancelled":
                    interruption = await ser.deserialize(json.dumps({"type": "response.cancel", "response_id": old_id}))
                    assert isinstance(interruption, InterruptionFrame)
                    ser.finish_output_reset(interruption)
                else:
                    await observer._finish_response(status="failed")

                self.assertEqual(self._response_audio(emitted, old_id), before_abort)
                self.assertEqual(emitted[-1]["response"]["status"], status)
                next_id, _ = await announce_response(ser.conversation, emit)
                silence = bytes(6400)
                await ser.serialize(OutputAudioRawFrame(audio=silence, sample_rate=16000, num_channels=1))
                await self._transport_stopped(observer)
                self.assertEqual(b"".join(self._response_audio(emitted, next_id)), await _resample_with_tail(silence))

    def _resampled_output(self, emit) -> tuple[RealtimeFrameSerializer, RealtimeLifecycleObserver]:
        ser = RealtimeFrameSerializer(
            session_view={"audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}}}}
        )
        ser.set_emit(emit)
        observer = RealtimeLifecycleObserver(
            emit=emit,
            conversation=ser.conversation,
            flush_output_audio=ser.flush_output_audio,
            discard_output_audio=ser.discard_output_audio,
        )
        ser.set_on_response_cancel(observer.on_response_cancelled)
        return ser, observer

    async def _transport_stopped(self, observer: RealtimeLifecycleObserver) -> None:
        await observer.on_push_frame(
            FramePushed(
                source=MagicMock(spec=BaseOutputTransport),
                destination=MagicMock(),
                frame=TTSStoppedFrame(),
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
            )
        )

    def _response_audio(self, emitted: list[dict[str, Any]], response_id: str) -> list[bytes]:
        return [
            decode_base64_audio(event["delta"])
            for event in emitted
            if event["type"] == "response.output_audio.delta" and event["response_id"] == response_id
        ]

    async def test_commit_empty_errors(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer()
        ser.set_emit(emit)
        frame = await ser.deserialize(json.dumps({"type": "input_audio_buffer.commit"}))
        self.assertIsNone(frame)
        self.assertEqual(emitted[0]["type"], "error")
        self.assertEqual(emitted[0]["error"]["code"], "input_audio_buffer_commit_empty")

    async def test_commit_after_append_does_not_duplicate_vad_commit(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 16000},
                        "turn_detection": {"type": "server_vad"},
                    }
                },
            }
        )
        ser.set_emit(emit)
        pcm = b"\x00\x00" * 320
        appended = await ser.deserialize(
            json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode("ascii")})
        )
        frame = await ser.deserialize(json.dumps({"type": "input_audio_buffer.commit"}))
        self.assertIsInstance(appended, InputAudioRawFrame)
        self.assertIsNone(frame)
        self.assertEqual(emitted, [])

    async def test_append_always_streams_in_server_vad_mode(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={
                "audio": {
                    "input": {
                        "turn_detection": {"type": "server_vad"},
                        "format": {"type": "audio/pcm", "rate": PIPELINE_PCM_RATE},
                    }
                }
            }
        )
        ser.set_emit(emit)
        pcm = b"\x01\x00" * 80
        frame = await ser.deserialize(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode("ascii"),
                }
            )
        )
        self.assertIsInstance(frame, InputAudioRawFrame)

    async def test_clear_resets_uncommitted_byte_count(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": PIPELINE_PCM_RATE},
                        "turn_detection": {"type": "server_vad"},
                    }
                },
            }
        )
        ser.set_emit(emit)
        pcm = b"\x01\x00" * 40
        audio = await ser.deserialize(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode("ascii"),
                }
            )
        )
        self.assertGreater(ser._bytes_since_commit, 0)
        frame = await ser.deserialize(json.dumps({"type": "input_audio_buffer.clear"}))
        self.assertIsInstance(frame, RealtimeInputClearFrame)
        self.assertTrue(stale_input(audio))
        self.assertEqual(ser._bytes_since_commit, 0)
        self.assertEqual(emitted[-1]["type"], "input_audio_buffer.cleared")

    async def test_clear_discards_input_resampler_tail(self) -> None:
        serializer = RealtimeFrameSerializer()
        fresh = RealtimeFrameSerializer()

        def append(pcm: bytes) -> str:
            return json.dumps({"type": "input_audio_buffer.append", "audio": encode_base64_audio(pcm)})

        signal = b"\x20\x4e" * 2400
        silence = bytes(len(signal))
        await serializer.deserialize(append(signal))
        await serializer.deserialize('{"type":"input_audio_buffer.clear"}')
        after_clear = await serializer.deserialize(append(silence))
        from_fresh = await fresh.deserialize(append(silence))
        assert isinstance(after_clear, InputAudioRawFrame) and isinstance(from_fresh, InputAudioRawFrame)
        self.assertEqual(after_clear.audio, from_fresh.audio)
        self.assertFalse(any(after_clear.audio))

    async def test_mid_session_partial_audio_update_deep_merges(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": PIPELINE_PCM_RATE},
                        "turn_detection": {"type": "server_vad"},
                    },
                    "output": {
                        "format": {"type": "audio/pcm", "rate": PIPELINE_PCM_RATE},
                        "voice": "",
                    },
                }
            }
        )
        ser.set_emit(emit)
        with patch(
            "nemotron_voice_agent.pipecat.runtime.gateways.realtime.serializer.resolve_realtime_tts_voice",
            return_value="Magpie-Multilingual.EN-US.Aria",
        ):
            frame = await ser.deserialize(
                json.dumps(
                    {
                        "type": "session.update",
                        "session": {"audio": {"output": {"voice": "Magpie-Multilingual.EN-US.Aria"}}},
                    }
                )
            )
        from pipecat.frames.frames import TTSUpdateSettingsFrame

        self.assertIsInstance(frame, TTSUpdateSettingsFrame)
        self.assertEqual(frame.delta.voice, "Magpie-Multilingual.EN-US.Aria")
        self.assertEqual(frame.settings, {})
        audio = ser._session_view["audio"]
        self.assertEqual(audio["input"]["turn_detection"], {"type": "server_vad"})
        self.assertEqual(audio["input"]["format"]["rate"], PIPELINE_PCM_RATE)
        self.assertEqual(audio["output"]["voice"], "Magpie-Multilingual.EN-US.Aria")
        self.assertEqual(emitted[-1]["type"], "session.updated")

    async def test_mid_session_legacy_audio_formats_are_canonicalized(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={
                "audio": {
                    "input": {"format": {"type": "audio/pcm", "rate": 24000}},
                    "output": {"format": {"type": "audio/pcm", "rate": 24000}},
                }
            }
        )
        ser.set_emit(emit)

        frame = await ser.deserialize(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "input_audio_format": {"type": "audio/pcm", "rate": 16000},
                        "output_audio_format": {"type": "audio/pcm", "rate": 48000},
                    },
                }
            )
        )

        self.assertIsNone(frame)
        self.assertNotIn("input_audio_format", ser._session_view)
        self.assertNotIn("output_audio_format", ser._session_view)
        self.assertEqual(ser._session_view["audio"]["input"]["format"]["rate"], 16000)
        self.assertEqual(ser._session_view["audio"]["output"]["format"]["rate"], 48000)
        self.assertEqual(emitted[-1]["type"], "session.updated")

    async def test_mid_session_rate_change_resets_resampler(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={
                "audio": {
                    "input": {"format": {"type": "audio/pcm", "rate": 24000}},
                    "output": {"format": {"type": "audio/pcm", "rate": 24000}},
                }
            }
        )
        ser.set_emit(emit)
        uplink_before = ser._resampler._uplink
        frame = await ser.deserialize(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "audio": {
                            "input": {"format": {"type": "audio/pcm", "rate": 16000}},
                            "output": {"format": {"type": "audio/pcm", "rate": 16000}},
                        }
                    },
                }
            )
        )
        self.assertIsNone(frame)
        self.assertEqual(ser._client_in_rate, 16000)
        self.assertEqual(ser._client_out_rate, 16000)
        self.assertIsNot(ser._resampler._uplink, uplink_before)
        self.assertEqual(emitted[-1]["type"], "session.updated")

    async def test_mid_session_transcription_selector_is_accepted_noop(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer()
        ser.set_emit(emit)
        frame = await ser.deserialize(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "input_audio_transcription": {"model": "whisper-1"},
                    },
                }
            )
        )
        self.assertIsNone(frame)
        self.assertEqual(emitted[-1]["type"], "session.updated")
        self.assertEqual(
            emitted[-1]["session"]["input_audio_transcription"],
            {"model": "whisper-1"},
        )

    async def test_mid_session_unknown_voice_falls_back(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={
                "audio": {
                    "input": {"format": {"type": "audio/pcm", "rate": PIPELINE_PCM_RATE}},
                    "output": {"format": {"type": "audio/pcm", "rate": PIPELINE_PCM_RATE}, "voice": ""},
                }
            },
            runtime_config={
                "tts_server": "tts.internal:443",
                "tts_function_id": "tts-fn",
                "tts_model": "magpie",
            },
        )
        ser.set_emit(emit)
        seen: dict[str, Any] = {}

        def _resolve(config, *, voice_was_set=False, tts_routing_changed=False):  # noqa: ARG001
            seen.update(config)
            config["tts_voice_id"] = "Magpie-Multilingual.EN-US.Aria"
            return "Magpie-Multilingual.EN-US.Aria"

        with patch(
            "nemotron_voice_agent.pipecat.runtime.gateways.realtime.serializer.resolve_realtime_tts_voice",
            side_effect=_resolve,
        ):
            frame = await ser.deserialize(json.dumps({"type": "session.update", "session": {"voice": "alloy"}}))
        from pipecat.frames.frames import TTSUpdateSettingsFrame

        self.assertIsInstance(frame, TTSUpdateSettingsFrame)
        self.assertEqual(frame.delta.voice, "Magpie-Multilingual.EN-US.Aria")
        self.assertEqual(frame.settings, {})
        self.assertEqual(emitted[-1]["type"], "session.updated")
        self.assertEqual(ser._session_view["audio"]["output"]["voice"], "Magpie-Multilingual.EN-US.Aria")
        self.assertEqual(ser._session_view.get("voice"), "Magpie-Multilingual.EN-US.Aria")
        self.assertEqual(seen["tts_server"], "tts.internal:443")
        self.assertEqual(seen["tts_function_id"], "tts-fn")

    async def test_mid_session_rejects_unapplied_agent_config(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(session_view={"instructions": "old"})
        ser.set_emit(emit)
        frame = await ser.deserialize(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"instructions": "new instructions", "temperature": 0.2},
                }
            )
        )
        self.assertIsNone(frame)
        self.assertEqual(emitted[-1]["type"], "error")
        self.assertEqual(emitted[-1]["error"]["code"], "unsupported_live_session_update")
        self.assertEqual(ser._session_view.get("instructions"), "old")

    async def test_mid_session_rejects_turn_detection_change(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={
                "instructions": "Be brief.",
                "tools": [{"type": "function", "name": "get_weather"}],
                "turn_detection": {"type": "server_vad"},
                "audio": {"input": {"turn_detection": {"type": "server_vad"}}},
                "nvidia": {"pipeline_mode": "generic-assistant"},
            }
        )
        ser.set_emit(emit)
        frame = await ser.deserialize(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "instructions": "Be brief.",
                        "tools": [{"type": "function", "name": "get_weather"}],
                        "turn_detection": None,
                        "nvidia": {"pipeline_mode": "generic-assistant"},
                    },
                }
            )
        )
        self.assertIsNone(frame)
        self.assertEqual(emitted[-1]["type"], "error")
        self.assertEqual(emitted[-1]["error"]["code"], "invalid_session")
        self.assertIn("manual mode (push-to-talk) is not supported", emitted[-1]["error"]["message"])
        self.assertIn("Switch the client to VAD mode", emitted[-1]["error"]["message"])
        self.assertEqual(ser._session_view["turn_detection"], {"type": "server_vad"})
        self.assertNotIn("temperature", ser._session_view)

    async def test_response_create_rejects_overrides(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer()
        ser.conversation.open_client_text()
        ser.set_emit(emit)
        frame = await ser.deserialize(
            json.dumps(
                {
                    "type": "response.create",
                    "response": {"instructions": "only this turn"},
                }
            )
        )
        self.assertIsNone(frame)
        self.assertEqual(emitted[-1]["type"], "error")
        self.assertEqual(emitted[-1]["error"]["code"], "unsupported_response_override")

    async def test_append_rejects_oversized_payload(self) -> None:
        from nemotron_voice_agent.pipecat.runtime.gateways.realtime.audio import MAX_PENDING_INPUT_BYTES

        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer(
            session_view={
                "audio": {
                    "input": {
                        "turn_detection": {"type": "server_vad"},
                        "format": {"type": "audio/pcm", "rate": PIPELINE_PCM_RATE},
                    }
                }
            }
        )
        ser.set_emit(emit)
        frame = await ser.deserialize(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(b"\x01\x00" * (MAX_PENDING_INPUT_BYTES // 2 + 1)).decode("ascii"),
                }
            )
        )
        self.assertIsNone(frame)
        self.assertEqual(emitted[-1]["type"], "error")
        self.assertEqual(emitted[-1]["error"]["code"], "input_buffer_overflow")

    async def test_append_rejects_invalid_base64_and_odd_pcm16(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def emit(event: dict[str, Any]) -> None:
            emitted.append(event)

        ser = RealtimeFrameSerializer()
        ser.set_emit(emit)
        self.assertIsNone(await ser.deserialize(json.dumps({"type": "input_audio_buffer.append", "audio": "!!!!"})))
        self.assertEqual(emitted[-1]["error"]["code"], "invalid_audio")
        self.assertIsNone(
            await ser.deserialize(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(b"\x00").decode("ascii"),
                    }
                )
            )
        )
        self.assertEqual(emitted[-1]["error"]["code"], "invalid_audio")


class GatewayHandoffTests(unittest.IsolatedAsyncioTestCase):
    async def test_readiness_failure_keeps_socket_open_and_allows_retry(self) -> None:
        ws = FakeWebSocket(
            [
                json.dumps(
                    {
                        "type": "session.update",
                        "event_id": "e1",
                        "session": {"nvidia": {"pipeline_mode": "generic-assistant"}},
                    }
                ),
                json.dumps(
                    {
                        "type": "session.update",
                        "event_id": "e2",
                        "session": {"nvidia": {"pipeline_mode": "generic-assistant"}},
                    }
                ),
            ]
        )
        calls = {"ready": 0, "bot": 0}

        def sanitize(data: dict, fallback_example_key: str = "") -> dict:
            out = dict(data)
            out.setdefault("pipeline_mode", "generic-assistant")
            return out

        async def ensure_ready(config: dict) -> None:
            calls["ready"] += 1
            if calls["ready"] == 1:
                raise RuntimeError("TTS not ready")

        async def start_bot(websocket, config, session_view) -> None:
            calls["bot"] += 1
            # Consume no further messages; gateway returns after handoff.

        await handle_realtime_websocket(
            ws,
            sanitize_session_config=sanitize,
            ensure_services_ready=ensure_ready,
            start_bot=start_bot,
        )

        types = [m["type"] for m in ws.sent]
        self.assertEqual(types[0], SERVER_SESSION_CREATED)
        self.assertIn(SERVER_ERROR, types)
        self.assertEqual(ws.sent[types.index(SERVER_ERROR)]["error"]["code"], "services_not_ready")
        self.assertIn(SERVER_SESSION_UPDATED, types)
        self.assertEqual(calls["bot"], 1)
        self.assertFalse(ws.closed)

    async def test_too_many_failed_session_updates_closes_socket(self) -> None:
        update = json.dumps(
            {
                "type": "session.update",
                "session": {"nvidia": {"pipeline_mode": "generic-assistant"}},
            }
        )
        ws = FakeWebSocket([update, update])

        def sanitize(data: dict, fallback_example_key: str = "") -> dict:
            out = dict(data)
            out.setdefault("pipeline_mode", "generic-assistant")
            return out

        async def ensure_ready(config: dict) -> None:
            raise RuntimeError("services down")

        with patch.dict(
            "os.environ",
            {"REALTIME_MAX_REJECTED_EVENTS": "1"},
            clear=False,
        ):
            await handle_realtime_websocket(
                ws,
                sanitize_session_config=sanitize,
                ensure_services_ready=ensure_ready,
            )

        self.assertTrue(ws.closed)
        self.assertEqual(ws.close_code, 1008)
        self.assertIn("failed session.update", ws.close_reason)

    async def test_successful_update_hands_off_to_bot(self) -> None:
        ws = FakeWebSocket(
            [
                json.dumps(
                    {
                        "type": "session.update",
                        "session": {
                            "instructions": "Hi",
                            "voice": "Magpie-Multilingual.EN-US.Aria",
                            "nvidia": {
                                "pipeline_mode": "generic-assistant",
                                "prompt_key": "generic_assistant_without_tools",
                            },
                        },
                    }
                )
            ]
        )
        started = asyncio.Event()

        async def start_bot(websocket, config, session_view) -> None:
            self.assertEqual(config["pipeline_mode"], "generic-assistant")
            self.assertEqual(config.get("prompt_content"), "Hi")
            self.assertEqual(config.get("tts_voice_id"), "Magpie-Multilingual.EN-US.Aria")
            self.assertEqual(session_view.get("instructions"), "Hi")
            self.assertEqual(session_view.get("voice"), "Magpie-Multilingual.EN-US.Aria")
            self.assertIn("id", session_view)
            started.set()

        with patch(
            "nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway.resolve_realtime_tts_voice",
            return_value=None,
        ):
            await handle_realtime_websocket(
                ws,
                sanitize_session_config=lambda data, **_: {**data, "pipeline_mode": "generic-assistant"},
                ensure_services_ready=lambda config: asyncio.sleep(0),
                start_bot=start_bot,
            )
        self.assertTrue(started.is_set())
        self.assertEqual(ws.sent[0]["type"], SERVER_SESSION_CREATED)
        self.assertEqual(ws.sent[1]["type"], SERVER_SESSION_UPDATED)


if __name__ == "__main__":
    unittest.main()
