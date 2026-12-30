# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check ownership of LiveKit Realtime ASR commits and their transcripts."""

import asyncio
import base64
from types import SimpleNamespace
from unittest.mock import Mock, patch

import grpc
import pytest
from livekit.agents import AgentSession, llm, stt
from livekit.agents.voice.events import UserInputTranscribedEvent, UserStateChangedEvent
from livekit.plugins.nvidia import stt as nvidia_stt
from riva.client.proto import riva_asr_pb2 as recognition
from riva.client.proto import riva_asr_pb2_grpc

from nemotron_voice_agent.livekit.runtime.realtime.adapter import LiveKitRealtimeAdapter
from nemotron_voice_agent.livekit.runtime.realtime.asr import RealtimeNvidiaSTT
from nemotron_voice_agent.livekit.runtime.realtime.server import create_app
from tests.unit.livekit.realtime_fixtures import ScriptedModel, ScriptedTTS, scripted_deltas
from tests.unit.realtime_sdk import realtime_sdk_connection, receive_until

_FIRST_INTERIM = "First request is still being recognized."
_FIRST_FINAL = "The first request."
_FIRST_TAIL = "And an extra item."
_SECOND_FINAL = "The second request."


class _RecognizeTurns(riva_asr_pb2_grpc.RivaSpeechRecognitionServicer):
    def __init__(self, first_turn: str) -> None:
        self.first_turn = first_turn
        self.first_final_received = asyncio.Event()
        self.first_draining = asyncio.Event()
        self.release_first = asyncio.Event()

    async def StreamingRecognize(self, request_iterator, context):  # noqa: N802
        first = None
        async for request in request_iterator:
            if request.audio_content and first is None:
                first = int.from_bytes(request.audio_content[:2], "little", signed=True) < 0
                if first:
                    yield self._result(_FIRST_INTERIM, final=False)
                    if self.first_turn == "split_preflush":
                        yield self._result(_FIRST_FINAL, final=True)
        if first is None:
            return
        if not first:
            yield self._result(_SECOND_FINAL, final=True)
            return
        if self.first_turn == "late":
            self.first_draining.set()
            await self.release_first.wait()
        if self.first_turn != "split_preflush":
            yield self._result(_FIRST_FINAL, final=True)
        if self.first_turn in {"split", "split_preflush", "partial"}:
            await self.first_final_received.wait()
            if self.first_turn == "partial":
                yield self._result(_FIRST_TAIL, final=False)
            await self.release_first.wait()
            yield self._result(_FIRST_TAIL, final=True)

    @staticmethod
    def _result(text: str, *, final: bool) -> recognition.StreamingRecognizeResponse:
        return recognition.StreamingRecognizeResponse(
            results=[
                recognition.StreamingRecognitionResult(
                    alternatives=[recognition.SpeechRecognitionAlternative(transcript=text)], is_final=final
                )
            ]
        )


@pytest.mark.parametrize("server_vad", [False, True], ids=["manual", "server_vad"])
@pytest.mark.parametrize("first_turn", ["single", "late", "split", "split_preflush", "partial"])
def test_native_asr_final_stays_with_its_own_turn(server_vad: bool, first_turn: str) -> None:
    """Use the native ASR stream and public SDK to isolate transcripts from successive commits."""

    async def run() -> None:
        speech = _RecognizeTurns(first_turn)
        riva = grpc.aio.server()
        riva_asr_pb2_grpc.add_RivaSpeechRecognitionServicer_to_server(speech, riva)
        port = riva.add_insecure_port("127.0.0.1:0")
        await riva.start()
        first_interim = asyncio.Event()
        second_committing = asyncio.Event()
        audio_fed = asyncio.Event()
        try:
            recognizer = RealtimeNvidiaSTT(server=f"127.0.0.1:{port}", use_ssl=False, inference_mode="streaming")
            recognizer.capabilities.manual_flush = True
            tts = ScriptedTTS()
            native = AgentSession(stt=recognizer, tts=tts, turn_handling={"turn_detection": "manual"})
            model = ScriptedModel(scripted_deltas(llm.ChoiceDelta(content="Okay.")))
            adapter = LiveKitRealtimeAdapter()
            feed_audio = adapter.feed_audio
            commit = native.commit_user_turn
            commit_count = 0

            @native.on("user_input_transcribed")
            def observe_transcript(event: UserInputTranscribedEvent) -> None:
                if not event.is_final and event.transcript == _FIRST_INTERIM:
                    first_interim.set()
                if event.transcript == _FIRST_FINAL:
                    speech.first_final_received.set()

            async def observe_audio(pcm: bytes) -> None:
                await feed_audio(pcm)
                audio_fed.set()

            def observe_commit(**kwargs):
                nonlocal commit_count
                result = commit(transcript_timeout=0.5, **kwargs)
                commit_count += 1
                if commit_count == 2:
                    second_committing.set()
                return result

            with (
                patch(
                    "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services",
                    return_value=(native, model, tts),
                ),
                patch.object(adapter, "feed_audio", observe_audio),
                patch.object(native, "commit_user_turn", observe_commit),
            ):
                async with realtime_sdk_connection(create_app(lambda: adapter)) as connection, asyncio.timeout(8):
                    await receive_until(connection, "session.created")
                    turn = {"type": "server_vad", "create_response": False} if server_vad else None
                    await connection.session.update(
                        session={
                            "type": "realtime",
                            "output_modalities": ["text"],
                            "audio": {"input": {"turn_detection": turn}},
                        }
                    )
                    await receive_until(connection, "session.updated")
                    transcripts = []
                    for index, sample in enumerate((-1600, 1600)):
                        pcm = sample.to_bytes(2, "little", signed=True) * 4800
                        audio_fed.clear()
                        await connection.input_audio_buffer.append(audio=base64.b64encode(pcm).decode("ascii"))
                        if index == 0:
                            await first_interim.wait()
                            if first_turn == "split_preflush":
                                await speech.first_final_received.wait()
                        if server_vad:
                            await audio_fed.wait()
                            await adapter._input.drain()
                            native.emit(
                                "user_state_changed", UserStateChangedEvent(old_state="listening", new_state="speaking")
                            )
                            native.emit(
                                "user_state_changed", UserStateChangedEvent(old_state="speaking", new_state="listening")
                            )
                        else:
                            await connection.input_audio_buffer.commit()
                        if index == 1:
                            await second_committing.wait()
                            speech.release_first.set()
                        completed = asyncio.create_task(
                            receive_until(connection, "conversation.item.input_audio_transcription.completed")
                        )
                        if index == 0 and first_turn in {"split", "split_preflush"}:
                            await speech.first_final_received.wait()
                            assert not (await asyncio.wait({completed}, timeout=0.05))[0]
                            speech.release_first.set()
                        transcripts.append((await completed)[-1]["transcript"])

                    await connection.response.create()
                    done = (await receive_until(connection, "response.done"))[-1]
                    assert done["response"]["status"] == "completed"
                    first_transcript = {
                        "single": _FIRST_FINAL,
                        "late": _FIRST_INTERIM,
                    }.get(first_turn, f"{_FIRST_FINAL} {_FIRST_TAIL}")
                    expected = [first_transcript, _SECOND_FINAL]
                    assert transcripts == expected
                    assert [item.raw_text_content for item in model.calls[-1]["chat_ctx"].messages()] == expected
        finally:
            speech.release_first.set()
            await riva.stop(0)

    asyncio.run(run())


def test_clear_retires_a_pending_native_vad_commit() -> None:
    """A caller can clear during the native ASR drain and commit fresh audio."""

    async def run() -> None:
        speech = _RecognizeTurns("late")
        riva = grpc.aio.server()
        riva_asr_pb2_grpc.add_RivaSpeechRecognitionServicer_to_server(speech, riva)
        port = riva.add_insecure_port("127.0.0.1:0")
        await riva.start()
        try:
            recognizer = RealtimeNvidiaSTT(server=f"127.0.0.1:{port}", use_ssl=False, inference_mode="streaming")
            recognizer.capabilities.manual_flush = True
            tts = ScriptedTTS()
            native = AgentSession(stt=recognizer, tts=tts, turn_handling={"turn_detection": "manual"})
            model = ScriptedModel(scripted_deltas(llm.ChoiceDelta(content="Okay.")))
            adapter = LiveKitRealtimeAdapter()
            feed_audio = adapter.feed_audio
            audio_fed = asyncio.Event()

            async def observe_audio(pcm: bytes) -> None:
                await feed_audio(pcm)
                audio_fed.set()

            async def detect_turn(connection, sample: int) -> str:
                audio_fed.clear()
                pcm = sample.to_bytes(2, "little", signed=True) * 4800
                await connection.input_audio_buffer.append(audio=base64.b64encode(pcm).decode("ascii"))
                await audio_fed.wait()
                await adapter._input.drain()
                native.emit("user_state_changed", UserStateChangedEvent(old_state="listening", new_state="speaking"))
                native.emit("user_state_changed", UserStateChangedEvent(old_state="speaking", new_state="listening"))
                events = await receive_until(connection, "input_audio_buffer.speech_stopped", raw=True)
                assert [event["type"] for event in events] == [
                    "input_audio_buffer.speech_started",
                    "input_audio_buffer.speech_stopped",
                ]
                return events[-1]["item_id"]

            with (
                patch(
                    "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services",
                    return_value=(native, model, tts),
                ),
                patch.object(adapter, "feed_audio", observe_audio),
            ):
                async with realtime_sdk_connection(create_app(lambda: adapter)) as connection, asyncio.timeout(8):
                    await receive_until(connection, "session.created")
                    await connection.session.update(
                        session={
                            "type": "realtime",
                            "output_modalities": ["text"],
                            "audio": {"input": {"turn_detection": {"type": "server_vad", "create_response": False}}},
                        }
                    )
                    await receive_until(connection, "session.updated")

                    retired_id = await detect_turn(connection, -1600)
                    await speech.first_draining.wait()
                    commit = native._activity._audio_recognition._commit_user_turn_atask
                    assert commit is not None and not commit.done()
                    await connection.input_audio_buffer.clear()
                    cleared = await asyncio.wait_for(receive_until(connection, "input_audio_buffer.cleared"), 1)
                    assert [event["type"] for event in cleared] == ["input_audio_buffer.cleared"]
                    assert commit.done()
                    speech.release_first.set()

                    next_id = await detect_turn(connection, 1600)
                    assert next_id != retired_id
                    events = await receive_until(connection, "conversation.item.input_audio_transcription.completed")
                    committed_ids = [
                        event["item_id"] for event in events if event["type"] == "input_audio_buffer.committed"
                    ]
                    assert committed_ids == [next_id]
                    assert (events[-1]["item_id"], events[-1]["transcript"]) == (next_id, _SECOND_FINAL)
                    await connection.response.create()
                    done = (await receive_until(connection, "response.done"))[-1]
                    assert done["response"]["status"] == "completed"
                    assert [item.raw_text_content for item in model.calls[-1]["chat_ctx"].messages()] == [_SECOND_FINAL]
        finally:
            speech.release_first.set()
            await riva.stop(0)

    asyncio.run(run())


@pytest.mark.parametrize("clear_after_restart", [False, True], ids=["continue_turn", "clear_turn"])
def test_native_asr_keeps_final_segments_across_stream_replacement(clear_after_restart: bool) -> None:
    """An SDK stream restart preserves finalized speech only for the same caller turn."""

    async def run() -> None:
        prefix_received = asyncio.Event()
        replace_stream = asyncio.Event()
        streams = asyncio.Queue()

        class Recognizer(riva_asr_pb2_grpc.RivaSpeechRecognitionServicer):
            async def StreamingRecognize(self, requests, context):  # noqa: N802
                sample = None
                async for request in requests:
                    if not request.audio_content or sample is not None:
                        continue
                    sample = int.from_bytes(request.audio_content[-2:], "little", signed=True)
                    if sample < 0:
                        yield _RecognizeTurns._result(_FIRST_FINAL, final=True)
                        await replace_stream.wait()
                        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "recognition stream interrupted")
                if sample is not None:
                    yield _RecognizeTurns._result(_FIRST_TAIL if sample < 3000 else _SECOND_FINAL, final=True)

        async def append(connection, sample: int) -> None:
            pcm = sample.to_bytes(2, "little", signed=True) * 4800
            await connection.input_audio_buffer.append(audio=base64.b64encode(pcm).decode("ascii"))

        riva = grpc.aio.server()
        riva_asr_pb2_grpc.add_RivaSpeechRecognitionServicer_to_server(Recognizer(), riva)
        port = riva.add_insecure_port("127.0.0.1:0")
        await riva.start()
        try:
            recognizer = RealtimeNvidiaSTT(server=f"127.0.0.1:{port}", use_ssl=False, inference_mode="streaming")
            recognizer.capabilities.manual_flush = True
            stream = recognizer.stream
            tts = ScriptedTTS()
            native = AgentSession(stt=recognizer, tts=tts, turn_handling={"turn_detection": "manual"})
            model = ScriptedModel(scripted_deltas(llm.ChoiceDelta(content="Okay.")))

            @native.on("user_input_transcribed")
            def observe_transcript(event: UserInputTranscribedEvent) -> None:
                if event.transcript == _FIRST_FINAL:
                    prefix_received.set()

            def observe_stream(**kwargs):
                created = stream(**kwargs)
                streams.put_nowait(created)
                return created

            with (
                patch(
                    "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services",
                    return_value=(native, model, tts),
                ),
                patch.object(recognizer, "stream", observe_stream),
            ):
                async with realtime_sdk_connection(create_app()) as connection, asyncio.timeout(9):
                    await receive_until(connection, "session.created")
                    await connection.session.update(
                        session={
                            "type": "realtime",
                            "output_modalities": ["text"],
                            "audio": {"input": {"turn_detection": None}},
                        }
                    )
                    await receive_until(connection, "session.updated")
                    await streams.get()
                    await append(connection, -1600)
                    await prefix_received.wait()
                    replace_stream.set()
                    await streams.get()
                    if clear_after_restart:
                        await connection.input_audio_buffer.clear()
                        await receive_until(connection, "input_audio_buffer.cleared")
                        await streams.get()

                    expected = [_FIRST_TAIL if clear_after_restart else f"{_FIRST_FINAL} {_FIRST_TAIL}", _SECOND_FINAL]
                    for sample, expected_text in zip((1600, 3200), expected, strict=True):
                        await append(connection, sample)
                        await connection.input_audio_buffer.commit()
                        completed = await receive_until(
                            connection, "conversation.item.input_audio_transcription.completed"
                        )
                        assert completed[-1]["transcript"] == expected_text

                    await connection.response.create()
                    done = (await receive_until(connection, "response.done"))[-1]
                    assert done["response"]["status"] == "completed"
                    assert [item.raw_text_content for item in model.calls[-1]["chat_ctx"].messages()] == expected
        finally:
            replace_stream.set()
            await riva.stop(0)

    asyncio.run(run())


@pytest.mark.parametrize(
    "lose_owner", ["none", "timeout", "clear", "queued_flush", "queued_final", "no_final", "input_closed", "failed"]
)
def test_asr_drain_cannot_release_another_native_commit(lose_owner: str) -> None:
    """An expired or reset input turn cannot settle a newer commit."""

    async def run() -> None:
        async def keep_open(_stream):
            await asyncio.Event().wait()

        async def drain(_stream, _attempt, _replay):
            if lose_owner == "failed":
                raise RuntimeError("recognition failed")

        def queue_final(stream, transcript: str) -> None:
            stream._event_ch.send_nowait(
                stt.SpeechEvent(stt.SpeechEventType.FINAL_TRANSCRIPT, alternatives=[stt.SpeechData("en", transcript)])
            )

        with (
            patch.object(nvidia_stt.SpeechStream, "_main_task", keep_open),
            patch.object(nvidia_stt.SpeechStream, "_finish_recognition_segment", drain),
        ):
            recognizer = RealtimeNvidiaSTT(inference_mode="streaming", use_ssl=False)
            async with recognizer.stream() as stream:
                attempt = SimpleNamespace(abandoned=False, error=None)
                stream._attempt = attempt
                recognition = SimpleNamespace(_stt_pipeline=SimpleNamespace(_recognize_stream=stream))
                adapter = LiveKitRealtimeAdapter()
                adapter._started = True
                future = asyncio.get_running_loop().create_future()
                adapter._commit_future = future
                recognizer.settle_on_commit(future)
                adapter._reserve_native_asr_commit(recognition, future, 0)
                if lose_owner == "input_closed":
                    stream.end_input()
                else:
                    stream.flush()
                if lose_owner != "no_final":
                    queue_final(stream, _FIRST_FINAL)
                    if lose_owner != "queued_final":
                        interim = await anext(stream)
                        assert interim.type == stt.SpeechEventType.INTERIM_TRANSCRIPT
                if lose_owner in {"timeout", "queued_flush", "queued_final"}:
                    future.set_result("")
                    await asyncio.sleep(0)
                    adapter._commit_future = asyncio.get_running_loop().create_future()
                elif lose_owner == "clear":
                    adapter._input_generation += 1
                    recognizer.clear_turn()
                queued_commit = lose_owner in {"queued_flush", "queued_final"}
                if queued_commit:
                    adapter._reserve_native_asr_commit(recognition, adapter._commit_future, 0)
                    stream.flush()
                stream._input_ch.recv_nowait()
                if lose_owner == "failed":
                    with pytest.raises(RuntimeError, match="recognition failed"):
                        await stream._finish_recognition_segment(attempt, Mock())
                else:
                    await stream._finish_recognition_segment(attempt, Mock())
                if lose_owner == "none":
                    queue_final(stream, _SECOND_FINAL)
                boundary = stt.SpeechEvent(stt.SpeechEventType.START_OF_SPEECH)
                stream._event_ch.send_nowait(boundary)
                if lose_owner == "none":
                    final = await anext(stream)
                    assert final.type == stt.SpeechEventType.FINAL_TRANSCRIPT
                    assert final.alternatives[0].text == _FIRST_FINAL
                    interim = await anext(stream)
                    assert interim.type == stt.SpeechEventType.INTERIM_TRANSCRIPT
                    assert interim.alternatives[0].text == _SECOND_FINAL
                assert await anext(stream) is boundary
                if queued_commit:
                    second = SimpleNamespace(abandoned=False, error=None)
                    stream._attempt = second
                    stream._input_ch.recv_nowait()
                    queue_final(stream, _SECOND_FINAL)
                    await stream._finish_recognition_segment(second, Mock())
                    assert (await anext(stream)).type == stt.SpeechEventType.INTERIM_TRANSCRIPT
                    final = await anext(stream)
                    assert final.type == stt.SpeechEventType.FINAL_TRANSCRIPT
                    assert final.alternatives[0].text == _SECOND_FINAL

    asyncio.run(run())
