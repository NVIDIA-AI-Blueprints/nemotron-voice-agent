# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the standalone Realtime adapter with SDK media and scripted providers."""

# ruff: noqa: D103

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from livekit import rtc
from livekit.agents import AgentSession, llm, vad
from livekit.agents.voice.events import UserStateChangedEvent
from livekit.plugins import silero

from nemotron_voice_agent.core.realtime.adapter import ResponseRequest
from nemotron_voice_agent.core.realtime.settings import RealtimeSettings
from nemotron_voice_agent.livekit.runtime.realtime.adapter import create_adapter
from nemotron_voice_agent.livekit.runtime.realtime.media import AudioInput
from nemotron_voice_agent.livekit.runtime.realtime.vad import RealtimeVAD, _ObservedStream
from nemotron_voice_agent.livekit.shared.config import load_config
from tests.unit.livekit.realtime_fixtures import (
    SCRIPTED_AUDIO as _AUDIO,
)
from tests.unit.livekit.realtime_fixtures import (
    ScriptedModel as _Model,
)
from tests.unit.livekit.realtime_fixtures import (
    ScriptedSTT,
)
from tests.unit.livekit.realtime_fixtures import (
    ScriptedTTS as _TTS,
)
from tests.unit.livekit.realtime_fixtures import (
    scripted_deltas as _deltas,
)

_TOOL = {
    "type": "function",
    "name": "get_order",
    "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
}


def _sink() -> SimpleNamespace:
    return SimpleNamespace(
        text=AsyncMock(),
        audio=AsyncMock(),
        function_call=AsyncMock(),
        speech_failed=Mock(),
        speech_started=AsyncMock(),
        speech_stopped=AsyncMock(),
        transcript=AsyncMock(),
        failed=AsyncMock(),
    )


async def _start(
    model: _Model,
    settings: RealtimeSettings | None = None,
    speech_to_text: ScriptedSTT | None = None,
    detector: vad.VAD | None = None,
):
    speech = _TTS()
    session = AgentSession(
        stt=speech_to_text,
        tts=speech,
        vad=detector,
        turn_handling={"turn_detection": "manual", "interruption": {"resume_false_interruption": False}},
    )
    adapter = create_adapter()
    sink = _sink()
    with patch(
        "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services",
        return_value=(session, model, speech),
    ):
        await adapter.start(settings or RealtimeSettings(), sink)
    return adapter, session, sink


def test_text_replies_and_parallel_client_tools_use_exact_history() -> None:
    async def run():
        tool_call = llm.FunctionToolCall(call_id="call_1", name="get_order", arguments='{"id":"1"}')
        second_call = llm.FunctionToolCall(call_id="call_2", name="get_order", arguments='{"id":"2"}')
        model = _Model(
            _deltas(llm.ChoiceDelta(tool_calls=[tool_call, second_call])),
            _deltas(llm.ChoiceDelta(content="Found both orders.")),
        )
        adapter, _, sink = await _start(model)
        try:
            user_item = {"role": "user", "content": "Find the orders."}
            await adapter.generate(ResponseRequest([user_item], [_TOOL], "auto", modality="text"), sink)
            assert [call.args for call in sink.function_call.await_args_list] == [
                ("call_1", "get_order", '{"id":"1"}'),
                ("call_2", "get_order", '{"id":"2"}'),
            ]
            sink.audio.assert_not_awaited()
            raw_output = '{ "number": "1", "status": "shipped" }'
            history = [
                user_item,
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": tool_call.call_id,
                            "function": {"name": tool_call.name, "arguments": tool_call.arguments},
                        },
                        {
                            "id": second_call.call_id,
                            "function": {"name": second_call.name, "arguments": second_call.arguments},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": raw_output},
                {"role": "tool", "tool_call_id": "call_2", "content": "{}"},
            ]
            await adapter.generate(
                ResponseRequest(history, [_TOOL], "auto", modality="text", temperature=0.2, max_output_tokens=42),
                sink,
            )
            provider_items = model.calls[-1]["chat_ctx"].items
            calls = [item for item in provider_items if isinstance(item, llm.FunctionCall)]
            assert [call.call_id for call in calls] == ["call_1", "call_2"]
            assert calls[0].group_id == calls[1].group_id
            assert provider_items[-2].output == raw_output
            assert provider_items[-2].reply_required is False
            assert model.calls[-1]["extra_kwargs"] == {"temperature": 0.2, "max_completion_tokens": 42}
            sink.text.assert_awaited_once_with("Found both orders.")
        finally:
            await adapter.close()
        assert model.closed
        sink.failed.assert_not_awaited()

    asyncio.run(run())


def test_native_headless_session_streams_audio_and_completes_tool_only_reply() -> None:
    async def run():
        tool_call = llm.FunctionToolCall(call_id="call_1", name="get_order", arguments='{"id":"1"}')
        model = _Model(
            _deltas(llm.ChoiceDelta(tool_calls=[tool_call])),
            _deltas(llm.ChoiceDelta(content="Your order arrived.")),
        )
        adapter, _, sink = await _start(model)
        try:
            request = ResponseRequest([{"role": "user", "content": "Check my order"}], [_TOOL], "auto")
            await asyncio.wait_for(adapter.generate(request, sink), 2)
            sink.function_call.assert_awaited_once_with("call_1", "get_order", '{"id":"1"}')
            sink.audio.assert_not_awaited()

            await asyncio.wait_for(adapter.generate(request, sink), 2)
            sink.text.assert_awaited_once_with("Your order arrived.")
            pcm = b"".join(call.args[0] for call in sink.audio.await_args_list)
            assert pcm.startswith(_AUDIO)
            assert not any(pcm[len(_AUDIO) :])
            sink.speech_failed.assert_not_called()
        finally:
            await adapter.close()

    asyncio.run(run())


def test_manual_input_and_server_vad_commit_without_reentering_the_model() -> None:
    async def run():
        model = _Model()
        adapter, session, sink = await _start(model)
        native_commit = AsyncMock(return_value="My order is late")
        try:
            with patch.object(session, "commit_user_turn", native_commit):
                session.emit("user_state_changed", UserStateChangedEvent(old_state="listening", new_state="speaking"))
                session.emit("user_state_changed", UserStateChangedEvent(old_state="speaking", new_state="listening"))
                await asyncio.wait_for(adapter._vad_tail, 1)
                sink.speech_started.assert_awaited_once()
                sink.speech_stopped.assert_awaited_once()
                sink.transcript.assert_awaited_once_with("My order is late")
                native_commit.assert_awaited_once_with(skip_reply=True)

                manual = RealtimeSettings().updated({"audio": {"input": {"turn_detection": None}}})
                await adapter.update(manual)
                session.emit("user_state_changed", UserStateChangedEvent(old_state="listening", new_state="speaking"))
                session.emit("user_state_changed", UserStateChangedEvent(old_state="speaking", new_state="listening"))
                await asyncio.sleep(0)
                assert await adapter.commit_audio() == "My order is late"
                sink.transcript.assert_awaited_once()
                assert native_commit.await_count == 2
                assert not model.calls
        finally:
            await adapter.close()

    asyncio.run(run())


def test_native_vad_offsets_include_padding_and_remain_monotonic_after_flush() -> None:
    async def run():
        frame = rtc.AudioFrame(bytes(640), 16_000, 1, 320)
        event_type = vad.VADEventType
        events = [
            vad.VADEvent(event_type.INFERENCE_DONE, 512, 0.032, 0.0, 0.0),
            vad.VADEvent(event_type.INFERENCE_DONE, 1024, 0.064, 0.0, 0.0),
            vad.VADEvent(event_type.START_OF_SPEECH, 1024, 0.064, 0.0, 0.0, frames=[frame]),
            vad.VADEvent(event_type.END_OF_SPEECH, 1024, 0.064, 0.0, 0.0),
            vad.VADEvent(event_type.INFERENCE_DONE, 512, 0.032, 0.0, 0.0),
            vad.VADEvent(event_type.END_OF_SPEECH, 512, 0.032, 0.0, 0.0),
        ]

        async def source():
            for event in events:
                yield event

        detector = SimpleNamespace(boundary=None)
        stream = _ObservedStream(source(), detector)
        offsets = []
        async for _ in stream:
            if detector.boundary is not None:
                offsets.append(detector.boundary)

        assert offsets == [
            (event_type.START_OF_SPEECH, 44),
            (event_type.END_OF_SPEECH, 64),
            (event_type.END_OF_SPEECH, 96),
        ]

    asyncio.run(run())


def test_input_pcm_clear_and_commit_boundary() -> None:
    async def run():
        audio = AudioInput()
        await audio.append(bytes(320), 16000)
        audio.clear()
        assert not audio._frames

        await audio.append(_AUDIO, 24000)
        frame = await anext(audio)
        assert bytes(frame.data) == _AUDIO
        drained = asyncio.create_task(audio.drain())
        await asyncio.sleep(0)
        assert not drained.done()
        waiting_for_next_frame = asyncio.create_task(anext(audio))
        try:
            await asyncio.wait_for(drained, 1)
        finally:
            waiting_for_next_frame.cancel()
            await asyncio.gather(waiting_for_next_frame, return_exceptions=True)

    asyncio.run(run())


def test_switching_to_manual_invalidates_in_flight_vad_turn() -> None:
    async def run():
        adapter, session, sink = await _start(_Model())
        committing = asyncio.Event()
        release_commit = asyncio.Event()

        async def commit(**_kwargs):
            committing.set()
            await release_commit.wait()
            return "Stale recognition"

        def native_turn():
            session.emit("user_state_changed", UserStateChangedEvent(old_state="listening", new_state="speaking"))
            session.emit("user_state_changed", UserStateChangedEvent(old_state="speaking", new_state="listening"))

        try:
            with (
                patch.object(session, "commit_user_turn", side_effect=commit),
                patch.object(session, "clear_user_turn", wraps=session.clear_user_turn) as clear,
            ):
                native_turn()
                await asyncio.wait_for(committing.wait(), 1)
                manual = RealtimeSettings().updated({"audio": {"input": {"turn_detection": None}}})
                updating = asyncio.create_task(adapter.update(manual))
                await asyncio.sleep(0)
                assert not updating.done()
                native_turn()
                release_commit.set()
                await asyncio.wait_for(updating, 1)
                await asyncio.wait_for(adapter._vad_tail, 1)
                clear.assert_called_once()
                sink.speech_started.assert_awaited_once()
                sink.speech_stopped.assert_awaited_once()
                sink.transcript.assert_not_awaited()
        finally:
            release_commit.set()
            await adapter.close()

    asyncio.run(run())


def test_livekit_clear_rejects_stale_end_and_accepts_next_detected_turn() -> None:
    """Ignore a native VAD stop that belongs to audio the caller cleared."""

    async def run():
        adapter, session, sink = await _start(_Model())
        started = UserStateChangedEvent(old_state="listening", new_state="speaking")
        stopped = UserStateChangedEvent(old_state="speaking", new_state="listening")
        commit = AsyncMock(return_value="Next turn")
        try:
            with patch.object(session, "commit_user_turn", commit):
                session.emit("user_state_changed", started)
                await asyncio.wait_for(adapter._vad_tail, 1)
                await adapter.clear_audio()
                session.emit("user_state_changed", stopped)
                await asyncio.sleep(0)
                commit.assert_not_awaited()
                sink.speech_stopped.assert_not_awaited()

                session.emit("user_state_changed", started)
                session.emit("user_state_changed", stopped)
                await asyncio.wait_for(adapter._vad_tail, 1)
                sink.speech_stopped.assert_awaited_once()
                sink.transcript.assert_awaited_once_with("Next turn")
        finally:
            await adapter.close()

    asyncio.run(run())


def test_livekit_clear_restarts_native_vad_without_requiring_a_silent_gap() -> None:
    async def run():
        streams = []
        spoken = asyncio.Event()
        committed = asyncio.Event()

        class ScriptedStream:
            def __init__(self):
                self.events = asyncio.Queue()
                self.speaking = False
                self.samples = 0
                self.closed = False
                streams.append(self)

            def _emit(self, event, frames=None):
                self.events.put_nowait(
                    vad.VADEvent(event, self.samples, self.samples / 24000, 0.0, 0.0, frames=frames or [])
                )

            def push_frame(self, frame):
                self.samples += frame.samples_per_channel
                self._emit(vad.VADEventType.INFERENCE_DONE)
                speech = any(bytes(frame.data))
                if speech and not self.speaking:
                    self._emit(vad.VADEventType.START_OF_SPEECH, [frame])
                elif self.speaking and not speech:
                    self._emit(vad.VADEventType.END_OF_SPEECH)
                self.speaking = speech

            async def aclose(self):
                self.closed = True
                if self.speaking:
                    self._emit(vad.VADEventType.END_OF_SPEECH)
                self.events.put_nowait(None)

            def __aiter__(self):
                return self

            async def __anext__(self):
                event = await self.events.get()
                if event is None:
                    raise StopAsyncIteration
                return event

        detector = RealtimeVAD.load()
        recognizer = ScriptedSTT("Second utterance")
        with patch.object(silero.VAD, "stream", side_effect=ScriptedStream):
            adapter, session, sink = await _start(_Model(), speech_to_text=recognizer, detector=detector)
            sink.speech_started.side_effect = lambda _offset: spoken.set()
            sink.transcript.side_effect = lambda _transcript: committed.set()
            try:
                await adapter.feed_audio(_AUDIO)
                await asyncio.wait_for(spoken.wait(), 2)
                assert session.user_state == "speaking"
                await adapter.clear_audio()
                assert session.user_state == "listening"
                assert len(streams) == 2 and streams[0].closed
                sink.speech_stopped.assert_not_awaited()

                await adapter.feed_audio(_AUDIO)
                await adapter.feed_audio(bytes(len(_AUDIO)))
                await asyncio.wait_for(committed.wait(), 2)
                assert [call.args for call in sink.speech_started.await_args_list] == [(0,), (20,)]
                sink.speech_stopped.assert_awaited_once_with(60)
                sink.transcript.assert_awaited_once_with("Second utterance")
            finally:
                await adapter.close()

    asyncio.run(run())


def test_native_pcm_ingress_is_committed_by_the_sdk_recognizer() -> None:
    async def run():
        model = _Model()
        recognizer = ScriptedSTT("Find my order")
        settings = RealtimeSettings().updated({"audio": {"input": {"turn_detection": None}}})
        adapter, _, sink = await _start(model, settings, recognizer)
        try:
            await adapter.feed_audio(_AUDIO)
            transcript = await asyncio.wait_for(adapter.commit_audio(), 2)
            assert transcript == "Find my order"
            assert b"".join(recognizer.audio) == _AUDIO
            recognizer.audio.clear()

            await adapter.update(settings.updated({"audio": {"input": {"format": {"rate": 16000}}}}))
            await adapter.feed_audio(b"\x01\x20" * 320)
            assert await asyncio.wait_for(adapter.commit_audio(), 2) == "Find my order"
            converted = b"".join(recognizer.audio)
            assert len(converted) == 960
            assert any(converted)
            sink.transcript.assert_not_called()
            assert not model.calls
        finally:
            await adapter.close()

    asyncio.run(run())


def test_native_close_releases_a_full_input_buffer_and_pending_drain() -> None:
    async def run():
        adapter, session, sink = await _start(_Model())
        try:
            session.input.audio = None
            await adapter.feed_audio(_AUDIO * 24)
            append = asyncio.create_task(adapter.feed_audio(_AUDIO))
            commit = asyncio.create_task(adapter.commit_audio())
            await asyncio.sleep(0)
            assert not append.done()
            assert not commit.done()

            await asyncio.wait_for(session.aclose(), 1)
            results = await asyncio.wait_for(asyncio.gather(append, commit, return_exceptions=True), 1)
            assert all(isinstance(error, RuntimeError) and "audio input closed" in str(error) for error in results)
            with pytest.raises(RuntimeError, match="audio input closed"):
                await adapter.feed_audio(_AUDIO)
        finally:
            await adapter.close()
        sink.failed.assert_awaited_once()

    asyncio.run(run())


def test_adapter_close_survives_a_cancelled_caller_and_joins_native_cleanup_once() -> None:
    async def run():
        model = _Model()
        adapter, session, _ = await _start(model)
        close_started = asyncio.Event()
        release_close = asyncio.Event()
        native_closed = asyncio.Event()
        joining_close = asyncio.Event()
        native_close = session.aclose

        async def hold_native_close():
            close_started.set()
            await release_close.wait()
            await native_close()
            native_closed.set()

        async def join_close():
            joining_close.set()
            await adapter.close()

        try:
            with patch.object(session, "aclose", side_effect=hold_native_close) as close_session:
                closing = asyncio.create_task(adapter.close())
                await asyncio.wait_for(close_started.wait(), 2)
                closing.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await closing

                joining = asyncio.create_task(join_close())
                await asyncio.wait_for(joining_close.wait(), 2)
                assert not joining.done()
                assert not native_closed.is_set()
                release_close.set()
                await asyncio.wait_for(joining, 2)
                await adapter.close()

                close_session.assert_awaited_once()
                assert native_closed.is_set()
                assert model.closed
        finally:
            release_close.set()
            await adapter.close()
            if not native_closed.is_set():
                await native_close()

    asyncio.run(run())


@pytest.mark.parametrize("fail_native", [True, False], ids=["native_and_service", "service_only"])
def test_adapter_close_joins_all_services_after_a_close_failure(fail_native: bool) -> None:
    """Wait for all services and preserve the original session or service error."""

    async def run():
        model = _Model()
        recognizer = ScriptedSTT("Unused")
        adapter, session, _ = await _start(model, speech_to_text=recognizer)
        native_close = session.aclose
        recognizer_close = recognizer.aclose
        model_close = model.aclose
        native_error = OSError("Native session cleanup failed")
        service_error = RuntimeError("Recognizer cleanup failed")
        service_failed = asyncio.Event()
        model_closing = asyncio.Event()
        release_model = asyncio.Event()
        model_closed = asyncio.Event()

        async def close_native():
            await native_close()
            if fail_native:
                raise native_error

        async def close_recognizer():
            await recognizer_close()
            service_failed.set()
            raise service_error

        async def close_model():
            model_closing.set()
            await release_model.wait()
            await model_close()
            model_closed.set()

        with (
            patch.object(session, "aclose", side_effect=close_native) as close_session,
            patch.object(recognizer, "aclose", side_effect=close_recognizer) as close_stt,
            patch.object(session.tts, "aclose", wraps=session.tts.aclose) as close_tts,
            patch.object(model, "aclose", side_effect=close_model) as close_llm,
        ):
            closing = asyncio.create_task(adapter.close())
            try:
                await asyncio.wait_for(asyncio.gather(service_failed.wait(), model_closing.wait()), 2)
                finished, _ = await asyncio.wait({closing}, timeout=0.05)
                assert not finished, "Adapter close returned while its model close was blocked"
                release_model.set()

                expected_error = native_error if fail_native else service_error
                with pytest.raises(type(expected_error)) as error:
                    await asyncio.wait_for(closing, 2)
                assert error.value is expected_error
                assert model_closed.is_set()
                close_session.assert_awaited_once()
                close_stt.assert_awaited_once()
                close_tts.assert_awaited_once()
                close_llm.assert_awaited_once()
            finally:
                release_model.set()
                await asyncio.wait_for(asyncio.gather(closing, return_exceptions=True), 2)
                if model_closing.is_set():
                    await asyncio.wait_for(model_closed.wait(), 2)

    asyncio.run(run())


def test_native_close_interrupts_a_pending_recognizer_commit() -> None:
    async def run():
        adapter, session, sink = await _start(_Model())
        committing = asyncio.Event()
        settled = asyncio.Event()

        async def blocked_commit(**_kwargs):
            committing.set()
            try:
                await asyncio.Event().wait()
            finally:
                settled.set()

        try:
            with patch.object(session, "commit_user_turn", side_effect=blocked_commit):
                commit = asyncio.create_task(adapter.commit_audio())
                await asyncio.wait_for(committing.wait(), 1)
                await asyncio.wait_for(session.aclose(), 1)
                with pytest.raises(RuntimeError, match="input commit was interrupted"):
                    await asyncio.wait_for(commit, 1)
                assert settled.is_set()
        finally:
            await adapter.close()
        sink.failed.assert_awaited_once()

    asyncio.run(run())


def test_interrupt_releases_a_pending_provider_and_next_response_can_run() -> None:
    async def run():
        provider_started = asyncio.Event()
        provider_closed = asyncio.Event()

        async def blocked():
            provider_started.set()
            try:
                await asyncio.Event().wait()
                yield None
            finally:
                provider_closed.set()

        model = _Model(blocked(), _deltas(llm.ChoiceDelta(content="The next response.")))
        adapter, _, sink = await _start(model)
        try:
            request = ResponseRequest([{"role": "user", "content": "Hello"}], [], "auto", modality="text")
            pending = asyncio.create_task(adapter.generate(request, sink))
            await asyncio.wait_for(provider_started.wait(), 1)
            await asyncio.wait_for(adapter.interrupt(), 1)
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert provider_closed.is_set()
            await asyncio.wait_for(adapter.generate(request, sink), 1)
            sink.text.assert_awaited_once_with("The next response.")
        finally:
            await adapter.close()

    asyncio.run(run())


def test_interruption_during_native_audio_write_does_not_leak_into_the_next_response() -> None:
    async def run():
        first_write = asyncio.Event()
        first_cancelled = asyncio.Event()
        model = _Model(
            _deltas(llm.ChoiceDelta(content="First audio.")),
            _deltas(llm.ChoiceDelta(content="Second audio.")),
        )
        adapter, _, first_sink = await _start(model)
        second_sink = _sink()

        async def blocked_send(_pcm: bytes) -> None:
            first_write.set()
            try:
                await asyncio.Event().wait()
            finally:
                first_cancelled.set()

        first_sink.audio.side_effect = blocked_send
        request = ResponseRequest([{"role": "user", "content": "Hello"}], [], "auto")
        try:
            first = asyncio.create_task(adapter.generate(request, first_sink))
            await asyncio.wait_for(first_write.wait(), 2)
            await asyncio.wait_for(adapter.interrupt(), 2)
            with pytest.raises(asyncio.CancelledError):
                await first
            assert first_cancelled.is_set()

            await asyncio.wait_for(adapter.generate(request, second_sink), 2)
            second_sink.text.assert_awaited_once_with("Second audio.")
            assert b"".join(call.args[0] for call in second_sink.audio.await_args_list).startswith(_AUDIO)
            first_sink.audio.assert_awaited_once()
        finally:
            await adapter.close()

    asyncio.run(run())


def test_synthesis_failure_finishes_the_native_response_with_an_error() -> None:
    async def run():
        model = _Model(_deltas(llm.ChoiceDelta(content="Your order arrived.")))
        adapter, _, sink = await _start(model)
        request = ResponseRequest([{"role": "user", "content": "Hello"}], [], "auto")
        try:
            with (
                patch(
                    "tests.unit.livekit.realtime_fixtures.ScriptedSpeech._run",
                    new=AsyncMock(side_effect=ConnectionError("synthesis stopped")),
                ),
                pytest.raises(ConnectionError, match="synthesis stopped"),
            ):
                await asyncio.wait_for(adapter.generate(request, sink), 2)
            sink.audio.assert_not_awaited()
            sink.speech_failed.assert_called_once_with()
        finally:
            await adapter.close()

    asyncio.run(run())


def test_service_builder_accepts_existing_deployment_catalog(monkeypatch) -> None:
    async def run():
        adapter, _, _ = await _start(_Model())
        await adapter.close()

    monkeypatch.setenv("SERVICE_RECIPE", "single-gpu")
    with patch("nemotron_voice_agent.livekit.runtime.realtime.adapter.load_config", wraps=load_config) as load:
        asyncio.run(run())
    assert load.call_args.kwargs["services"].keys() == {"asr", "llm", "tts"}
