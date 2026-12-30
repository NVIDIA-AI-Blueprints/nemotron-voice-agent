# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stock OpenAI SDK coverage of the standalone LiveKit Realtime route."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import unittest
from unittest.mock import AsyncMock, patch

from livekit.agents import AgentSession, llm
from openai import AsyncOpenAI
from openai.types.beta.realtime import ResponseDoneEvent, SessionCreatedEvent, SessionUpdatedEvent

from nemotron_voice_agent.core.realtime.gateway import _Session
from nemotron_voice_agent.livekit.runtime.realtime import server
from nemotron_voice_agent.livekit.runtime.realtime.adapter import LiveKitRealtimeAdapter
from nemotron_voice_agent.livekit.runtime.realtime.media import AudioInput
from nemotron_voice_agent.livekit.runtime.realtime.server import create_app
from tests.unit.livekit.realtime_fixtures import SCRIPTED_AUDIO, ScriptedModel, ScriptedTTS, scripted_deltas
from tests.unit.realtime_sdk import (
    TOOL,
    TOOL_ARGUMENTS,
    TOOL_NAME,
    assert_client_message_encoding,
    assert_client_tool_round,
    assert_conversation_item_is_atomic,
    assert_playback_history_truncate,
    assert_text_history_seeding,
    assert_transcription_selector_validation,
    loopback_server,
    realtime_raw_connection,
    realtime_sdk_connection,
    receive_until,
)

# ruff: noqa: D101, D102


class LiveKitRealtimeRunnerTests(unittest.TestCase):
    def test_standalone_runner_ignores_host_worker_count(self) -> None:
        configs = []
        with (
            patch.object(sys, "argv", ["nva-livekit-realtime"]),
            patch.dict("os.environ", {"WEB_CONCURRENCY": "2"}),
            patch.object(server, "load_dotenv"),
            patch.object(
                server.uvicorn, "run", lambda app, **options: configs.append(server.uvicorn.Config(app, **options))
            ),
        ):
            server.main()
        (config,) = configs
        self.assertEqual(config.workers, 1)


def _provider_history(model: ScriptedModel) -> list[list[dict]]:
    requests = []
    for call in model.calls:
        messages = []
        for item in call["chat_ctx"].items:
            if isinstance(item, llm.ChatMessage):
                messages.append({"role": item.role, "content": item.raw_text_content})
            elif isinstance(item, llm.FunctionCallOutput):
                messages.append({"role": "tool", "tool_call_id": item.call_id, "content": item.output})
        requests.append(messages)
    return requests


class LiveKitRealtimeGatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_utf8_json_and_malformed_bytes_before_and_after_handoff(self) -> None:
        async with realtime_raw_connection(create_app(AsyncMock)) as connection:
            await assert_client_message_encoding(connection)

    async def test_conversation_item_rejects_unsupported_placement_and_parts(self) -> None:
        async with realtime_sdk_connection(create_app(AsyncMock)) as connection:
            await assert_conversation_item_is_atomic(connection)

    async def test_conversation_item_seeds_assistant_text(self) -> None:
        model = ScriptedModel(scripted_deltas(llm.ChoiceDelta(content="Blue was your choice.")))
        tts = ScriptedTTS()
        native = AgentSession(tts=tts, turn_handling={"turn_detection": "manual"})
        with patch(
            "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services", return_value=(native, model, tts)
        ):
            async with realtime_sdk_connection(create_app()) as connection:
                history = await assert_text_history_seeding(connection)

        self.assertEqual(len(model.calls), 1)
        self.assertEqual([item for item in _provider_history(model)[0] if item["role"] != "system"], history)

    async def test_transcription_selector_validation_before_and_after_setup(self) -> None:
        async with realtime_sdk_connection(create_app(AsyncMock)) as connection:
            await assert_transcription_selector_validation(connection)

    async def test_failed_startup_and_cleanup_leave_the_socket_available_for_retry(self) -> None:
        broken = AsyncMock()
        broken.start.side_effect = RuntimeError("private startup detail")
        broken.close.side_effect = RuntimeError("private cleanup detail")
        healthy = AsyncMock()
        adapters = iter((broken, healthy))
        async with realtime_sdk_connection(create_app(lambda: next(adapters))) as connection:
            await receive_until(connection, "session.created")
            await connection.session.update(session={"type": "realtime"}, event_id="initial-setup")
            error = (await receive_until(connection, "error"))[-1]["error"]
            self.assertEqual((error["code"], error["event_id"]), ("services_not_ready", "initial-setup"))
            self.assertNotIn("private", error["message"])
            await connection.session.update(session={"type": "realtime"}, event_id="retry-setup")
            await receive_until(connection, "session.updated")
            broken.close.assert_awaited_once()
            healthy.start.assert_awaited_once()

    async def test_beta_session_accepts_audio_with_text_and_applies_the_legacy_token_limit(self) -> None:
        model = ScriptedModel(scripted_deltas(llm.ChoiceDelta(content="Ready.")))
        tts = ScriptedTTS()
        native = AgentSession(tts=tts, turn_handling={"turn_detection": "manual"})
        with patch(
            "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services", return_value=(native, model, tts)
        ):
            async with realtime_sdk_connection(create_app(), extra_headers={"OpenAI-Beta": "realtime=v1"}) as conn:
                await receive_until(conn, "session.created", raw=True)
                await conn.send(
                    {
                        "type": "session.update",
                        "session": {"modalities": ["text", "audio"], "max_response_output_tokens": 96},
                    }
                )
                session = (await receive_until(conn, "session.updated", raw=True))[-1]["session"]
                self.assertEqual(session["modalities"], ["audio", "text"])
                self.assertEqual(session["max_response_output_tokens"], 96)
                self.assertEqual(session["model"], "nvidia/nemotron-voice-agent")
                await conn.response.create()
                events = await receive_until(conn, "response.done", raw=True)
                done = ResponseDoneEvent.model_validate(events[-1]).response
                self.assertEqual(done.status, "completed")
                self.assertTrue(any(event["type"] == "response.audio.delta" for event in events))
        self.assertEqual(model.calls[0]["extra_kwargs"]["max_completion_tokens"], 96)

    async def test_beta_session_reports_the_applied_audio_and_turn_settings(self) -> None:
        model = ScriptedModel()
        tts = ScriptedTTS()
        native = AgentSession(tts=tts, turn_handling={"turn_detection": "manual"})
        with patch(
            "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services", return_value=(native, model, tts)
        ):
            async with (
                loopback_server(create_app()) as port,
                AsyncOpenAI(api_key="test", websocket_base_url=f"ws://127.0.0.1:{port}/v1") as client,
                client.beta.realtime.connect(model="nvidia/nemotron-voice-agent") as connection,
                asyncio.timeout(5),
            ):
                created = await connection.recv()
                self.assertIsInstance(created, SessionCreatedEvent)
                self.assertEqual(created.session.input_audio_format, "pcm16")
                self.assertEqual(created.session.output_audio_format, "pcm16")
                self.assertEqual(created.session.turn_detection.type, "server_vad")

                await connection.session.update(
                    session={
                        "voice": "alloy",
                        "input_audio_format": "pcm16",
                        "output_audio_format": "pcm16",
                        "input_audio_transcription": {"model": "whisper-1"},
                        "turn_detection": {"type": "server_vad", "create_response": False, "interrupt_response": False},
                    }
                )
                updated = await connection.recv()
                self.assertIsInstance(updated, SessionUpdatedEvent)
                self.assertEqual(updated.session.voice, "alloy")
                self.assertEqual(tts.voice, "alloy")
                self.assertEqual(updated.session.input_audio_format, "pcm16")
                self.assertEqual(updated.session.output_audio_format, "pcm16")
                self.assertEqual(updated.session.input_audio_transcription.model, "whisper-1")
                self.assertIs(updated.session.turn_detection.create_response, False)
                self.assertIs(updated.session.turn_detection.interrupt_response, False)

                await connection.session.update(session={"turn_detection": None})
                manual = await connection.recv()
                self.assertIsInstance(manual, SessionUpdatedEvent)
                self.assertIsNone(manual.session.turn_detection)

    async def test_invalid_cancel_id_preserves_active_response_and_error_correlation(self) -> None:
        model_started = asyncio.Event()
        release = asyncio.Event()

        async def blocked_reply():
            model_started.set()
            await release.wait()
            yield llm.ChatChunk(id="held", delta=llm.ChoiceDelta(content="This response was cancelled."))

        model = ScriptedModel(blocked_reply(), scripted_deltas(llm.ChoiceDelta(content="Ready.")))
        tts = ScriptedTTS()
        native = AgentSession(tts=tts, turn_handling={"turn_detection": "manual"})
        with patch(
            "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services", return_value=(native, model, tts)
        ):
            async with realtime_sdk_connection(create_app()) as connection:
                await receive_until(connection, "session.created")
                await connection.session.update(session={"type": "realtime", "output_modalities": ["text"]})
                await receive_until(connection, "session.updated")
                await connection.response.create()
                active_id = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                await asyncio.wait_for(model_started.wait(), timeout=3)
                for response_id in (3, "", " ", "resp_stale"):
                    with self.subTest(response_id=response_id):
                        await connection.send(
                            {"type": "response.cancel", "event_id": "cancel-invalid", "response_id": response_id}
                        )
                        events = await receive_until(connection, "error")
                        self.assertEqual([event["type"] for event in events], ["error"])
                        error = events[-1]["error"]
                        self.assertEqual(
                            (error["code"], error["param"], error["event_id"]),
                            ("invalid_value", "response_id", "cancel-invalid"),
                        )
                await connection.response.cancel(response_id=active_id)
                cancelled = (await receive_until(connection, "response.done"))[-1]["response"]
                self.assertEqual((cancelled["id"], cancelled["status"]), (active_id, "cancelled"))
                await connection.response.create()
                recovered = (await receive_until(connection, "response.done"))[-1]["response"]
                self.assertEqual(recovered["status"], "completed")
                self.assertNotEqual(recovered["id"], active_id)

    async def test_native_barge_in_removes_audio_transcript_but_preserves_text_history(self) -> None:
        interrupted = "The first answer has only reached the client as text"
        recovery = "The next answer works."

        async def held_reply():
            yield llm.ChatChunk(id="interrupted", delta=llm.ChoiceDelta(content=interrupted))
            await asyncio.Event().wait()

        for modality, delta_type in (
            ("audio", "response.output_audio_transcript.delta"),
            ("text", "response.output_text.delta"),
        ):
            with self.subTest(modality=modality):
                model = ScriptedModel(held_reply(), scripted_deltas(llm.ChoiceDelta(content=recovery)))
                tts = ScriptedTTS()
                native = AgentSession(tts=tts, turn_handling={"turn_detection": "manual"})
                with patch(
                    "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services",
                    return_value=(native, model, tts),
                ):
                    async with realtime_sdk_connection(create_app()) as connection:
                        await receive_until(connection, "session.created")
                        await connection.session.update(session={"type": "realtime", "output_modalities": [modality]})
                        await receive_until(connection, "session.updated")

                        await connection.response.create()
                        events = await receive_until(connection, delta_type)
                        self.assertEqual(events[-1]["delta"], interrupted)
                        native._update_user_state("speaking")
                        events.extend(await receive_until(connection, "response.done"))
                        self.assertEqual(events[-1]["response"]["status"], "cancelled")
                        self.assertTrue(any(event["type"] == "input_audio_buffer.speech_started" for event in events))
                        self.assertFalse(any(event["type"] == "response.output_audio.delta" for event in events))

                        await connection.response.create()
                        following = await receive_until(connection, "response.done")
                        self.assertEqual(following[-1]["response"]["status"], "completed")
                        heard = any(event["type"] == "response.output_audio.delta" for event in following)
                        self.assertEqual(heard, modality == "audio")
                history = _provider_history(model)[1]
                self.assertEqual({"role": "assistant", "content": interrupted} in history, modality == "text")

    async def test_session_update_and_vad_response_use_one_settings_snapshot(self) -> None:
        for automatic in (True, False):
            with self.subTest(automatic=automatic):
                await self.assert_vad_settings_update(automatic)

    async def assert_vad_settings_update(self, automatic: bool) -> None:
        input_committing = asyncio.Event()
        release_input = asyncio.Event()
        update_started = asyncio.Event()
        release_update = asyncio.Event()
        response_attempted = asyncio.Event()
        model_started = asyncio.Event()
        release_model = asyncio.Event()
        emit = _Session.emit
        clear_audio = LiveKitRealtimeAdapter.clear_audio
        create_response = _Session._create_response

        async def hold_committed_item(session, event, **kwargs):
            if event["type"] == "input_audio_buffer.committed":
                input_committing.set()
                await release_input.wait()
            await emit(session, event, **kwargs)

        async def hold_settings_clear(adapter):
            update_started.set()
            await release_update.wait()
            await clear_audio(adapter)

        async def track_response_entry(session, *args, **kwargs):
            response_attempted.set()
            await create_response(session, *args, **kwargs)

        async def committed_transcript(_adapter, *, generation=None):
            return "The native VAD turn finished."

        async def wait_for_cancel():
            model_started.set()
            await release_model.wait()
            yield llm.ChatChunk(id="held", delta=llm.ChoiceDelta(content="Cancelled reply."))

        model = ScriptedModel(wait_for_cancel(), scripted_deltas(llm.ChoiceDelta(content="The next turn worked.")))
        tts = ScriptedTTS()
        native = AgentSession(tts=tts, turn_handling={"turn_detection": "manual"})
        adapter = LiveKitRealtimeAdapter()
        with (
            patch(
                "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services",
                return_value=(native, model, tts),
            ),
            patch.object(_Session, "emit", hold_committed_item),
            patch.object(_Session, "_create_response", track_response_entry),
            patch.object(LiveKitRealtimeAdapter, "clear_audio", hold_settings_clear),
            patch.object(LiveKitRealtimeAdapter, "_commit_native", committed_transcript),
        ):
            async with realtime_sdk_connection(create_app(lambda: adapter)) as connection, asyncio.timeout(8):
                publishing = None
                try:
                    await receive_until(connection, "session.created")
                    await connection.session.update(session={"type": "realtime", "instructions": "Previous prompt."})
                    await receive_until(connection, "session.updated")

                    publishing = asyncio.create_task(adapter._deliver_vad(None, adapter._input_generation, False, None))
                    await input_committing.wait()
                    await connection.session.update(
                        session={
                            "type": "realtime",
                            "instructions": "New prompt.",
                            "audio": {
                                "input": {
                                    "format": {"type": "audio/pcm", "rate": 16000},
                                    "turn_detection": {"type": "server_vad", "create_response": automatic},
                                },
                                "output": {"format": {"type": "audio/pcm", "rate": 48000}},
                            },
                        }
                    )
                    await update_started.wait()
                    release_input.set()
                    await response_attempted.wait()
                    release_update.set()
                    events = await receive_until(connection, "session.updated", raw=True)
                    self.assertFalse(any(event["type"] == "response.created" for event in events))
                    session = events[-1]["session"]
                    self.assertEqual(session["instructions"], "New prompt.")
                    self.assertEqual(session["audio"]["input"]["format"]["rate"], 16000)
                    self.assertEqual(session["audio"]["output"]["format"]["rate"], 48000)
                    await publishing

                    if not automatic:
                        self.assertFalse(model.calls)
                        await connection.response.create()
                    response_id = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                    await model_started.wait()
                    self.assertEqual(
                        _provider_history(model)[0],
                        [
                            {"role": "system", "content": "New prompt."},
                            {"role": "user", "content": "The native VAD turn finished."},
                        ],
                    )
                    await connection.response.cancel(response_id=response_id)
                    cancelled = (await receive_until(connection, "response.done"))[-1]["response"]
                    self.assertEqual((cancelled["id"], cancelled["status"]), (response_id, "cancelled"))

                    await connection.response.create()
                    recovered = await receive_until(connection, "response.done")
                    self.assertEqual(recovered[-1]["response"]["status"], "completed")
                    self.assertNotEqual(recovered[-1]["response"]["id"], response_id)
                    self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in recovered))
                finally:
                    release_input.set()
                    release_update.set()
                    release_model.set()
                    if publishing is not None:
                        await publishing

    async def test_parallel_tool_policy_validates_updates_and_reaches_provider(self) -> None:
        model = ScriptedModel(scripted_deltas(llm.ChoiceDelta(content="Ready.")))
        tts = ScriptedTTS()
        native = AgentSession(tts=tts, turn_handling={"turn_detection": "manual"})
        with patch(
            "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services", return_value=(native, model, tts)
        ):
            async with realtime_sdk_connection(create_app()) as connection:
                created = (await receive_until(connection, "session.created"))[-1]["session"]
                self.assertNotIn("parallel_tool_calls", created)
                await connection.session.update(session={"type": "realtime", "tools": [TOOL]})
                await receive_until(connection, "session.updated")
                await connection.send(
                    {
                        "type": "session.update",
                        "event_id": "bad-policy",
                        "session": {"parallel_tool_calls": 0},
                    }
                )
                error = (await receive_until(connection, "error"))[-1]["error"]
                self.assertEqual((error["param"], error["event_id"]), ("session.parallel_tool_calls", "bad-policy"))
                await connection.session.update(session={"type": "realtime", "parallel_tool_calls": False})
                updated = (await receive_until(connection, "session.updated"))[-1]["session"]
                self.assertIs(updated["parallel_tool_calls"], False)
                await connection.response.create()
                events = await receive_until(connection, "response.done")
                self.assertEqual(events[-1]["response"]["status"], "completed")
        self.assertIs(model.calls[0]["parallel_tool_calls"], False)

    async def test_completed_audio_truncate_removes_only_the_unheard_history(self) -> None:
        unheard = "The caller has not heard this detail."
        model = ScriptedModel(
            scripted_deltas(llm.ChoiceDelta(content=unheard)),
            scripted_deltas(llm.ChoiceDelta(content="I can start over.")),
        )
        tts = ScriptedTTS()
        native = AgentSession(tts=tts, turn_handling={"turn_detection": "manual"})
        with patch(
            "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services", return_value=(native, model, tts)
        ):
            async with realtime_sdk_connection(create_app()) as connection:
                await assert_playback_history_truncate(connection, unheard)
        second_request = _provider_history(model)[1]
        self.assertFalse(any(row["role"] == "assistant" for row in second_request))
        self.assertEqual([row["role"] for row in second_request], ["user", "user"])

    async def test_native_client_tool_round_matches_the_shared_sdk_contract(self) -> None:
        function = llm.FunctionToolCall(call_id="call-order", name=TOOL_NAME, arguments=json.dumps(TOOL_ARGUMENTS))
        model = ScriptedModel(
            scripted_deltas(llm.ChoiceDelta(tool_calls=[function])),
            scripted_deltas(llm.ChoiceDelta(content="Your order shipped.")),
        )
        tts = ScriptedTTS()
        native = AgentSession(tts=tts, turn_handling={"turn_detection": "manual"})
        with patch(
            "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services", return_value=(native, model, tts)
        ):
            async with realtime_sdk_connection(create_app()) as connection:
                audio = await assert_client_tool_round(connection, lambda: _provider_history(model))
        self.assertEqual(audio[: len(SCRIPTED_AUDIO)], SCRIPTED_AUDIO)
        self.assertFalse(any(audio[len(SCRIPTED_AUDIO) :]))
        self.assertTrue(model.closed)

    async def test_disconnect_closes_the_adapter_while_native_audio_is_backpressured(self) -> None:
        stalled_input = asyncio.Event()
        audio_backpressured = asyncio.Event()
        adapter_closed = asyncio.Event()
        first = LiveKitRealtimeAdapter()
        next_adapter = LiveKitRealtimeAdapter()
        first_model = ScriptedModel()
        next_model = ScriptedModel(scripted_deltas(llm.ChoiceDelta(content="Reconnected.")))
        adapters = iter((first, next_adapter))
        models = iter((first_model, next_model))
        read_audio = AudioInput.__anext__
        wait_for_capacity = first._input._wait_for_change
        close_adapter = first.close

        def create_services(_config, *, detector):
            tts = ScriptedTTS()
            return AgentSession(tts=tts, turn_handling={"turn_detection": "manual"}), next(models), tts

        async def read_native_audio(source):
            if source is first._input:
                await stalled_input.wait()
            return await read_audio(source)

        async def wait_for_input_capacity():
            audio_backpressured.set()
            await wait_for_capacity()

        async def close_first_adapter():
            await close_adapter()
            adapter_closed.set()

        with (
            patch("nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services", create_services),
            patch.object(AudioInput, "__anext__", read_native_audio),
            patch.object(first._input, "_wait_for_change", wait_for_input_capacity),
            patch.object(first, "close", close_first_adapter),
        ):
            async with (
                loopback_server(create_app(lambda: next(adapters))) as port,
                AsyncOpenAI(api_key="test", websocket_base_url=f"ws://127.0.0.1:{port}/v1") as client,
            ):
                try:
                    async with client.realtime.connect(model="nvidia/nemotron-voice-agent") as connection:
                        created = (await receive_until(connection, "session.created"))[-1]["session"]
                        await connection.session.update(session={"type": "realtime"})
                        await receive_until(connection, "session.updated")
                        pcm = base64.b64encode(SCRIPTED_AUDIO * 25).decode()
                        await connection.input_audio_buffer.append(audio=pcm)
                        await asyncio.wait_for(audio_backpressured.wait(), timeout=2)
                        self.assertEqual(len(first._input._frames), 24)

                    await asyncio.wait_for(adapter_closed.wait(), timeout=2)
                    self.assertTrue(first_model.closed)

                    async with client.realtime.connect(model="nvidia/nemotron-voice-agent") as connection:
                        reconnected = (await receive_until(connection, "session.created"))[-1]["session"]
                        self.assertNotEqual(reconnected["id"], created["id"])
                        await connection.session.update(session={"type": "realtime", "output_modalities": ["text"]})
                        await receive_until(connection, "session.updated")
                        await connection.response.create()
                        done = (await receive_until(connection, "response.done"))[-1]["response"]
                        self.assertEqual(done["status"], "completed")
                        self.assertEqual(done["output"][0]["content"][0]["text"], "Reconnected.")
                finally:
                    if not adapter_closed.is_set():
                        await close_adapter()

    async def test_manual_audio_commit_feeds_a_text_only_response(self) -> None:
        answer = "The transcript reached the model."
        transcript = "Is order A-1001 ready?"
        model = ScriptedModel(scripted_deltas(llm.ChoiceDelta(content=answer)))
        tts = ScriptedTTS()
        native = AgentSession(tts=tts, turn_handling={"turn_detection": "manual"})
        native_commit = AsyncMock(return_value=transcript)
        with (
            patch(
                "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services",
                return_value=(native, model, tts),
            ),
            patch.object(native, "commit_user_turn", native_commit),
            patch.object(native, "clear_user_turn", wraps=native.clear_user_turn) as native_clear,
        ):
            async with realtime_sdk_connection(create_app()) as connection:
                await receive_until(connection, "session.created")
                await connection.session.update(
                    session={
                        "type": "realtime",
                        "output_modalities": ["text"],
                        "audio": {
                            "input": {"turn_detection": None, "transcription": {"model": "server-cascade"}},
                        },
                    }
                )
                updated = (await receive_until(connection, "session.updated"))[-1]["session"]
                self.assertEqual(updated["output_modalities"], ["text"])
                self.assertIsNone(updated["audio"]["input"]["turn_detection"])
                prior_text = "I am checking orders."
                await connection.conversation.item.create(
                    item={
                        "id": "item_before_audio",
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": prior_text}],
                    }
                )
                prior = await receive_until(connection, "conversation.item.done")
                self.assertEqual([event["previous_item_id"] for event in prior], [None, None])
                encoded = base64.b64encode(SCRIPTED_AUDIO).decode()
                await connection.input_audio_buffer.append(audio=encoded)
                await connection.input_audio_buffer.clear()
                await receive_until(connection, "input_audio_buffer.cleared")
                await connection.input_audio_buffer.commit(event_id="commit-after-clear")
                error = (await receive_until(connection, "error"))[-1]["error"]
                self.assertEqual(
                    (error["code"], error["event_id"]), ("input_audio_buffer_commit_empty", "commit-after-clear")
                )
                native_clear.assert_called_once()
                native_commit.assert_not_awaited()

                await connection.input_audio_buffer.append(audio=encoded)
                await connection.input_audio_buffer.commit()
                committed = await receive_until(connection, "conversation.item.input_audio_transcription.completed")
                events = [event["type"] for event in committed]
                self.assertEqual(
                    events,
                    [
                        "input_audio_buffer.committed",
                        "conversation.item.added",
                        "conversation.item.done",
                        "conversation.item.input_audio_transcription.completed",
                    ],
                )
                input_item_id = committed[0]["item_id"]
                self.assertEqual([event["previous_item_id"] for event in committed[:3]], ["item_before_audio"] * 3)
                self.assertEqual(committed[-1]["item_id"], input_item_id)
                self.assertEqual(committed[-1]["transcript"], transcript)
                self.assertEqual(committed[2]["item"]["id"], input_item_id)
                self.assertEqual(native._input_sample_rate, 24000)
                native_commit.assert_awaited_once_with(skip_reply=True)
                self.assertEqual(model.calls, [])

                await connection.response.create()
                response = await receive_until(connection, "response.done")
                self.assertEqual(response[-1]["response"]["status"], "completed")
                self.assertFalse(any(event["type"].startswith("response.output_audio") for event in response))
                self.assertEqual(
                    "".join(event["delta"] for event in response if event["type"] == "response.output_text.delta"),
                    answer,
                )
                self.assertEqual(
                    response[-1]["response"]["output"][0]["content"], [{"type": "output_text", "text": answer}]
                )
                self.assertEqual(
                    _provider_history(model),
                    [[{"role": "user", "content": prior_text}, {"role": "user", "content": transcript}]],
                )
        self.assertTrue(model.closed)
