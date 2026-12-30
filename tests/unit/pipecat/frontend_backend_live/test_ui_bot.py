# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107
"""The repository UI bot as its root (``pipeline.py``) runs it: greeting, Realtime clients, whole calls, close."""

import asyncio
import json
import os
import unittest
from contextlib import asynccontextmanager
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import yaml
from pipecat.frames.frames import (
    InputTransportMessageFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.runner.types import RunnerArguments

from nemotron_voice_agent.core.delegation.app import build_core
from nemotron_voice_agent.core.fbl_prompts import FBL_PROMPT_FILE
from nemotron_voice_agent.core.live.server_delegation import ServerDelegation
from nemotron_voice_agent.pipecat.examples.frontend_backend_live import factory, pipeline
from nemotron_voice_agent.pipecat.examples.frontend_backend_live import frontend as frontend_module
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.config_manager.schema import LiveConfig
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.frontend import build_frontend
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.models.endpoints import ExampleCatalog
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.talker import TalkerChat, TalkerTools
from nemotron_voice_agent.pipecat.runtime import server
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import RealtimeInputClearFrame
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.lifecycle import announce_response, finish_response
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.observer import RealtimeLifecycleObserver
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.serializer import RealtimeFrameSerializer
from nemotron_voice_agent.pipecat.shared.audio_recorder import AudioDump
from nemotron_voice_agent.pipecat.shared.pipeline_utils import create_transport
from tests.unit.pipecat import frontend_helpers
from tests.unit.pipecat.cascade_helpers import FakeSTT, chat_adapters, transcript_turns
from tests.unit.pipecat.core_helpers import chunk, tool_fragment
from tests.unit.realtime_provider_fixtures import ProviderTurn, provider_app, sse_chunk
from tests.unit.realtime_sdk import loopback_server, realtime_sdk_connection, receive_until

PROMPTS_FILE = yaml.safe_load(FBL_PROMPT_FILE.read_text(encoding="utf-8"))


class RecordingOutput(frontend_helpers.SpeakingOutput):
    """The transport's output: speaks as :class:`SpeakingOutput` does and keeps each RTVI message the bot sends."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.messages: list[dict] = []

    async def process_frame(self, frame, direction):
        if isinstance(frame, RTVIServerMessageFrame):
            self.messages.append(frame.data)
        await super().process_frame(frame, direction)


class FakeTransport:
    """The bot's RTVI transport: where caller audio enters and reply audio leaves, and its event handlers by name."""

    def __init__(self):
        self.handlers = {}
        self.inbound, self.outbound = IdentityFilter(name="transport in"), RecordingOutput(name="transport out")

    def input(self):
        return self.inbound

    def output(self):
        return self.outbound

    def event_handler(self, name):
        return lambda handler: self.handlers.setdefault(name, handler)


class BotCase(unittest.IsolatedAsyncioTestCase):
    """``pipeline.bot()`` as it runs, on a scripted talker, fake speech and a fake RTVI transport."""

    def setUp(self):
        self.events, self.aggregator_welcome, self.welcome, self.close_fails = [], [], True, False
        self.chat, self.body = frontend_helpers.ScriptedChat(), {"pipeline_mode": "frontend-backend-live"}
        self.frontends, self.running = [], asyncio.Event()
        self.transport, self.stt, self.tts = FakeTransport(), FakeSTT(), frontend_helpers.SentenceTTS()
        config = factory.example_config()
        core = factory.ui_bot_core(config)
        cascade = LiveConfig.model_validate(factory.with_display_label(factory.adapter_block(config), core))
        case = self

        class ScriptedTalker(TalkerChat):
            def create_client(self, api_key=None, base_url=None, **kwargs):
                return case.chat

        class Delegation(frontend_helpers.Port):
            def __init__(self, client):
                super().__init__()

            async def open(self, view):
                case.events.append("delegation opened")

            async def close(self):
                case.events.append("delegation closed")

        async def core_closed():
            case.events.append("core closed")

        class TurnEnd:
            """Stand-in for the turn settings: the whole-call tests' turn detection, noting the welcome."""

            def __init__(self, speech):
                pass

            def user_params(self, welcome):
                case.aggregator_welcome.append(welcome)
                return replace(transcript_turns(), user_turn_stop_timeout=0.3)

        def build(spec, edges):
            built = build_frontend(spec, edges)
            case.frontends.append(built)
            start, close = built.voice.start, built.voice.close

            def started():
                case.events.append("voice started")
                start()

            async def closed():
                case.events.append("voice closed")
                await close()
                if case.close_fails:
                    raise RuntimeError("the voice would not stop")

            built.voice.start, built.voice.close = started, closed
            built.worker.add_event_handler("on_pipeline_started", lambda worker, frame: case.running.set())
            return built

        root = pipeline.BotRoot(cascade, core, config.ui_bot.channel, frontend_helpers.CATALOG)
        self.enterContext(patch.dict(pipeline.LLM_SERVICES, {"json": ScriptedTalker}))
        for name, value in {
            "bot_root": lambda: root,
            "create_transport": AsyncMock(side_effect=lambda runner_args: case.transport),
            "build_stt": lambda body, entry, **kwargs: case.stt,
            "build_tts": lambda body, entry, **kwargs: case.tts,
            "SmartTurn": TurnEnd,
            "build_core": lambda settings, *, endpoints, defaults, observe: SimpleNamespace(aclose=core_closed),
            "core_client": lambda core, **kwargs: "client",
            "ServerDelegation": Delegation,
            "create_audio_recorder": AudioDump,
            "build_frontend": build,
        }.items():
            self.enterContext(patch.object(pipeline, name, value))
        self.enterContext(patch.object(pipeline.examples_registry, "welcome_message_enabled", lambda key: case.welcome))

    async def run_bot(self, during_run=None):
        """Run ``bot()``: ``during_run(frontend)`` plays the call once the pipeline runs, then the client leaves."""
        self.bot_task = asyncio.create_task(pipeline.bot(RunnerArguments(body=dict(self.body))))
        running = asyncio.create_task(self.running.wait())
        done, _ = await asyncio.wait({self.bot_task, running}, timeout=5, return_when=asyncio.FIRST_COMPLETED)
        running.cancel()
        if self.bot_task in done:
            await self.bot_task
        (frontend,) = self.frontends
        try:
            if during_run is not None:
                await during_run(frontend)
        finally:
            if not self.bot_task.done():
                await self.transport.handlers["on_client_disconnected"](self.transport, "client")
            async with asyncio.timeout(10):
                await asyncio.gather(self.bot_task, return_exceptions=True)
        return frontend

    until = staticmethod(frontend_helpers.wait_until)


class GreetingTests(BotCase):
    async def test_a_new_call_reads_the_edited_catalog_with_cached_settings(self):
        catalog = Path(self.enterContext(TemporaryDirectory())) / "prompts.yaml"
        contents = FBL_PROMPT_FILE.read_text(encoding="utf-8")
        catalog.write_text(contents, encoding="utf-8")
        self.enterContext(patch.dict(os.environ, {"PROMPT_FILE_PATH": str(catalog)}))
        pipeline.ui_prompt_layout()
        entries = yaml.safe_load(contents)
        entries["cafe"]["content"] = "Say hello from the refreshed café."
        catalog.write_text(yaml.safe_dump(entries), encoding="utf-8")

        self.body["prompt_key"] = "cafe"
        self.chat.script.append(frontend_helpers.writer_reply("Hello."))

        async def during_run(frontend):
            await frontend.worker.rtvi.set_client_ready()
            await self.until(lambda: self.tts.spoken, "the greeting")

        await self.run_bot(during_run)
        self.assertIn(entries["cafe"]["content"], self.chat.requests[0]["messages"][0]["content"])

    async def test_the_edited_cafe_seed_keeps_the_intro_and_routing_policy(self):
        self.chat.script.extend(
            [
                frontend_helpers.writer_reply("Welcome to Bluebird."),
                frontend_helpers.decision("speak", "I can help with the menu and pickup orders."),
            ]
        )
        talker = f"{PROMPTS_FILE['cafe']['content'].rstrip()}\nKeep the greeting brief."
        self.body.update(system_prompt="detailed thinking off", prompt_key="cafe", prompt_content=talker)
        self.enterContext(patch.dict(os.environ))
        for name in ("PROMPT_FILE_PATH", "PROMPT_SELECTOR"):
            os.environ.pop(name, None)

        async def during_run(frontend):
            await frontend.worker.rtvi.set_client_ready()
            await self.until(lambda: self.tts.spoken, "the greeting")
            await self.until(
                lambda: any(m.get("role") == "assistant" for m in frontend.context.get_messages()), "greeting played"
            )
            await self.stt.propose("What can you do for me?")
            await self.until(lambda: len(self.tts.spoken) == 2, "a capabilities reply")

        frontend = await self.run_bot(during_run)
        self.assertEqual(self.tts.spoken, ["Welcome to Bluebird.", "I can help with the menu and pickup orders."])
        intro = PROMPTS_FILE["agent_prompts"]["Lines"]["intro"]["content"]
        self.assertIn(intro, json.dumps(self.chat.requests[0]["messages"], ensure_ascii=False))
        channel = PROMPTS_FILE["agent_prompts"]["Channel"]["cafe"]["content"].strip()
        self.assertIn(
            f"detailed thinking off\n\n{talker}\n\n{channel}", self.chat.requests[0]["messages"][0]["content"]
        )
        routing = PROMPTS_FILE["agent_prompts"]["Routing"]["cafe"]["content"]
        self.assertNotIn(routing, self.chat.requests[0]["messages"][0]["content"])
        self.assertIn(routing, self.chat.requests[1]["messages"][0]["content"])
        self.assertEqual(self.aggregator_welcome, [True])
        self.assertIn("caller", [message["kind"] for message in frontend.voice.conversation()])

    async def test_with_the_welcome_off_nothing_greets(self):
        self.welcome = False

        async def during_run(frontend):
            await frontend.worker.rtvi.set_client_ready()
            await asyncio.sleep(0.2)

        frontend = await self.run_bot(during_run)
        self.assertEqual((self.tts.spoken, self.chat.requests, self.aggregator_welcome), ([], [], [False]))
        talker = frontend.voice.talker
        self.assertTrue(isinstance(talker, TalkerChat) and not isinstance(talker, TalkerTools))
        self.assertEqual(frontend.voice.routing_format.name, "json_schema")

    async def test_the_selected_model_gives_the_talker_style_and_level(self):
        case = self

        class ScriptedTools(TalkerTools):
            def create_client(self, api_key=None, base_url=None, **kwargs):
                return case.chat

        self.enterContext(patch.dict(pipeline.LLM_SERVICES, {"tools": ScriptedTools}))
        state = pipeline.bot_root()
        first = {**frontend_helpers.FRONT, "id": "local:first", "key": "first"}
        second = {**frontend_helpers.FRONT, "id": "local:second", "key": "second", "response_format": "none"}
        cascade = state.cascade.model_copy(update={"talker_style": {"second": "tools"}})
        root = replace(
            state, cascade=cascade, catalog=ExampleCatalog({**frontend_helpers.CATALOG.offered, "llm": [first, second]})
        )
        self.enterContext(patch.object(pipeline, "bot_root", lambda: root))
        self.body["llm_id"] = "local:second"
        groups = pipeline.ui_prompt_layout(llm_id="local:second")
        keys = [part["key"] for part in groups[0]["parts"] if "key" in part]
        self.assertEqual(
            keys,
            [
                "Cascade.tool_frame_before",
                "Channel.cafe",
                "Cascade.frame_after",
                "Cascade.tool_routing",
                "Cascade.tool_rules",
                "Cascade.decision_cue",
            ],
        )
        self.assertEqual(
            [part["label"] for part in groups[0]["parts"][-3:]],
            [
                "Background tasks, ready results, and any interruption note",
                "Current turn decision",
                "Latest caller input, when present",
            ],
        )
        frontend = await self.run_bot()
        self.assertIs(type(frontend.voice.talker), ScriptedTools)
        self.assertEqual(frontend.voice.routing_format.name, "tools")
        self.assertEqual(frontend.voice.talker.response_format.name, "none")


class RealtimeGreetingTests(BotCase):
    TYPED = {
        "type": "conversation.item.create",
        "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "A large latte."}]},
    }

    def setUp(self):
        super().setUp()
        self.sent, self.serializer = [], RealtimeFrameSerializer()
        self.serializer.set_emit(self.emit)
        self.transport._realtime_serializer = self.serializer
        self.body["protocol"] = "realtime"
        self.chat.script.append(frontend_helpers.writer_reply("Welcome to Bluebird."))

    async def emit(self, event):
        self.sent.append(event)

    async def sends(self, message):
        """Send ``message`` as the client; return the frame the serializer hands the pipeline, or None if refused."""
        return await self.serializer.deserialize(json.dumps(message))

    async def test_typed_text_waits_for_the_greeting_when_it_is_on(self):
        async def during_run(frontend):
            await self.transport.handlers["on_client_connected"](self.transport, "client")
            self.assertIsNone(await self.sends(self.TYPED))
            self.assertIsNone(await self.sends({"type": "response.create"}))
            refused = [event["error"]["code"] for event in self.sent if event["type"] == "error"]
            self.assertEqual(refused, ["item_rejected_pre_intro", "response_create_rejected_pre_intro"])
            await self.until(lambda: self.tts.spoken, "the greeting")
            # The greeting's response is done, as the Realtime observer finishes it once its audio has played.
            await announce_response(self.serializer.conversation, self.emit)
            await finish_response(self.serializer.conversation, self.emit, status="completed")
            self.assertIsNotNone(await self.sends(self.TYPED))

        await self.run_bot(during_run)
        self.assertEqual(self.tts.spoken, ["Welcome to Bluebird."])

    async def test_typed_text_is_taken_at_once_when_the_welcome_is_off(self):
        self.welcome = False

        async def during_run(frontend):
            await self.transport.handlers["on_client_connected"](self.transport, "client")
            self.assertIsNotNone(await self.sends(self.TYPED))

        await self.run_bot(during_run)
        self.assertEqual(self.tts.spoken, [])


class RealtimeBotTests(BotCase):
    @asynccontextmanager
    async def realtime_connection(self, *, session_fields=None):
        self.welcome = False
        registry = server.examples_registry
        example = "frontend-backend-live"
        tts = frontend_helpers.ToneTTS(word_ms=50, stop_frame_timeout_s=0.1)
        with (
            patch.dict(os.environ, {"SERVICE_RECIPE": "single-gpu", "NVIDIA_API_KEY": "test-key"}),
            patch.object(registry, "_SELECTION", registry._parse_selection(example, registry.EXAMPLES)),
            patch.object(pipeline, "create_transport", create_transport),
            patch.object(pipeline, "build_tts", return_value=tts),
            patch.object(server, "_ensure_services_ready_for_connection", AsyncMock()),
            patch.object(server, "_probe_status", return_value="ready"),
            patch(
                "nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway.resolve_realtime_tts_voice",
                return_value=None,
            ),
        ):
            async with realtime_sdk_connection(server.create_app(realtime_only=True)) as connection:
                await receive_until(connection, "session.created")
                fields = session_fields or {}
                await connection.session.update(session={"type": "realtime", **fields})
                updated = (await receive_until(connection, "session.updated", raw=True))[-1]["session"]
                for field in fields.keys() & {"temperature", "max_output_tokens"}:
                    self.assertEqual(updated[field], fields[field])
                yield connection

    @staticmethod
    async def start_response(connection, text):
        await connection.conversation.item.create(
            item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
        )
        await connection.response.create()
        return (await receive_until(connection, "response.created"))[-1]["response"]["id"]

    async def test_realtime_generation_settings_reach_the_native_talker(self):
        reply = "The cafe is open."
        decision = sse_chunk({"content": json.dumps({"action": "speak", "speech": reply})})
        extras = {
            "temperature": 0.1,
            "max_tokens": 200,
            "max_completion_tokens": 300,
            "extra_body": {
                "temperature": 0.45,
                "max_tokens": 400,
                "max_completion_tokens": 500,
                "provider_fixture": "kept",
            },
        }
        create_client = TalkerChat.create_client
        for fields, expected in (
            ({}, (0.45, 400, 500)),
            ({"max_output_tokens": "inf"}, (0.45, 400, 500)),
            ({"temperature": 0.0, "max_output_tokens": 29}, (0.0, 29, None)),
        ):
            with self.subTest(fields=fields):
                self.stt = FakeSTT()
                provider, requests = provider_app(ProviderTurn((decision, sse_chunk({}, "stop"))))
                async with loopback_server(provider) as port:

                    def redirect(service, api_key=None, base_url=None, **kwargs):
                        return create_client(service, api_key=api_key, base_url=f"http://127.0.0.1:{port}/v1", **kwargs)

                    session_fields = {**fields, "nvidia": {"extra_params": json.dumps(extras)}}
                    with (
                        patch.dict(pipeline.LLM_SERVICES, {"json": TalkerChat}),
                        patch.object(TalkerChat, "create_client", redirect),
                    ):
                        async with self.realtime_connection(session_fields=session_fields) as connection:
                            if "temperature" in fields:
                                await connection.send(
                                    {
                                        "type": "session.update",
                                        "event_id": "change-generation",
                                        "session": {"temperature": 0.9, "max_output_tokens": 99},
                                    }
                                )
                                [event] = await receive_until(connection, "error", raw=True)
                                self.assertEqual(event["error"]["code"], "unsupported_live_session_update")
                                self.assertEqual(event["error"]["event_id"], "change-generation")

                            response_id = await self.start_response(connection, "When is the cafe open?")
                            response = (await receive_until(connection, "response.done"))[-1]["response"]
                            self.assertEqual((response["id"], response["status"]), (response_id, "completed"))
                            self.assertEqual(response["output"][0]["content"][0]["transcript"], reply)

                [request] = requests
                self.assertEqual(
                    (request["temperature"], request["max_tokens"], request.get("max_completion_tokens")), expected
                )
                self.assertEqual(request["provider_fixture"], "kept")
                if "temperature" in fields:
                    self.assertNotIn("max_completion_tokens", request)

    async def test_input_clear_discards_buffered_speech_and_releases_the_floor(self):
        discarded = TranscriptionFrame(text="Strawberry cactus", user_id="caller", timestamp="0", finalized=True)
        spoken = "Could you introduce yourself?"
        answer = "I am Remy from Bluebird Cafe."
        self.chat.script.append(frontend_helpers.decision("speak", answer))
        heard_old, cleared = asyncio.Event(), asyncio.Event()

        async with self.realtime_connection() as connection:
            await asyncio.wait_for(self.running.wait(), 3)
            (frontend,) = self.frontends

            @frontend.user_aggregator.event_handler("on_after_process_frame")
            async def processed_input(_aggregator, frame):
                if frame is discarded:
                    heard_old.set()
                elif isinstance(frame, RealtimeInputClearFrame):
                    cleared.set()

            await self.stt.push_frame(ProposedUserStartedSpeakingFrame())
            old = (await receive_until(connection, "input_audio_buffer.speech_started"))[-1]
            await self.stt.push_frame(discarded)
            await asyncio.wait_for(heard_old.wait(), 3)
            self.assertEqual(self.chat.requests, [])
            self.assertTrue(frontend.voice.floor.caller_speaking)

            await connection.input_audio_buffer.clear()
            events = await receive_until(connection, "input_audio_buffer.cleared")
            self.assertNotIn("input_audio_buffer.committed", [event["type"] for event in events])
            await asyncio.wait_for(cleared.wait(), 3)
            await self.until(lambda: not frontend.voice.floor.caller_speaking, "the caller's floor to be released")
            self.assertEqual(self.chat.requests, [])

            await self.stt.push_frame(ProposedUserStartedSpeakingFrame())
            new = (await receive_until(connection, "input_audio_buffer.speech_started"))[-1]
            self.assertNotEqual(old["item_id"], new["item_id"])
            await self.stt.push_frame(TranscriptionFrame(text=spoken, user_id="caller", timestamp="1", finalized=True))
            await self.stt.push_frame(ProposedUserStoppedSpeakingFrame())
            events = await receive_until(connection, "conversation.item.input_audio_transcription.completed")
            transcript = events[-1]
            self.assertEqual((transcript["item_id"], transcript["transcript"]), (new["item_id"], spoken))
            response = (await receive_until(connection, "response.done"))[-1]["response"]
            self.assertEqual(response["status"], "completed")
            self.assertEqual(response["output"][0]["content"][0]["transcript"], answer)
            self.assertEqual(len(self.chat.requests), 1)
            self.assertEqual(self.chat.requests[0]["messages"][-1]["content"], spoken)

    async def test_silent_delegation_completes_and_the_writer_speaks_its_result(self):
        request = "What is on the menu?"
        answer = "The menu has coffee and pastries."
        self.chat.script.extend((frontend_helpers.decision("delegate"), frontend_helpers.writer_reply(answer)))
        async with self.realtime_connection() as connection:
            response_id = await self.start_response(connection, request)
            response = (await receive_until(connection, "response.done"))[-1]["response"]
            self.assertEqual((response["id"], response["status"], response["output"]), (response_id, "completed", []))
            port = self.frontends[0].voice.delegation
            await frontend_helpers.wait_until(lambda: bool(port.inputs), "the backend received the request")
            self.assertEqual(len(port.inputs), 1)
            self.assertIn(request, port.text())
            port.answer("del_1", answer)
            reply = (await receive_until(connection, "response.done"))[-1]["response"]
            self.assertEqual(reply["status"], "completed")
            self.assertNotEqual(reply["id"], response_id)
            self.assertEqual(reply["output"][0]["content"][0]["transcript"], answer)

    async def test_routing_cutoffs_keep_spoken_text_without_delegating(self):
        partial = "Only the first part"
        follow_up = "I am ready for the next question."
        self.chat.script.extend(
            (
                [chunk(f'{{"action":"speak","speech":"{partial}'), chunk(finish="length")],
                [chunk('{"action":"delegate","speech":""}', finish="content_filter")],
                frontend_helpers.decision("speak", follow_up),
            )
        )
        async with self.realtime_connection() as connection:
            response_id = await self.start_response(connection, "Tell me about the menu.")
            events = await receive_until(connection, "response.done")
            response = events[-1]["response"]
            self.assertEqual((response["id"], response["status"]), (response_id, "incomplete"))
            self.assertEqual(response["status_details"]["reason"], "max_output_tokens")
            self.assertEqual(response["output"][0]["content"][0]["transcript"], partial)
            self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))

            response_id = await self.start_response(connection, "Can you check a second thing?")
            events = await receive_until(connection, "response.done")
            response = events[-1]["response"]
            self.assertEqual((response["id"], response["status"]), (response_id, "incomplete"))
            self.assertEqual(response["status_details"]["reason"], "content_filter")
            self.assertEqual(response["output"], [])
            self.assertFalse(any(event["type"] == "response.output_audio.delta" for event in events))

            response_id = await self.start_response(connection, "Are you still there?")
            response = (await receive_until(connection, "response.done"))[-1]["response"]
            self.assertEqual((response["id"], response["status"]), (response_id, "completed"))
            self.assertEqual(response["output"][0]["content"][0]["transcript"], follow_up)
            self.assertEqual(len(self.chat.requests), 3)
            self.assertEqual(self.frontends[0].voice.delegation.inputs, [])

    async def test_automatic_filtered_routing_turn_has_an_owned_incomplete_response(self):
        self.chat.script.extend(([chunk(finish="content_filter")], frontend_helpers.decision("speak", "I hear you.")))
        async with self.realtime_connection() as connection:
            await asyncio.wait_for(self.running.wait(), 3)
            await self.stt.push_frame(ProposedUserStartedSpeakingFrame())
            await receive_until(connection, "input_audio_buffer.speech_started")
            await self.stt.push_frame(
                TranscriptionFrame(text="Can you check the menu?", user_id="caller", timestamp="1", finalized=True)
            )
            await self.stt.push_frame(ProposedUserStoppedSpeakingFrame())
            events = await receive_until(connection, "response.done")
            created = [event["response"]["id"] for event in events if event["type"] == "response.created"]
            response = events[-1]["response"]
            self.assertEqual(created, [response["id"]])
            self.assertEqual(response["status"], "incomplete")
            self.assertEqual(response["status_details"]["reason"], "content_filter")
            self.assertEqual(response["output"], [])

            await self.start_response(connection, "Are you still there?")
            response = (await receive_until(connection, "response.done"))[-1]["response"]
            self.assertEqual(response["status"], "completed")
            self.assertEqual(response["output"][0]["content"][0]["transcript"], "I hear you.")
            self.assertEqual(self.frontends[0].voice.delegation.inputs, [])
            self.assertEqual(len(self.chat.requests), 2)

    async def test_writer_cutoff_keeps_the_verified_result_available_for_playback(self):
        answer = "The menu has coffee and pastries."
        self.chat.script.extend((frontend_helpers.decision("delegate"), [chunk(finish="length")]))
        async with self.realtime_connection() as connection:
            routing_id = await self.start_response(connection, "What is on the menu?")
            response = (await receive_until(connection, "response.done"))[-1]["response"]
            self.assertEqual((response["id"], response["status"]), (routing_id, "completed"))

            port = self.frontends[0].voice.delegation
            await frontend_helpers.wait_until(lambda: bool(port.inputs), "the backend received the request")
            port.answer("del_1", answer)
            events = await receive_until(connection, "response.done")
            response = events[-1]["response"]
            self.assertNotEqual(response["id"], routing_id)
            self.assertEqual(response["status"], "incomplete")
            self.assertEqual(response["status_details"]["reason"], "max_output_tokens")
            self.assertEqual(response["output"][0]["content"][0]["transcript"], answer)
            self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))
            self.assertEqual(len(port.inputs), 1)

    async def test_retired_talker_text_cannot_announce_or_change_the_replacement(self):
        old_stream_end = asyncio.Event()
        old_text_entered, release_old_text = asyncio.Event(), asyncio.Event()
        replacement_entered, release_replacement = asyncio.Event(), asyncio.Event()
        held_observation = None
        original_observe = RealtimeLifecycleObserver._handle_frame
        original_create = self.chat.create
        self.chat.script.extend(
            (
                [
                    chunk('{"action":"speak","speech":"Disca'),
                    old_stream_end,
                    chunk('rded speech."}'),
                    chunk(finish="stop"),
                ],
                frontend_helpers.decision("speak", "The new response."),
            )
        )

        async def observe(observer, frame):
            nonlocal held_observation
            if not isinstance(frame, LLMTextFrame) or frame.text != "Disca" or held_observation is not None:
                await original_observe(observer, frame)
                return

            # Model text can already be in the observer's queue when the provider is cancelled.
            async def deliver_late():
                await release_old_text.wait()
                previously_announced = observer._conversation.output_item_announced
                await original_observe(observer, frame)
                return (
                    frame.metadata.get(REALTIME_RESPONSE_OWNER),
                    previously_announced,
                    observer._conversation.output_item_announced,
                )

            held_observation = asyncio.create_task(deliver_late())
            old_text_entered.set()

        async def create(**kwargs):
            if self.chat.requests:
                replacement_entered.set()
                await release_replacement.wait()
            return await original_create(**kwargs)

        with (
            patch.object(self.chat, "create", create),
            patch.object(RealtimeLifecycleObserver, "_handle_frame", observe),
        ):
            async with self.realtime_connection() as connection:
                try:
                    old_id = await self.start_response(connection, "What is on the menu?")
                    await asyncio.wait_for(old_text_entered.wait(), 3)
                    await connection.response.cancel(response_id=old_id)
                    cancelled = (await receive_until(connection, "response.done"))[-1]["response"]
                    self.assertEqual((cancelled["id"], cancelled["status"]), (old_id, "cancelled"))
                    replacement_id = await self.start_response(connection, "What is your address?")
                    self.assertNotEqual(replacement_id, old_id)
                    await asyncio.wait_for(replacement_entered.wait(), 3)
                    release_old_text.set()
                    self.assertIsNotNone(held_observation)
                    self.assertEqual(await asyncio.wait_for(held_observation, 3), (old_id, False, False))
                    release_replacement.set()
                    result = (await receive_until(connection, "response.done"))[-1]["response"]
                    self.assertEqual((result["id"], result["status"]), (replacement_id, "completed"))
                    self.assertEqual(result["output"][0]["content"][0]["transcript"], "The new response.")
                finally:
                    release_old_text.set()
                    if held_observation is not None:
                        await asyncio.gather(held_observation, return_exceptions=True)
                    old_stream_end.set()
                    release_replacement.set()


class TypedTurnTests(BotCase):
    @staticmethod
    def typed_turn(message_id, text):
        return InputTransportMessageFrame(
            message={"label": "rtvi-ai", "type": "send-text", "id": message_id, "data": {"content": text}}
        )

    async def test_rtvi_text_routes_before_an_interrupted_answer_can_resume(self):
        self.welcome = False
        heard, remaining = "The menu has coffee.", "There are pastries too."
        typed = "Please check my order."
        self.chat.script.extend(
            [
                frontend_helpers.decision("delegate"),
                frontend_helpers.writer_reply(f"{heard} {remaining}"),
                frontend_helpers.decision("speak", "I can help with your order."),
                frontend_helpers.writer_reply(),
            ]
        )

        async def during_run(frontend):
            voice = frontend.voice
            output = self.transport.outbound
            audio_paused = asyncio.Event()
            audio_frames = 0

            def pause_second_sentence(frame):
                nonlocal audio_frames
                if isinstance(frame, TTSAudioRawFrame):
                    audio_frames += 1
                    if audio_frames == 2:
                        audio_paused.set()
                        return True
                return False

            output.pause_at = pause_second_sentence
            output.playing.clear()
            try:
                await self.stt.propose("What is on the menu?")
                await self.until(lambda: voice.delegation.inputs, "the menu delegation")
                voice.delegation.answer("del_1", "The menu has coffee and pastries.")
                await self.until(audio_paused.is_set, "the second sentence's audio paused")
                await self.until(
                    lambda: frontend.assistant_aggregator.aggregation_string() == heard,
                    "the first sentence recorded",
                )
                await frontend.worker.queue_frame(self.typed_turn("typed-turn", typed))
                await self.until(lambda: len(self.chat.requests) >= 3, "the first model request after interruption")
            finally:
                output.playing.set()
            await self.until(lambda: len(self.chat.requests) >= 4, "both the typed turn and result reconsidered")

        frontend = await self.run_bot(during_run)
        typed_request = self.chat.requests[2]["messages"]
        self.assertEqual(typed_request[-1], {"role": "user", "content": typed})
        history = "\n".join(message["content"] for message in typed_request[1:-1])
        self.assertIn(f"assistant: {heard}{frontend.voice.prompts.cut_mark}", history)
        self.assertNotIn(remaining, history)
        self.assertIn(remaining, self.chat.requests[3]["messages"][-1]["content"])

    async def test_rtvi_handles_the_next_message_after_unconfirmed_text_delivery(self):
        self.welcome = False
        first, second = "Please check my order.", "What can you do?"
        self.chat.script.append(frontend_helpers.decision("speak", "I can describe the menu."))
        errors = []
        appends = []
        process_frame = self.stt.process_frame

        async def refuse_first_append(frame, direction):
            if isinstance(frame, LLMMessagesAppendFrame) and frame.messages == [{"role": "user", "content": first}]:
                appends.append(frame)
                raise RuntimeError("Could not forward the text turn")
            await process_frame(frame, direction)

        @self.transport.outbound.event_handler("on_before_process_frame")
        async def record_error(_, frame):
            if isinstance(frame, OutputTransportMessageUrgentFrame) and frame.message.get("type") == "error-response":
                errors.append(frame.message)

        async def during_run(frontend):
            with patch.object(frontend_module, "_TEXT_APPLIED_TIMEOUT_SECONDS", 0):
                await frontend.worker.queue_frame(self.typed_turn("first-turn", first))
                await self.until(lambda: errors and appends, "the unconfirmed delivery response")
            await frontend.worker.queue_frame(self.typed_turn("second-turn", second))
            await self.until(lambda: self.chat.requests, "the second typed turn routed")

        with patch.object(self.stt, "process_frame", refuse_first_append):
            await self.run_bot(during_run)
        self.assertEqual(len(appends), 1)
        self.assertEqual([error["id"] for error in errors], ["first-turn"])
        self.assertIn("Could not confirm delivery of the text turn", errors[0]["data"]["error"])
        self.assertEqual(len(self.chat.requests), 1)
        messages = self.chat.requests[0]["messages"]
        self.assertEqual(messages[-1], {"role": "user", "content": second})
        self.assertNotIn(first, json.dumps(messages))


class CloseTests(BotCase):
    async def test_the_voice_delegation_and_core_close_once_in_order(self):
        for how in ("finished", "cancelled", "the voice fails to close"):
            with self.subTest(how):
                self.events.clear()
                self.frontends, self.running, self.transport = [], asyncio.Event(), FakeTransport()
                self.close_fails = how == "the voice fails to close"

                async def during_run(frontend, how=how):
                    if how == "cancelled":
                        self.bot_task.cancel()
                    else:
                        await frontend.worker.cancel()

                await self.run_bot(during_run)
                self.assertEqual(self.events.count("voice closed"), 1)
                self.assertEqual(self.events[-3:], ["voice closed", "delegation closed", "core closed"])
                if how == "finished":
                    self.assertEqual(self.events[:2], ["delegation opened", "voice started"])


class BotCallTests(BotCase):
    def setUp(self):
        super().setUp()
        self.welcome, self.backend = False, frontend_helpers.ScriptedChat()

        def core(settings, *, endpoints, defaults, observe):
            return build_core(
                settings, endpoints=endpoints, defaults=defaults, adapters=chat_adapters(self.backend), observe=observe
            )

        for name, value in {
            "build_core": core,
            "core_client": factory.core_client,
            "ServerDelegation": ServerDelegation,
        }.items():
            self.enterContext(patch.object(pipeline, name, value))

    def cards(self) -> dict:
        """Return each delegation's newest task card, by its task id."""
        messages = self.transport.outbound.messages
        return {data["task_id"]: data for data in messages if data.get("type") == "agent-task-update"}

    async def test_each_cafe_order_runs_the_cafes_tool_and_shows_its_card(self):
        edit = "A browser session's extra instruction."
        overrides = {"Channel.cafe": edit, "Cascade.answer": "Keep this reply short.", "Backend.cafe": "Take orders."}
        self.body["prompt_overrides"] = overrides
        first, second = asyncio.Event(), asyncio.Event()
        worded = "One large latte is in your cart, five ninety-seven with tax."
        self.chat.script += [
            frontend_helpers.decision("delegate", "Let me add that."),
            frontend_helpers.writer_reply(worded),
            frontend_helpers.decision("delegate", "One moment."),
            frontend_helpers.writer_reply("Your Matcha is ordered."),
        ]
        arguments = '{"action":"add","item_id":"lat","size":"large"}'
        commentary = "Private worker state: apply this cart change to the current task."
        result = "Added one large Latte. Your total is $5.97 with tax."
        detail = "Subtotal $5.50 plus $0.47 tax."
        self.backend.script += [
            [
                chunk(commentary, tool_calls=[tool_fragment(0, "call_1", "manage_cart", arguments)]),
                chunk(finish="tool_calls"),
            ],
            first,
            [chunk(json.dumps({"speak": result, "display": detail}), finish="stop")],
            second,
            [chunk('{"speak":"Ordered one Matcha.","display":null}', finish="stop")],
        ]

        def heard(frontend) -> list[str]:
            return [m["content"] for m in frontend.context.get_messages() if m["role"] == "assistant"]

        async def during_run(frontend):
            await self.stt.propose("A large latte, please.")
            await self.until(lambda: self.tts.spoken, "the first lead-in")
            first.set()
            await self.until(lambda: len(heard(frontend)) == 2, "the first answer heard")
            await self.stt.propose("One Matcha, please.")
            await self.until(lambda: len(self.tts.spoken) == 3, "the second lead-in")
            second.set()
            await self.until(lambda: len(heard(frontend)) == 4, "the second answer heard")
            await self.until(
                lambda: [card["status"] for card in self.cards().values()] == ["done", "done"], "both cards completed"
            )

        frontend = await self.run_bot(during_run)
        self.assertEqual(self.tts.spoken, ["Let me add that.", worded, "One moment.", "Your Matcha is ordered."])
        tool_result = next(m for m in self.backend.requests[1]["messages"] if m["role"] == "tool")
        self.assertEqual(json.loads(tool_result["content"])["status"], "added")
        self.assertIn(commentary, json.dumps(self.backend.requests[1]["messages"]))
        self.assertNotIn(commentary, str(self.chat.requests))
        self.assertNotIn(commentary, json.dumps(self.transport.outbound.messages))
        system = self.chat.requests[0]["messages"][0]["content"]
        self.assertIn(edit, system)
        writer_system = self.chat.requests[1]["messages"][0]["content"]
        self.assertIn(overrides["Cascade.answer"], writer_system)
        worker_system = self.backend.requests[0]["messages"][0]["content"]
        self.assertTrue(worker_system.startswith(f"{overrides['Backend.cafe']}\n\n{edit}"))
        relay = self.chat.requests[1]["messages"][-1]["content"]
        self.assertIn(result, relay)
        self.assertNotIn(detail, relay)
        self.assertEqual(list(self.cards().values())[0]["detail"], detail)
        self.assertEqual(heard(frontend), self.tts.spoken)
        updates = [data for data in self.transport.outbound.messages if data.get("type") == "agent-task-update"]
        for key, card in self.cards().items():
            phases = (
                update["status"]
                for update in updates
                if update["task_id"] == key and update["status"] not in {"applying", "queued"}
            )
            self.assertEqual(
                [phase for phase, _ in groupby(phases)],
                ["planning", "running", "waiting_result", "done"],
            )
            self.assertEqual([worker["status"] for worker in card["workers"]], ["answered"])
        self.assertEqual(
            [(card["query"], card["status"], card["response"]) for card in self.cards().values()],
            [
                ("A large latte, please.", "done", result),
                ("One Matcha, please.", "done", "Ordered one Matcha."),
            ],
        )

    async def test_a_finished_turn_and_its_latency_reach_the_client(self):
        self.chat.script.append(frontend_helpers.decision("speak", "Earl Grey it is."))

        async def during_run(frontend):
            await self.stt.push_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))
            await self.stt.propose("A pot of Earl Grey.")
            await self.until(lambda: len(self.transport.outbound.messages) >= 4, "the turn's messages")

        await self.run_bot(during_run)
        sent = self.transport.outbound.messages
        kinds = ["user-turn-finalized", "user-bot-latency", "metric-group", "latency-breakdown"]
        self.assertEqual([data["type"] for data in sent], kinds)
        self.assertEqual((sent[0]["transcript"], sent[2]["group_id"]), ("A pot of Earl Grey.", "turn-1"))


class BotRootTests(unittest.TestCase):
    def test_the_ui_bot_reads_the_cascade_block_with_the_label(self):
        pipeline.bot_root.cache_clear()
        self.addCleanup(pipeline.bot_root.cache_clear)
        with (
            patch.object(pipeline.ExampleCatalog, "read", return_value=frontend_helpers.CATALOG),
            patch.object(pipeline, "frontend_adapters", return_value={"cascade": frontend_helpers.StubAdapter}),
        ):
            state = pipeline.bot_root()
        self.assertEqual(state.cascade.slot, "llm")
        self.assertEqual(state.cascade.display_label, state.core.delegation.display_label)
