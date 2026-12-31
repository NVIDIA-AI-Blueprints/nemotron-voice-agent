# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107
"""Exercise the LiveKit frontend turn/result boundary with model and playback test doubles."""

import asyncio
import json
import logging
from collections import deque
from contextlib import aclosing, asynccontextmanager
from dataclasses import replace
from itertools import count
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from livekit.agents import APIConnectionError, llm, tts
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic import ValidationError

from nemotron_voice_agent.core.catalog import load_catalog
from nemotron_voice_agent.core.delegation.items import dialogue_items
from nemotron_voice_agent.core.delegation_contract import CALLER_CONTEXT, MAX_TRANSCRIPT_CHARS, WORK_PROVENANCE_KEY
from nemotron_voice_agent.core.fbl_decision_models import AudioDecisionEndpoint, TextDecisionEndpoint
from nemotron_voice_agent.core.fbl_delegations import Ending
from nemotron_voice_agent.core.fbl_ownership import OwnerView
from nemotron_voice_agent.core.fbl_prompts import load_prompts
from nemotron_voice_agent.core.fbl_requests import message_tokens
from nemotron_voice_agent.core.fbl_settings import ContextConfig
from nemotron_voice_agent.core.text_decision_client import ChoiceAnswer, TextDecisionClient, TextDecisionResult
from nemotron_voice_agent.core.work_provenance import Attribution, Binding, OwnerState, Provenance, encode_provenance
from nemotron_voice_agent.livekit.examples.frontend_backend_live import backend, completions, pipeline, room
from nemotron_voice_agent.livekit.examples.frontend_backend_live import frontend as implementation
from nemotron_voice_agent.livekit.examples.generic_assistant.config import load_config
from nemotron_voice_agent.livekit.examples.generic_assistant.scenarios import get_scenario
from nemotron_voice_agent.livekit.shared.audio_decision import DialogDCNTurnDetector


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("memory", "compact_at", 0.75),
        ("delegation", "progress_after_seconds", 2.0),
        ("delegation", "progress_max_per_delegation", 2),
        ("speech", "interrupt_min_words", 2),
    ],
)
def test_livekit_rejects_unused_frontend_settings(monkeypatch, section, field, value):
    config = {**backend.example_config(), "frontend": {"cascade": {section: {field: value}}}}
    monkeypatch.setattr(backend, "example_config", lambda: config)

    with pytest.raises(ValidationError, match=field):
        backend.frontend_settings()


def test_livekit_reads_supported_frontend_settings(monkeypatch):
    cascade = {
        "memory": {"context_tokens": 8_000},
        "delegation": {"app_wait_seconds": None},
        "speech": {"pause_check_in_seconds": 12.0},
    }
    config = {**backend.example_config(), "frontend": {"cascade": cascade}}
    monkeypatch.setattr(backend, "example_config", lambda: config)

    settings = backend.frontend_settings()

    assert settings["memory"].context_tokens == 8_000
    assert settings["delegation_settings"].app_wait_seconds is None
    assert settings["speech_hold"].pause_check_in_seconds == 12.0


class Model:
    def __init__(self):
        self.replies = deque()
        self.calls = []

    async def complete(self, *, messages, **options):
        context = llm.ChatContext()
        for message in messages:
            context.add_message(role=message["role"], content=message["content"])
        self.calls.append((context, options))
        reply = self.replies.popleft()
        if options["stream"] and not isinstance(reply, (str, tuple)):
            return reply
        text, finish_reason = reply if isinstance(reply, tuple) else (reply, "stop")
        if options["stream"]:
            return model_stream(((text, finish_reason),))
        return ChatCompletion(
            id="writer",
            object="chat.completion",
            created=0,
            model=options["model"],
            choices=[{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
        )

    async def aclose(self):
        pass


@asynccontextmanager
async def model_stream(parts, *, resume=None, waiting=None, closed=None):
    async def chunks():
        for index, (text, finish) in enumerate(parts):
            if index and resume is not None:
                waiting.set()
                await resume.wait()
            yield ChatCompletionChunk(
                id="routing",
                object="chat.completion.chunk",
                created=0,
                model="test",
                choices=[{"index": 0, "delta": {"content": text}, "finish_reason": finish}],
            )

    async with aclosing(chunks()) as stream:
        try:
            yield stream
        finally:
            if closed is not None:
                closed.set()


class NativeSpeech:
    def __init__(self, number, modality="text"):
        self.id = str(number)
        self.input_details = SimpleNamespace(modality=modality)
        self.chat_items = []
        self.interrupted = False
        self._done = asyncio.Event()
        self._callbacks = []

    def add_done_callback(self, callback):
        self._callbacks.append(callback)

    def interrupt(self, *, force=False):
        self.interrupted = True

    def done(self):
        return self._done.is_set()

    def finish(self, text, *, interrupted=False, accepted_audio=True, on_item=None):
        self.interrupted |= interrupted
        if text:
            metrics = {"started_speaking_at": 0.0} if accepted_audio else {}
            item = llm.ChatMessage(role="assistant", content=[text], metrics=metrics, interrupted=self.interrupted)
            self.chat_items.append(item)
            if on_item is not None:
                on_item(item)
        for callback in self._callbacks:
            callback(self)
        self._done.set()

    async def wait_for_playout(self):
        await self._done.wait()

    def exception(self):
        return None


class Session:
    def __init__(self, **options):
        self.options = options
        self.llm, self.tts = options["llm"], options["tts"]
        self.user_state = self.agent_state = "listening"
        self.utterances = asyncio.Queue()
        self.number = count()
        self.handlers = {}
        self.current_speech = None

    def on(self, name, callback):
        self.handlers[name] = callback

    async def start(self, agent, **options):
        self.agent = agent

    async def aclose(self):
        pass

    def say(self, text):
        handle = NativeSpeech(next(self.number))
        self.current_speech = handle
        self.handlers["speech_created"](SimpleNamespace(source="say", speech_handle=handle))
        self.utterances.put_nowait((text, handle))
        return handle


class Work:
    reports_events = True
    acknowledgement_delay_ms = 0

    def __init__(self):
        self.inputs = []
        self.open_calls = 0
        self.settled = []

    def listen(self, listener):
        self.listener = listener

    def begin_caller_turn(self):
        self.open_calls += 1

        def settle(*, routing_failed=False):
            self.open_calls -= 1
            self.settled.append(routing_failed)

        return settle

    async def delegate(self, items):
        self.inputs.append(items)
        return f"job-{len(self.inputs)}"


@pytest.fixture
def voice(monkeypatch, request):
    model = Model()
    monkeypatch.setattr(pipeline, "AgentSession", Session)
    monkeypatch.setattr(pipeline, "build_llm", lambda _, *, client: model)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=model.complete)), close=model.aclose
    )
    client.with_options = lambda **_: client
    monkeypatch.setattr(pipeline, "AsyncOpenAI", lambda **_: client)
    monkeypatch.setattr(pipeline, "build_stt", lambda _: object())
    monkeypatch.setattr(pipeline, "build_tts", lambda *_: object())
    monkeypatch.setattr(pipeline.silero.VAD, "load", lambda: object())
    return pipeline.build_frontend(
        load_config("server"),
        Work(),
        instructions="Take inventory questions.",
        text_decision=getattr(request, "param", None),
    )


async def route(voice, words, result=None):
    message = llm.ChatMessage(role="user", content=[words])
    history = voice.agent.chat_ctx.copy()
    await voice.agent.on_user_turn_completed(history, message)
    assert voice.delegation.open_calls == 1
    history.items.append(message)
    if result is not None:
        voice.model.replies.append(result)
    return [speech async for speech in voice.agent.llm_node(history, [], None)]


@pytest.mark.parametrize(
    "voice", [TextDecisionEndpoint("http://decision/v1", "test-decision", "backchannel", 0.95, 0.3)], indirect=True
)
def test_text_decision_waits_only_without_open_work(voice, monkeypatch):
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer("route", 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        try:
            assert await route(voice, "Check inventory", '{"action":"delegate","speech":""}') == []
            assert probe.await_count == 1
            probe.return_value = TextDecisionResult({"turn_action": ChoiceAnswer("backchannel", 0.99)}, 1)
            assert await route(voice, "Yes, change the quantity", '{"action":"delegate","speech":""}') == []
            assert probe.await_count == 1
            assert len(voice.delegation.inputs) == 2
            voice.worknote.ended("job-1")
            voice.worknote.ended("job-2")
            voice.reader.open.clear()
            assert await route(voice, "Uh-huh", '{"action":"delegate","speech":""}') == []
            assert probe.await_count == 2
            assert len(voice.delegation.inputs) == 2
            assert voice.delegation.settled == [False, False, False]

            history = voice.agent.chat_ctx.copy()
            for words in ("Check whether order A-1 shipped", "Okay"):
                message = llm.ChatMessage(role="user", content=[words])
                await voice.agent.on_user_turn_completed(history, message)
                history.items.append(message)
            voice.model.replies.clear()
            voice.model.replies.append('{"action":"delegate","speech":""}')
            assert [word async for word in voice.agent.llm_node(history, [], None)] == []
            assert probe.await_count == 2
            assert len(voice.delegation.inputs) == 3
            assert voice.delegation.settled == [False, False, False, False, False]
        finally:
            await voice.aclose()

    asyncio.run(exercise())


ROUTE_DECISION = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 0.3)


@pytest.mark.parametrize("voice", [ROUTE_DECISION], indirect=True)
def test_text_route_distinguishes_active_acknowledgment_from_approval(voice, monkeypatch):
    probe = AsyncMock(
        side_effect=[
            None,
            TextDecisionResult({"turn_action": ChoiceAnswer("wait", 0.99)}, 1),
            TextDecisionResult({"turn_action": ChoiceAnswer("delegate", 0.99)}, 1),
        ]
    )
    monkeypatch.setattr(TextDecisionClient, "decide", probe)
    delegate = voice.delegation.delegate

    async def delegate_with_receipt(items):
        delegation_id = await delegate(items)
        publish(
            voice,
            delegation_id,
            {"type": "response.created", "response": {"id": delegation_id, "status": "in_progress"}},
        )
        return delegation_id

    monkeypatch.setattr(voice.delegation, "delegate", delegate_with_receipt)

    async def exercise():
        try:
            assert await route(voice, "Check inventory", '{"action":"delegate","speech":""}') == []
            voice.agent._chat_ctx.add_message(role="assistant", content="I will check the inventory.")
            assert await route(voice, "Okay, got it") == []
            assert len(voice.model.calls) == len(voice.delegation.inputs) == 1
            assert voice.worknote.open()

            voice.agent._chat_ctx.add_message(role="assistant", content="Should I change the quantity?")
            approval = '{"action":"delegate","speech":"","lead_in":"I will update it."}'
            assert await route(voice, "Yes", approval) == ["I will update it."]
            assert len(voice.model.calls) == len(voice.delegation.inputs) == 2
            assert "Yes" in voice.delegation.inputs[-1][0]["content"][0]["text"]
            assert voice.delegation.settled == [False, False, False]
            for index, preceding in ((1, "I will check the inventory."), (2, "Should I change the quantity?")):
                state = probe.await_args_list[index].kwargs["state"]
                assert state["work_open"]
                assert any(preceding in item["content"] for item in state["routing_messages"])
            assert voice.model.calls[-1][1]["response_format"]["json_schema"]["schema"]["properties"]["action"][
                "enum"
            ] == ["delegate"]
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("voice", [ROUTE_DECISION], indirect=True)
@pytest.mark.parametrize(
    ("selected", "worded", "expected", "handoffs"),
    [
        ("speak", "speak", ["I am still checking."], 0),
        ("speak", "delegate", ["I can help."], 0),
        ("delegate", "speak", [], 1),
    ],
)
def test_text_route_wording_cannot_change_the_selected_action(voice, monkeypatch, selected, worded, expected, handoffs):
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer(selected, 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        try:
            text = "I am still checking." if worded == "speak" else ""
            body = json.dumps({"action": worded, "speech": text, "lead_in": "", "hold_speech": None})
            reply = model_stream([(body[:-2], None), (body[-2:], "stop")])
            voice.model.replies.append(reply)
            if selected == "speak" and worded != selected:
                voice.model.replies.append('{"action":"speak","speech":"I can help."}')
            assert await route(voice, "Are you still checking?") == expected
            assert voice.delegation.settled == [False]
            assert len(voice.delegation.inputs) == handoffs
            probe.assert_awaited_once()
            assert len(voice.model.calls) == (2 if selected == "speak" and worded != selected else 1)
            schema = voice.model.calls[0][1]["response_format"]["json_schema"]["schema"]
            ordinary = voice.routing_format["json_schema"]["schema"]
            assert schema == {
                **ordinary,
                "properties": {
                    **ordinary["properties"],
                    "action": {**ordinary["properties"]["action"], "enum": [selected]},
                },
            }
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("voice", [ROUTE_DECISION], indirect=True)
@pytest.mark.parametrize("structured", [True, False])
def test_text_route_empty_speech_retries_the_ordinary_talker_once(voice, monkeypatch, structured):
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer("speak", 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)
    if not structured:
        voice.routing_format = None
    timeout_at = asyncio.timeout_at
    deadlines = []

    def record_deadline(deadline):
        deadlines.append(deadline)
        return timeout_at(deadline)

    monkeypatch.setattr(implementation.asyncio, "timeout_at", record_deadline)

    async def exercise():
        try:
            voice.model.replies.append('{"action":"speak","speech":"","lead_in":"","hold_speech":null}')
            reply = '{"action":"delegate","speech":"","lead_in":"I will check.","hold_speech":null}'
            assert await route(voice, "How many are left?", reply) == ["I will check."]
            probe.assert_awaited_once()
            assert len(voice.delegation.inputs) == 1
            assert voice.delegation.settled == [False]
            assert len(set(deadlines)) == 1
            (selected, selected_options), (ordinary, ordinary_options) = voice.model.calls
            selected_prompt = selected.items[0].raw_text_content
            ordinary_prompt = ordinary.items[0].raw_text_content
            assert voice.instructions in selected_prompt
            assert "Choose the action in this order" not in selected_prompt
            assert "Choose the action in this order" in ordinary_prompt
            assert all(
                "Routing policy for the following caller turn" not in (item.raw_text_content or "")
                for item in selected.items
            )
            assert selected.items[-1].raw_text_content == ordinary.items[-1].raw_text_content == "How many are left?"
            if structured:
                assert selected_options["response_format"]["json_schema"]["schema"]["required"] == [
                    "action",
                    "speech",
                    "lead_in",
                    "hold_speech",
                ]
                assert ordinary_options["response_format"] == voice.routing_format
            else:
                assert "response_format" not in selected_options
                assert "response_format" not in ordinary_options
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("voice", [ROUTE_DECISION], indirect=True)
@pytest.mark.parametrize("released", [True, False])
def test_text_route_failure_leaves_released_speech_or_newer_turn_alone(voice, monkeypatch, released):
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer("speak", 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        resume, waiting, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        prefix = '{"action":"speak","speech":"' + ("I can check." if released else "")
        reply = model_stream([(prefix, None), ('"}', "length")], resume=resume, waiting=waiting, closed=closed)
        try:
            async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
                routed = tasks.create_task(route(voice, "Check the stock.", reply))
                await waiting.wait()
                if not released:
                    voice._user_input_transcribed(SimpleNamespace(is_final=True, transcript="Check something else."))
                resume.set()
            assert routed.result() == (["I can check."] if released else [])
            assert closed.is_set()
            probe.assert_awaited_once()
            assert len(voice.model.calls) == 1
            assert voice.delegation.settled == [True]
            assert not voice.delegation.inputs
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("voice", [ROUTE_DECISION], indirect=True)
def test_text_route_delivers_a_result_that_arrives_during_classification(voice, monkeypatch):
    async def exercise():
        started, release = asyncio.Event(), asyncio.Event()

        async def classify(_client, *, state, **_):
            if not state["work_open"]:
                return None
            started.set()
            await release.wait()
            return TextDecisionResult({"turn_action": ChoiceAnswer("wait", 0.99)}, 1)

        monkeypatch.setattr(TextDecisionClient, "decide", classify)
        answer = "There are six bags left."
        try:
            assert await route(voice, "Check inventory", '{"action":"delegate","speech":""}') == []
            await voice.start()
            async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
                reply = tasks.create_task(route(voice, "Okay, got it", '{"action":"wait","speech":""}'))
                await started.wait()
                publish(voice, "job-1", message(answer))
                voice.model.replies.append(answer)
                assert voice.session.utterances.empty()
                release.set()

            assert reply.result() == []
            spoken, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert spoken == answer
            handle.finish(spoken)
            assert voice._playback[-1]["recorded_sentence_prefix"] == answer
            assert len(voice.delegation.inputs) == 1
            assert voice.delegation.settled == [False, False]
            normal_route = voice.model.calls[1][1]["response_format"]
            assert set(normal_route["json_schema"]["schema"]["properties"]["action"]["enum"]) == {
                "speak",
                "wait",
                "delegate",
            }
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("voice", [ROUTE_DECISION], indirect=True)
@pytest.mark.parametrize(
    ("selected", "update"),
    [
        ("speak", "before_speech"),
        ("delegate", "before_speech"),
        ("delegate", "provider_close"),
        ("speak", "after_speech"),
    ],
    ids=["stale-speech", "stale-delegation", "result-at-stream-close", "speech-already-streaming"],
)
def test_text_route_keeps_worker_results_that_arrive_during_wording(voice, monkeypatch, selected, update):
    classification = TextDecisionResult({"turn_action": ChoiceAnswer(selected, 0.99)}, 1)
    probe = AsyncMock(side_effect=[None, classification])
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        resume, waiting, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        answer = "There are six bags left."
        started_speech = update == "after_speech"
        question = (
            "Start another lookup only if the first is pending. If it finished, tell me the result."
            if selected == "delegate"
            else "Are you still checking?"
        )
        wording = json.dumps({"action": selected, "speech": "Let me check." if selected == "speak" else ""})
        parts = [(wording[:-2], None), (wording[-2:], "stop")]
        if not started_speech:
            parts.insert(0, ("", None))

        def publish_answer():
            assert not voice.worknote.answer_ready()
            publish(voice, "job-1", message(answer))
            publish(voice, "job-1", {"type": "response.completed", "response": {"id": "job-1", "status": "completed"}})
            assert "job-1" not in voice.reader.open
            assert voice.worknote.answer_ready()
            assert voice.session.utterances.empty()

        @asynccontextmanager
        async def reply():
            async with model_stream(parts, resume=resume, waiting=waiting, closed=closed) as stream:
                yield stream
            if update == "provider_close":
                publish_answer()

        try:
            assert await route(voice, "Check inventory", '{"action":"delegate","speech":""}') == []
            await voice.start()
            async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
                routed = tasks.create_task(route(voice, question, reply()))
                await waiting.wait()
                if update != "provider_close":
                    publish_answer()
                if not started_speech:
                    voice.model.replies.append('{"action":"wait","speech":""}')
                voice.model.replies.append(answer)
                resume.set()

            assert closed.is_set()
            assert routed.result() == (["Let me check."] if started_speech else [])
            assert len(voice.delegation.inputs) == 1
            assert probe.await_count == 2
            assert voice.delegation.settled == [False, False]
            if not started_speech:
                ordinary, options = voice.model.calls[2]
                assert options["response_format"] == voice.routing_format
                assert ordinary.items[-1].raw_text_content == question
                assert any(
                    voice.prompts.work_texts.ready_results in (item.raw_text_content or "") for item in ordinary.items
                )
            spoken, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert spoken == answer
            handle.finish(spoken)
            assert voice._playback[-1]["recorded_sentence_prefix"] == answer
            assert len(voice.model.calls) == (3 if started_speech else 4)
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "voice", [TextDecisionEndpoint("http://decision/v1", "test-decision", "backchannel", 0.95, 1)], indirect=True
)
@pytest.mark.parametrize(
    ("classification", "update"),
    [("route", "context"), ("backchannel", "context"), ("backchannel", "speech"), ("backchannel", "commit")],
    ids=["route-with-context", "stale-backchannel-with-context", "caller-interrupts", "newer-caller-turn"],
)
def test_text_decision_rechecks_caller_turn_after_wait(voice, monkeypatch, classification, update):
    async def exercise():
        started, release = asyncio.Event(), asyncio.Event()

        async def classify(**_):
            started.set()
            await release.wait()
            return TextDecisionResult({"turn_action": ChoiceAnswer(classification, 0.99)}, 1)

        probe = AsyncMock(side_effect=classify)
        monkeypatch.setattr(TextDecisionClient, "decide", probe)
        question = "How many bags are left?"
        note = "Check inventory at the main store."
        try:
            async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
                reply = tasks.create_task(route(voice, question, '{"action":"delegate","speech":""}'))
                await started.wait()
                await voice.append_thinking(note)
                if update == "speech":
                    voice.session.user_state = "speaking"
                    voice._user_state_changed(SimpleNamespace(new_state="speaking"))
                elif update == "commit":
                    voice.caller_committed("next-turn", "Actually, check shoes instead.")
                release.set()

            assert reply.result() == []
            probe.assert_awaited_once()
            assert voice.delegation.settled == [update != "context"]
            if update == "context":
                assert len(voice.delegation.inputs) == 1
                ((context, _),) = voice.model.calls
                assert any(note in (item.raw_text_content or "") for item in context.items)
                assert context.items[-1].raw_text_content == question
            else:
                assert not voice.delegation.inputs
                assert not voice.model.calls
                assert ("next-turn" in voice._pending_caller_turns) == (update == "commit")
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_blank_app_instruction_does_not_interrupt(voice):
    async def run():
        instructions = voice.frontend_history()["prompt"]
        revision = voice._turn_revision
        try:
            await voice.append_instructions(" \t\n")
            assert voice._app_turn is None
            assert voice._turn_revision == revision
            assert voice.frontend_history()["prompt"] == instructions
        finally:
            await voice.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("app_context_arrives", [False, True])
def test_app_instruction_keeps_a_delayed_acknowledgement_until_idle(voice, monkeypatch, app_context_arrives):
    async def run():
        idle_requested, idle = asyncio.Event(), asyncio.Event()

        def generate_reply():
            voice.session.agent_state = "thinking"

        async def wait_for_idle():
            idle_requested.set()
            await idle.wait()
            voice.session.agent_state = "listening"

        monkeypatch.setattr(voice.session, "interrupt", AsyncMock(), raising=False)
        monkeypatch.setattr(voice.session, "generate_reply", generate_reply, raising=False)
        monkeypatch.setattr(voice.session, "wait_for_idle", wait_for_idle, raising=False)
        voice.delegation.reports_events = False
        voice.delegation.acknowledgement_delay_ms = 30
        await voice.start()
        try:
            ack = "I’ll check stock."
            decision = json.dumps({"action": "delegate", "speech": "", "lead_in": ack})
            assert await route(voice, "How many bags are left?", decision) == []
            pending = voice._acknowledgements["job-1"]
            await voice.append_instructions("Use the updated stock labels.")
            await asyncio.wait_for(idle_requested.wait(), 1)
            assert voice.session.utterances.empty()
            if app_context_arrives:
                await voice.append_thinking("The app is already handling the request.")
            idle.set()
            await asyncio.wait_for(pending, 1)
            if app_context_arrives:
                assert voice.session.utterances.empty()
            else:
                spoken, handle = voice.session.utterances.get_nowait()
                assert spoken == ack
                handle.finish(spoken)
        finally:
            await voice.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("error_type", "replace_ack"),
    [(RuntimeError, False), (ValueError, False), (ValueError, True)],
    ids=["session-closing", "unexpected-error", "replacement"],
)
def test_delayed_acknowledgement_handles_speech_failures(voice, monkeypatch, caplog, error_type, replace_ack):
    async def run():
        error = error_type("Could not speak the acknowledgment.")
        ack = "I'll check stock."
        replacement = None

        def fail_say(_):
            nonlocal replacement
            if replace_ack:
                voice.delegation.acknowledgement_delay_ms = 60_000
                voice._acknowledgement("job-1", ack, voice._ack_revision)
                replacement = voice._acknowledgements["job-1"]
            raise error

        say = Mock(side_effect=fail_say)
        monkeypatch.setattr(voice.session, "say", say)
        caplog.set_level(logging.DEBUG, logger=implementation.__name__)
        voice.delegation.reports_events = False
        voice.delegation.acknowledgement_delay_ms = 1
        try:
            decision = json.dumps({"action": "delegate", "speech": "", "lead_in": ack})
            assert await route(voice, "How many bags are left?", decision) == []
            pending = voice._acknowledgements["job-1"]
            finished = asyncio.Event()
            pending.add_done_callback(lambda _: finished.set())
            await asyncio.wait_for(finished.wait(), 1)

            say.assert_called_once_with(ack)
            assert voice.session.utterances.empty()
            assert len(voice.delegation.inputs) == 1
            assert voice._acknowledgements == ({"job-1": replacement} if replace_ack else {})
            unexpected_errors = [
                record
                for record in caplog.records
                if record.levelno >= logging.WARNING and record.exc_info and record.exc_info[1] is error
            ]
            if error_type is RuntimeError:
                assert pending.result() is None
                assert not unexpected_errors
            else:
                assert len(unexpected_errors) == 1
        finally:
            await voice.aclose()

    asyncio.run(run())


def message(text, *, phase="final_answer", item_id="item-1"):
    return {
        "type": "response.output_item.done",
        "item": {"id": item_id, "type": "message", "phase": phase, "status": "completed", "content": text},
    }


def publish(voice, delegation_id, event):
    reader = voice.reader
    watched = reader.open.get(delegation_id)
    if event["type"] != "response.created" and (watched is None or watched.response is None):
        reader.on_delegation_event(
            delegation_id,
            {"type": "response.created", "response": {"id": delegation_id, "status": "in_progress"}},
        )
    reader.on_delegation_event(delegation_id, event)


def test_direct_live_media_keeps_caller_audio_during_the_first_reply(voice):
    direct = pipeline.build_frontend(load_config("server"), Work(), instructions="Answer callers.", direct_media=True)
    assert voice.session.options["aec_warmup_duration"] is implementation.NOT_GIVEN
    assert direct.session.options["aec_warmup_duration"] is None


@pytest.mark.parametrize("direct_media", [False, True])
def test_opt_in_audio_decision_uses_the_native_turn_detector_slot(voice, direct_media):
    assert voice.session.options["turn_handling"] == {"preemptive_generation": {"enabled": False}}
    frontend = pipeline.build_frontend(
        load_config("server"),
        Work(),
        instructions="Answer callers.",
        direct_media=direct_media,
        audio_decision=AudioDecisionEndpoint("http://dialog:8610", 0.8),
    )
    handling = frontend.session.options["turn_handling"]
    assert handling["preemptive_generation"] == {"enabled": False}
    assert isinstance(handling["turn_detection"], DialogDCNTurnDetector)


def test_native_cafe_model_requests_include_channel_policy(voice, monkeypatch):
    async def exercise():
        client = SimpleNamespace(
            create_conversation=AsyncMock(return_value={"id": "cafe-conversation"}),
            delete_conversation=AsyncMock(return_value={"deleted": True}),
            aclose=AsyncMock(),
        )
        monkeypatch.setattr(room, "create_core", lambda *_args, **_kwargs: client)
        monkeypatch.setenv("LIVEKIT_FRONTEND_BACKEND", "1")
        original = load_prompts()
        updated = replace(original, entries={**original.entries, "cafe": {"content": "Edited café instructions."}})
        catalogs = iter((original, updated))
        monkeypatch.setattr(room, "load_prompts", lambda: next(catalogs))
        shutdown = []
        scenario = get_scenario("cafe")
        assert get_scenario("cafe").instructions == "Edited café instructions."
        cafe = await scenario.prepare_frontend(
            SimpleNamespace(add_shutdown_callback=shutdown.append),
            load_config("server"),
            instructions=scenario.instructions,
            voice=None,
            emit=lambda *_args, **_kwargs: None,
        )
        try:
            history = llm.ChatContext()
            history.add_message(role="user", content="What's in my cart?")
            voice.model.replies.append('{"action":"wait","speech":""}')
            async for _ in cafe.route(history):
                pass
            context, _ = voice.model.calls[-1]
            instructions = context.items[0].raw_text_content
            assert scenario.instructions in instructions
            assert instructions.count(original.preset_routing("cafe")) == 1

            answer = "Your cart total is $10.04."
            await cafe.start()
            voice.model.replies.append(answer)
            publish(cafe, "job-1", message(answer))
            text, handle = await asyncio.wait_for(cafe.session.utterances.get(), 1)
            handle.finish(text)
            writer_context, _ = voice.model.calls[-1]
            writer_instructions = writer_context.items[0].raw_text_content
            assert scenario.instructions in writer_instructions
            channel = original.text("Channel", "cafe")
            assert instructions.count(channel) == 1
            assert writer_instructions.count(channel) == 1
        finally:
            await shutdown[0]("end of test")

    asyncio.run(exercise())


def test_native_room_publishes_task_updates_before_and_after_handoff_confirmation(voice, monkeypatch):
    async def exercise():
        client = SimpleNamespace(
            create_conversation=AsyncMock(return_value={"id": "cafe-conversation"}),
            delete_conversation=AsyncMock(return_value={"deleted": True}),
            aclose=AsyncMock(),
        )
        observers, events, shutdown = [], [], []

        def create_core(_recipe, *, cafe, observe):
            assert cafe
            observers.append(observe)
            return client

        monkeypatch.setattr(room, "create_core", create_core)
        monkeypatch.setenv("LIVEKIT_FRONTEND_BACKEND", "1")
        scenario = get_scenario("cafe")
        cafe = await scenario.prepare_frontend(
            SimpleNamespace(add_shutdown_callback=shutdown.append),
            load_config("server"),
            instructions=scenario.instructions,
            voice=None,
            emit=lambda kind, **fields: events.append({"type": kind, **fields}),
        )
        observe = observers[0]

        async def delegate(_items):
            observe("im.routing.started", delegation_ids=["job-1"])
            observe("im.task.state", source_delegation_id="job-1", task_id="worker-1", brief="Menu", state="running")
            observe("im.task.state", source_delegation_id="job-1", task_id="worker-2", brief="", state="queued")
            observe("im.decision.accepted", sources=["job-1"])
            publish(cafe, "job-1", message("Checking the menu", phase="commentary"))
            return "job-1"

        try:
            cafe.delegation.delegate = delegate
            cafe.caller_turns.append((1, "What pastries are available?"))
            assert await cafe._delegate() == "job-1"
            observe("im.task.state", source_delegation_id="job-1", task_id="worker-2", brief="", state="running")
            show = {
                "id": "display-1",
                "type": "mcp_call",
                "server_label": cafe.display_label,
                "status": "completed",
                "output": "Croissant\nMuffin",
            }
            publish(cafe, "job-1", {"type": "response.output_item.done", "item": show})
            publish(cafe, "job-1", message("We have croissants and muffins.", item_id="answer-1"))
            publish(cafe, "job-1", message("Repeated delivery", item_id="answer-1"))
            publish(cafe, "job-1", {"type": "response.completed", "response": {"id": "job-1"}})
            observe("im.routing.started", delegation_ids=["job-1", "job-2"])
            publish(cafe, "job-2", {"type": "response.incomplete", "response": {"id": "job-2", "status": "cancelled"}})
            observe("im.routing.unresolved", delegation_ids=["job-3"])
            cafe.display.ended("job-3", Ending.ANSWERED)
            cafe.display.ended("job-4", Ending.HANDED_OVER)

            assert all(event["type"] == "task_update" for event in events)
            assert [event["status"] for event in events if event["task_id"] == "job-1" and "status" in event] == [
                "planning",
                "waiting_result",
                "done",
            ]
            assert [event["worker"] for event in events if "worker" in event] == [
                {"id": "worker-1", "label": "Menu", "status": "running"},
                {"id": "worker-2", "label": "Worker 2", "status": "queued"},
                {"id": "worker-2", "label": "Worker 2", "status": "running"},
            ]
            assert [event["request"] for event in events if "request" in event] == ["What pastries are available?"]
            assert [event["progress"] for event in events if "progress" in event] == ["Checking the menu"]
            assert [event["result"] for event in events if "result" in event] == [
                {"id": "display-1", "kind": "display", "text": "Croissant\nMuffin"},
                {"id": "answer-1", "kind": "answer", "text": "We have croissants and muffins."},
            ]
            assert events[-3:] == [
                {"type": "task_update", "task_id": "job-2", "status": "cancelled"},
                {"type": "task_update", "task_id": "job-3", "status": "failed"},
                {"type": "task_update", "task_id": "job-4", "status": "handed_over"},
            ]
        finally:
            await shutdown[0]("end of test")

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("finish_reason", "content", "rewritten"),
    [
        ("stop", "Thursday costs $20.", True),
        ("stop", "The literal text is <think> in this example.", True),
        ("stop", '{"speak":"Thursday costs $20.","display":null}', False),
        ("length", "Thursday costs $20.", False),
        ("content_filter", "Thursday costs $20.", False),
    ],
)
def test_writer_uses_full_worker_result_on_incomplete_completion(voice, finish_reason, content, rewritten):
    async def exercise():
        worker_answer = "Thursday costs $20. Friday costs $25. Which day would you like?"
        handoff = '{"action":"delegate","speech":""}'
        assert await route(voice, "What are both prices?", handoff) == []
        await voice.start()
        try:
            voice.model.replies.append((content, finish_reason))
            publish(voice, "job-1", message(worker_answer))
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == (content if rewritten else worker_answer)
            handle.finish(text)
            (receipt,) = voice._playback
            assert receipt["complete_conveyance"]
            assert receipt["recorded_sentence_prefix"] == text
            assert voice.session.utterances.empty()
            assert len(voice.delegation.inputs) == 1
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("finish_reason", ["stop", "length", "interrupted", "interrupted-no-words"])
def test_writer_streams_into_native_speech_and_settles_only_valid_output(voice, finish_reason):
    async def exercise():
        handoff = '{"action":"delegate","speech":""}'
        worker_answer = "Thursday costs $20. Friday costs $25."
        first_words = "Thursday costs $20."
        tail = " Friday costs $25."
        assert await route(voice, "What are both prices?", handoff) == []
        await voice.start()
        try:
            interrupted = finish_reason.startswith("interrupted")
            resume, waiting, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
            voice.model.replies.append(
                model_stream(
                    [(first_words, None), (tail, "stop" if interrupted else finish_reason)],
                    resume=resume,
                    waiting=waiting,
                    closed=closed,
                )
            )
            publish(voice, "job-1", message(worker_answer))
            source, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert await asyncio.wait_for(anext(source), 1) == first_words
            assert not closed.is_set()
            assert [item.text for item in voice._pending] == [worker_answer]

            next_words = asyncio.create_task(anext(source))
            await asyncio.wait_for(waiting.wait(), 1)
            if interrupted:
                if finish_reason == "interrupted":
                    voice.session.user_state = "speaking"
                    voice.session.handlers["user_state_changed"](SimpleNamespace(new_state="speaking"))
                next_words.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await next_words
            else:
                resume.set()
                if finish_reason == "stop":
                    assert await asyncio.wait_for(next_words, 1) == tail
                    with pytest.raises(StopAsyncIteration):
                        await anext(source)
                else:
                    with pytest.raises(StopAsyncIteration):
                        await asyncio.wait_for(next_words, 1)
            assert closed.is_set()
            delivered = worker_answer if finish_reason == "stop" else first_words
            if finish_reason == "interrupted-no-words":
                delivered = ""
            handle.finish(
                delivered,
                interrupted=interrupted,
                on_item=voice.agent._chat_ctx.insert,
            )
            receipt = voice._playback[-1]
            assert receipt["recorded_sentence_prefix"] == delivered
            assert receipt["complete_conveyance"] == (finish_reason == "stop")
            if finish_reason == "stop":
                assert not voice._pending
            else:
                voice.session.user_state = "listening"
                voice.session.handlers["user_state_changed"](SimpleNamespace(new_state="listening"))
                await asyncio.sleep(0)
                assert [item.text for item in voice._pending] == [worker_answer]
                assert voice.session.utterances.empty()
                assert await route(voice, "And Friday?", '{"action":"wait","speech":""}') == []
                voice.model.replies.append(tail.strip())
                spoken, continuation = await asyncio.wait_for(voice.session.utterances.get(), 1)
                assert spoken == tail.strip()
                writer_context, _ = voice.model.calls[-1]
                assert any(
                    item.role == "assistant" and item.raw_text_content == first_words for item in writer_context.items
                ) == bool(delivered)
                assert worker_answer in writer_context.items[-1].raw_text_content
                continuation.finish(spoken)
                assert not voice._pending
        finally:
            if (handle := voice.session.current_speech) is not None and not handle.done():
                handle.finish("")
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("unfinished", [False, True])
def test_trusted_tool_receipt_plays_without_writer_and_replaces_old_cart(voice, unfinished):
    async def exercise():
        receipt = "Your pickup order B B 42 has been placed."
        independent = "Blueberry muffins are available."
        await route(voice, "Show my cart.", '{"action":"delegate","speech":""}')
        await route(voice, "Place my order.", '{"action":"delegate","speech":""}')
        ownership = voice.reader.ownership
        ownership.bindings.update(
            cart=Binding("cart", "owner-cart", 0),
            order=Binding("order", "owner-order", 0, predecessors=("cart",), predecessor_items=("cart-summary",)),
        )
        ownership.owners.update(
            {
                "owner-cart": OwnerView(0, OwnerState(("cart",), settled=("cart",))),
                "owner-order": OwnerView(0, OwnerState(("order",), settled=("order",))),
            }
        )
        ownership.transports.update({"owner-cart": "job-1", "owner-order": "job-2"})
        ownership.request_sources["order"] = frozenset(("job-2",))
        voice.worknote.sync_ownership(ownership)
        voice._pending.append(
            implementation.Result(
                "job-1",
                "cart-summary",
                "Would you like to place this order?",
                Attribution("cart", "owner-cart", 0),
                unfinished=unfinished,
            )
        )
        voice.ready(
            implementation.ReadyResult(
                "job-2", "receipt", receipt, attribution=Attribution("order", "owner-order", 0, verbatim=True)
            )
        )
        voice.ready(implementation.ReadyResult("separate", "menu", independent))
        voice.model.replies.append(independent)
        await voice.start()
        try:
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == receipt
            handle.finish(text)
            assert len(voice.model.calls) == 2
            assert voice._playback[-1]["results"][0]["item_id"] == "receipt"
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == independent
            handle.finish(text)
            assert "Would you like to place this order?" not in voice.model.calls[-1][0].items[-1].raw_text_content
            assert not voice._pending
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_committed_receipt_survives_handover_while_speech_is_held(voice):
    async def exercise():
        await voice.start()
        try:
            voice._set_speech_hold(True)
            ownership = voice.reader.ownership
            branch = "checkout"
            voice.worknote.confirm(voice.worknote.reserve("Place the order."), "job-1")
            ownership.transports["owner-1"] = "job-1"
            ownership.bindings[branch] = Binding(branch, "owner-1", 0)
            ownership.owners["owner-1"] = OwnerView(0, OwnerState((branch,), pending=True))
            ownership.request_sources[branch] = frozenset(("job-1",))
            voice.worknote.sync_ownership(ownership)
            attribution = Attribution(branch, "owner-1", 0, verbatim=True)
            stale = implementation.ReadyResult(
                "job-1", "proposal", "Should I place your order?", attribution=attribution
            )
            receipt = implementation.ReadyResult(
                "job-1",
                "receipt",
                "Your pickup order has been placed.",
                attribution=replace(attribution, committed=True),
            )
            for result in (stale, receipt):
                voice.worknote.answered(result.delegation_id, attribution=result.attribution, item_id=result.item_id)
                voice.ready(result)

            voice.worknote.confirm(voice.worknote.reserve("Check that order."), "job-2")
            ownership.transports["owner-2"] = "job-2"
            ownership.bindings[branch] = Binding(branch, "owner-2", 1)
            ownership.owners["owner-2"] = OwnerView(1, OwnerState((branch,), pending=True))
            ownership.request_sources[branch] = frozenset(("job-1", "job-2"))
            voice.worknote.sync_ownership(ownership)
            voice.work_binding(branch, "job-2")
            await asyncio.sleep(0)
            assert voice.session.utterances.empty()

            voice._set_speech_hold(False)
            voice.work_binding(branch, "job-2")
            text, speech = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == receipt.speak
            speech.finish(text)
            assert voice._playback[-1]["results"] == [
                {"delegation_id": "job-1", "item_id": "receipt", "branch_ref": branch}
            ]
            assert not voice._pending
            assert not voice.model.calls
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("endpoint", ["catalog", "catalog_prompt_only", "custom"])
def test_talker_routes_the_committed_caller_turn_and_never_speaks_json(voice, endpoint):
    if endpoint == "custom":
        config = load_config(
            "server",
            env={"LIVEKIT_UI_CUSTOM_ENDPOINTS": "1"},
            choices={"llm": {"custom": {"base_url": "http://localhost:8000/v1", "model_id": "custom/model"}}},
        )
        voice = pipeline.build_frontend(config, Work(), instructions="Take inventory questions.")
    elif endpoint == "catalog_prompt_only":
        catalog = load_catalog()
        catalog["server"]["llm"]["nemotron-lightning"]["response_format"] = "none"
        config = load_config("server", env={}, catalog=catalog)
        voice = pipeline.build_frontend(config, Work(), instructions="Take inventory questions.")

    async def exercise():
        assert await route(
            voice, "How many are left?", '{"action":"delegate","speech":"","lead_in":"I will check."}'
        ) == ["I will check."]
        assert voice.session.options["turn_handling"]["preemptive_generation"] == {"enabled": False}
        assert voice.delegation.inputs[0][0][CALLER_CONTEXT]["caller_turns"] == [(0, "How many are left?")]
        assert voice.delegation.open_calls == 0
        assert voice.delegation.settled == [False]
        context, options = voice.model.calls[0]
        assert context.items[-1].raw_text_content == "How many are left?"
        assert "Choose the action in this order" in context.items[0].raw_text_content
        if endpoint == "catalog":
            assert options["response_format"]["type"] == "json_schema"
        else:
            assert "response_format" not in options
        assert options["stream"] is (endpoint == "catalog")

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("finish_reason", "work_open"), [("stop", False), ("length", False), ("length", True), (None, False)]
)
def test_talker_streams_only_direct_speech_before_completion(voice, finish_reason, work_open):
    async def exercise():
        if work_open:
            await route(voice, "Check the stock.", '{"action":"delegate","speech":""}')
            assert voice.worknote.open()
        prefix = voice.lines.holding.split(",", maxsplit=1)[0] + "," if work_open else "Hello there."
        history = llm.ChatContext()
        turn = history.add_message(role="user", content="Say a few words.")
        await voice.agent.on_user_turn_completed(history, turn)
        resume, waiting, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        voice.model.replies.append(
            model_stream(
                [
                    ('{"action":"speak","speech":' + json.dumps(prefix)[:-1], None),
                    (' How can I help?"}', finish_reason),
                ],
                resume=resume,
                waiting=waiting,
                closed=closed,
            )
        )
        async with aclosing(voice.agent.llm_node(history, [], None)) as reply:
            assert await asyncio.wait_for(anext(reply), 1) == prefix
            assert voice.delegation.open_calls == 1
            assert not closed.is_set()
            resume.set()
            assert [text async for text in reply] == ([" How can I help?"] if finish_reason == "stop" else [])
        assert closed.is_set()
        assert voice.delegation.settled[-1] == (finish_reason != "stop")
        assert len(voice.delegation.inputs) == int(work_open)

    asyncio.run(exercise())


@pytest.mark.parametrize("stalled", [False, True])
def test_talker_deadline_includes_provider_retries(voice, monkeypatch, stalled):
    monkeypatch.setattr(
        implementation, "DEFAULT_API_CONNECT_OPTIONS", replace(completions.DEFAULT_API_CONNECT_OPTIONS, timeout=0.25)
    )

    async def exercise():
        if stalled:
            await route(voice, "Check the stock.", '{"action":"delegate","speech":""}')
            assert voice.worknote.open()
        voice.routing_format = None
        attempts = 0
        cancelled = asyncio.Event()

        async def respond(request):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(503, headers={"retry-after-ms": "1"})
            if stalled:
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            result = await voice.model.complete(**json.loads(request.content))
            return httpx.Response(200, json=result.model_dump())

        client = AsyncOpenAI(
            base_url="https://model.invalid/v1",
            api_key="test",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )
        monkeypatch.setattr(voice.completions, "_client", client)
        try:
            reply = await asyncio.wait_for(
                route(voice, "Are you there?", '{"action":"speak","speech":"I am here."}'), 1
            )
            assert reply == ([voice.lines.holding] if stalled else ["I am here."])
            assert attempts == 2
            assert cancelled.is_set() == stalled
            assert len(voice.delegation.inputs) == int(stalled)
            assert voice.delegation.settled == ([False, True] if stalled else [False])
            assert voice.delegation.open_calls == 0
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("paused_consumer", [False, True])
def test_talker_deadline_closes_a_stream_after_releasing_speech(voice, monkeypatch, paused_consumer):
    timeout = 0.05
    monkeypatch.setattr(
        implementation, "DEFAULT_API_CONNECT_OPTIONS", replace(completions.DEFAULT_API_CONNECT_OPTIONS, timeout=timeout)
    )

    async def exercise():
        history = llm.ChatContext()
        turn = history.add_message(role="user", content="Say a few words.")
        await voice.agent.on_user_turn_completed(history, turn)
        waiting, closed = asyncio.Event(), asyncio.Event()
        voice.model.replies.append(
            model_stream(
                [('{"action":"speak","speech":"Hello there.', None), (' More words."}', "stop")],
                resume=asyncio.Event(),
                waiting=waiting,
                closed=closed,
            )
        )
        try:
            async with aclosing(voice.agent.llm_node(history, [], None)) as reply:
                assert await anext(reply) == "Hello there."
                assert voice.delegation.open_calls == 1
                if paused_consumer:
                    await asyncio.sleep(2 * timeout)
                assert [part async for part in reply] == []
            assert waiting.is_set() != paused_consumer
            assert closed.is_set()
            assert not voice.delegation.inputs
            assert voice.delegation.settled == [True]
            assert voice.delegation.open_calls == 0
        finally:
            await voice.aclose()

    asyncio.run(asyncio.wait_for(exercise(), 1))


def test_barge_in_closes_the_open_routing_stream_and_releases_dispatch(voice):
    async def exercise():
        history = llm.ChatContext()
        turn = history.add_message(role="user", content="Say a few words.")
        await voice.agent.on_user_turn_completed(history, turn)
        waiting, closed = asyncio.Event(), asyncio.Event()
        voice.model.replies.append(
            model_stream(
                [('{"action":"speak","speech":"Hello there.', None), (' More words."}', "stop")],
                resume=asyncio.Event(),
                waiting=waiting,
                closed=closed,
            )
        )
        async with aclosing(voice.agent.llm_node(history, [], None)) as reply:
            assert await asyncio.wait_for(anext(reply), 1) == "Hello there."
            tail = asyncio.create_task(anext(reply))
            await asyncio.wait_for(waiting.wait(), 1)
            voice._user_state_changed(SimpleNamespace(new_state="speaking"))
            tail.cancel()
            with pytest.raises(asyncio.CancelledError):
                await tail
        assert closed.is_set()
        assert voice.delegation.settled == [True]
        assert voice._routing == 0

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "text",
    [
        '{"other":{"action":"speak","speech":"Draft words.',
        '{"action":"wait","action":"speak","speech":"Draft words.',
        '{"action":"speak","speech":"Draft words."}\n{"action":"delegate","speech":"',
    ],
)
def test_talker_only_streams_the_top_level_routing_speech(text):
    assert not completions._direct_speech_prefix(text)


@pytest.mark.parametrize("action", ["delegate", "wait"])
def test_talker_dispatches_only_after_the_stream_finishes(voice, action):
    async def exercise():
        history = llm.ChatContext()
        turn = history.add_message(role="user", content="Check or wait.")
        await voice.agent.on_user_turn_completed(history, turn)
        resume, waiting = asyncio.Event(), asyncio.Event()
        start = json.dumps({"action": action, "speech": "Internal text."})[:-1]
        voice.model.replies.append(
            model_stream(
                [(start, None), (', "lead_in": "I will check.", "hold_speech": true}', "stop")],
                resume=resume,
                waiting=waiting,
            )
        )
        async with aclosing(voice.agent.llm_node(history, [], None)) as reply:
            output = asyncio.create_task(anext(reply, None))
            await asyncio.wait_for(waiting.wait(), 1)
            assert not output.done()
            assert voice.delegation.open_calls == 1
            assert not voice.delegation.inputs
            assert not voice._held
            resume.set()
            assert await asyncio.wait_for(output, 1) == ("I will check." if action == "delegate" else None)
        assert len(voice.delegation.inputs) == (1 if action == "delegate" else 0)
        assert voice._held == (action == "wait")
        assert voice.delegation.settled == [False]
        voice._cancel_speech_check_in()

    asyncio.run(exercise())


def test_talker_does_not_act_on_one_of_multiple_decisions(voice):
    async def exercise():
        try:
            await route(voice, "Please check the stock.", '{"action":"delegate","speech":""}')
            await route(voice, "Please wait.", '{"action":"wait","speech":"","hold_speech":true}')
            reply = '{"action":"wait","speech":"","hold_speech":false}\n{"action":"delegate","speech":""}'
            assert await route(voice, "Still checking.", reply) == []
            assert voice._held
            assert len(voice.delegation.inputs) == 1
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_writer_failure_withholds_raw_answer_from_before_the_latest_input(voice):
    async def exercise():
        handoff = '{"action":"delegate","speech":""}'
        settled = asyncio.Event()
        voice.worknote.on_settled = settled.set
        await route(voice, "How much is Thursday?", handoff)
        publish(voice, "job-1", message("Thursday costs twenty dollars."))
        await route(voice, "Skip Thursday. I only want Friday.", handoff)
        voice.model.replies.append(("Thursday costs", "length"))
        await voice.start()
        try:
            await asyncio.wait_for(settled.wait(), 1)
            assert voice.session.utterances.empty()
            (omitted,) = voice._playback
            assert omitted["playback_state"] == "not_conveyed"
            assert omitted["results"] == [{"delegation_id": "job-1", "item_id": "item-1"}]

            voice.model.replies.append(("Friday costs", "length"))
            publish(voice, "job-2", message("Friday costs twenty-five dollars."))
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == "Friday costs twenty-five dollars."
            handle.finish(text)
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_writer_failure_withholds_interrupted_wording_after_a_caller_correction(voice):
    async def exercise():
        heard = "Thursday is available."
        unfinished = "The hours are nine to five."
        answer = f"{heard} {unfinished}"
        await route(voice, "Tell me the Thursday hours.", '{"action":"delegate","speech":""}')
        voice.model.replies.append(answer)
        publish(voice, "job-1", message(answer))
        await voice.start()
        try:
            _, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            voice.session.user_state = "speaking"
            voice.session.handlers["user_state_changed"](SimpleNamespace(new_state="speaking"))
            handle.finish(heard, interrupted=True)
            assert [item.text for item in voice._pending] == [unfinished]

            settled = asyncio.Event()
            voice.worknote.on_settled = settled.set
            voice.session.user_state = "listening"
            await route(voice, "Skip the hours.", '{"action":"speak","speech":"Okay."}')
            voice.model.replies.append(("The hours are", "length"))
            await asyncio.wait_for(settled.wait(), 1)
            assert voice.session.utterances.empty()
            (played,) = voice._playback
            assert played["recorded_sentence_prefix"] == heard
            assert not played["complete_conveyance"]
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "unusable_reply",
    [
        "unusable output",
        ('{"action":"wait","speech":"","hold_speech":false}', "length"),
        ('{"action":"wait","speech":"","hold_speech":false}', "content_filter"),
    ],
)
def test_unusable_routing_does_not_release_a_speech_hold_or_steer_open_work(voice, unusable_reply):
    async def exercise():
        try:
            assert await route(voice, "Please check the stock.", "unusable output") == []
            assert len(voice.delegation.inputs) == 1
            assert await route(voice, "One moment.", '{"action":"wait","speech":"","hold_speech":true}') == []
            assert await route(voice, "Are you there?", unusable_reply) == []
            assert voice._held
            assert len(voice.delegation.inputs) == 1
            assert await route(voice, "Go ahead.", '{"action":"wait","speech":"","hold_speech":false}') == []
            assert not voice._held
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_caller_turn_aborted_before_model_routing_releases_dispatch(voice):
    async def exercise():
        message = llm.ChatMessage(role="user", content=["Hold on."])
        await voice.agent.on_user_turn_completed(voice.agent.chat_ctx, message)
        assert voice.delegation.open_calls == 1
        unrelated = NativeSpeech(1, modality="audio")
        voice.session.handlers["speech_created"](SimpleNamespace(source="say", speech_handle=unrelated))
        unrelated.finish("Here is an update.")
        assert voice.delegation.open_calls == 1
        handle = NativeSpeech(2, modality="audio")
        voice.session.handlers["speech_created"](SimpleNamespace(source="generate_reply", speech_handle=handle))
        handle.finish("", interrupted=True)
        assert voice.delegation.open_calls == 0
        assert voice.delegation.settled == [True]

    asyncio.run(exercise())


def test_final_transcript_holds_pending_speech_before_and_during_routing(voice):
    async def exercise():
        voice.delegation.begin_caller_turn = None
        await voice.start()
        try:
            voice.session.user_state = "speaking"
            voice.session.handlers["user_input_transcribed"](SimpleNamespace(is_final=True, transcript="Stop."))
            publish(voice, "job-1", message("An earlier answer."))
            voice.session.user_state = "listening"
            voice.session.handlers["user_state_changed"](SimpleNamespace(new_state="listening"))
            await asyncio.sleep(0)
            assert not voice.model.calls

            turn = llm.ChatMessage(role="user", content=["Stop."])
            history = voice.agent.chat_ctx.copy()
            await voice.agent.on_user_turn_completed(history, turn)
            await asyncio.sleep(0)
            assert not voice.model.calls

            history.items.append(turn)
            voice.model.replies.append('{"action":"wait","speech":"","hold_speech":true}')
            assert [part async for part in voice.agent.llm_node(history, [], None)] == []
            await asyncio.sleep(0)
            assert len(voice.model.calls) == 1
            assert voice.session.utterances.empty()
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_false_interruption_releases_uncommitted_transcript(voice):
    async def exercise():
        await voice.start()
        try:
            voice.session.handlers["user_input_transcribed"](SimpleNamespace(is_final=True, transcript="Mm."))
            publish(voice, "job-1", message("The answer is ready."))
            voice.model.replies.append("The answer is ready.")
            await asyncio.sleep(0)
            assert not voice.model.calls
            voice.session.handlers["agent_false_interruption"](SimpleNamespace(resumed=False))
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == "The answer is ready."
            handle.finish(text)
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("source_outcome", [True, False])
def test_latest_source_outcome_takes_priority_even_after_an_earlier_draft_starts(voice, monkeypatch, source_outcome):
    async def exercise():
        drafting, release = asyncio.Event(), asyncio.Event()
        older = "The earlier answer is ready."
        latest = "The latest result is ready."
        drafted = []

        async def write(messages):
            text = latest if latest in messages[-1]["content"] else older
            drafted.append(text)
            if len(drafted) == 1:
                drafting.set()
                await release.wait()
            yield implementation.TalkerDecision("speak", text)

        monkeypatch.setattr(voice.completions, "write_stream", write)
        handoff = '{"action":"delegate","speech":""}'
        await route(voice, "Check the delivery.", handoff)
        await route(voice, "Stop the other request.", handoff)
        await voice.start()
        try:
            voice.ready(implementation.ReadyResult("job-1", "older", older))
            await asyncio.wait_for(drafting.wait(), 1)
            voice.ready(implementation.ReadyResult("job-2", "latest", latest, source_outcome=source_outcome))
            release.set()

            expected = [latest, older] if source_outcome else [older, latest]
            for expected_text in expected:
                text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
                assert text == expected_text
                handle.finish(text)
            assert drafted == ([older, latest, older] if source_outcome else [older, latest])
            assert not voice._pending
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_ready_answers_wait_during_hold_and_display_stays_out_of_writer(voice, monkeypatch):
    async def exercise():
        await voice.start()
        try:
            assert await route(voice, "Wait a moment.", '{"action":"wait","speech":"","hold_speech":true}') == []
            display = []
            monkeypatch.setattr(voice.display, "shown", lambda *args: display.append(args))
            publish(voice, "job-1", message("Raw inventory task progress", phase="commentary"))
            item = {"type": "mcp_call", "server_label": voice.display_label, "status": "completed", "output": "Table"}
            publish(voice, "job-1", {"type": "response.output_item.done", "item": item})
            publish(voice, "job-1", message("There are 19 left."))
            await asyncio.sleep(0)
            assert voice.session.utterances.empty()
            assert display == [("job-1", item)]
            assert await route(voice, "Continue.", '{"action":"wait","speech":"","hold_speech":false}') == []
            voice.model.replies.append("Nineteen items remain.")
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == "Nineteen items remain."
            writer_context, options = voice.model.calls[-1]
            assert options["stream"] is True
            assert "response_format" not in options
            assert "There are 19 left." in writer_context.items[-1].raw_text_content
            assert "Table" not in writer_context.items[-1].raw_text_content
            handle.finish(text)
            assert await route(voice, "Can you verify?", '{"action":"delegate","speech":""}') == []
            receipt = voice.delegation.inputs[-1][0][CALLER_CONTEXT]["playback"][-1]
            assert receipt["complete_conveyance"]
            assert receipt["results"] == [{"delegation_id": "job-1", "item_id": "item-1"}]
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_unheard_and_omitted_question_are_carried_in_later_handoffs(voice):
    async def exercise():
        await voice.start()
        try:
            delegate = '{"action":"delegate","speech":""}'
            assert await route(voice, "Check the stock.", delegate) == []
            assert await route(voice, "Hold on.", '{"action":"wait","speech":"","hold_speech":true}') == []
            publish(voice, "job-1", message("Which warehouse would you like?"))
            voice.notice(None, "The delivery change could not be confirmed.")

            assert await route(voice, "Check deliveries as well.", delegate) == []
            unheard = voice.delegation.inputs[-1][0][CALLER_CONTEXT]
            assert voice.prompts.transcript.unheard in unheard["notes"]
            assert unheard["playback"] == []

            voice.model.replies.append("")
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == "The delivery change could not be confirmed."
            handle.finish(text)

            assert await route(voice, "Can you check again?", delegate) == []
            context = voice.delegation.inputs[-1][0][CALLER_CONTEXT]
            assert voice.prompts.transcript.unheard not in context["notes"]
            omitted = context["playback"][0]
            assert omitted["playback_state"] == "not_conveyed"
            assert omitted["results"] == [{"delegation_id": "job-1", "item_id": "item-1"}]
            assert not omitted["audio_started"]
            assert not omitted["complete_conveyance"]
            items = dialogue_items(context)
            assert [item["content"][0]["text"] for item in items if item["role"] == "developer"] == [
                "A worker answer was ready, with no recorded speech to the caller."
            ]
            assert [item["content"][0]["text"] for item in items if item["role"] == "assistant"] == [text]
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("reject_check_in", [False, True])
def test_expired_speech_hold_checks_in_once_and_leaves_the_answer_queued(voice, monkeypatch, reject_check_in):
    async def exercise():
        await voice.start()
        try:
            assert await route(voice, "Wait a moment.", '{"action":"wait","speech":"","hold_speech":true}') == []
            timer = voice._speech_check_in_timer
            assert timer is not None
            publish(voice, "job-1", message("Order 42 is ready."))
            voice.model.replies.append("Ready to continue?")
            voice.session.user_state = "speaking"
            state_changed = voice.session.handlers["user_state_changed"]
            state_changed(SimpleNamespace(new_state="speaking"))
            timer.cancel()
            voice._wake_speech_check_in()
            await asyncio.sleep(0)
            assert len(voice.model.calls) == 1
            assert voice.session.utterances.empty()

            voice.session.user_state = "listening"
            rejected = asyncio.Event()
            if reject_check_in:
                say = voice.session.say

                def reject_pause_prompt(text):
                    if text == "Ready to continue?":
                        rejected.set()
                        raise RuntimeError("AgentSession is closing, cannot use say()")
                    return say(text)

                monkeypatch.setattr(voice.session, "say", reject_pause_prompt)
            state_changed(SimpleNamespace(new_state="listening"))
            if reject_check_in:
                await asyncio.wait_for(rejected.wait(), 1)
                assert voice.session.utterances.empty()
                assert not voice._playback
            else:
                text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
                assert text == "Ready to continue?"
                handle.finish(text)
            context, _ = voice.model.calls[-1]
            request = "\n".join(item.raw_text_content for item in context.items)
            assert "seconds ago" in request
            assert "Order 42 is ready." not in request
            await asyncio.sleep(0)
            state_changed(SimpleNamespace(new_state="listening"))
            await asyncio.sleep(0)
            assert voice._held
            assert len(voice.model.calls) == 2
            assert [item.text for item in voice._pending] == ["Order 42 is ready."]

            assert await route(voice, "Go ahead.", '{"action":"wait","speech":"","hold_speech":false}') == []
            voice.model.replies.append("Order 42 is ready.")
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == "Order 42 is ready."
            handle.finish(text)
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_cut_is_attributed_to_its_result_and_retains_only_unfinished_words(voice):
    async def exercise():
        await voice.start()
        try:
            voice.model.replies.append("Nineteen remain. Seven are blue.")
            publication = message("Nineteen remain. Seven are blue.")
            publish(voice, "job-1", publication)
            publish(voice, "job-1", publication)
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == "Nineteen remain. Seven are blue."
            voice.session.user_state = "speaking"
            voice.session.handlers["user_state_changed"](SimpleNamespace(new_state="speaking"))
            handle.finish("Nineteen remain.", interrupted=True)
            voice.session.user_state = "listening"
            voice.session.handlers["user_state_changed"](SimpleNamespace(new_state="listening"))
            voice.model.replies.append("Seven are blue.")
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == "Seven are blue."
            writer_context, _ = voice.model.calls[-1]
            result = writer_context.items[-1].raw_text_content
            assert "Earlier unfinished wording:\nSeven are blue." in result
            assert "Nineteen remain." not in result
            assert voice._playback[-1]["recorded_sentence_prefix"] == "Nineteen remain."
            assert not voice._playback[-1]["complete_conveyance"]
            handle.finish(text)
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("mode", ["unchanged", "updated", "follow_up"])
def test_blended_cut_keeps_publications_pending_until_playback_settles(voice, mode):
    async def utterance():
        words, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
        return words if isinstance(words, str) else "".join([part async for part in words]), handle

    def user_state(state):
        voice.session.user_state = state
        voice.session.handlers["user_state_changed"](SimpleNamespace(new_state=state))

    def ready(job, item, branch, words, revision=0):
        owner = f"owner-{branch}"
        event = message(words, item_id=item)
        event[WORK_PROVENANCE_KEY] = encode_provenance(
            Provenance(
                "conversation",
                job,
                owner,
                revision,
                (Binding(branch, owner, revision),),
                OwnerState((branch,)),
                Attribution(branch, owner, revision),
            )
        )
        publish(voice, job, event)

    async def exercise():
        heard = "I checked both requests."
        old_hours = "The store opens at nine."
        new_hours = "The store opens at ten."
        pickup = "Pickup is at the west desk."
        parking = "There is free parking."
        remaining = f"{old_hours} {pickup}"
        sources = {("job-1", "hours"), ("job-2", "pickup")}
        handoff = '{"action":"delegate","speech":""}'
        await route(voice, "When does the store open?", handoff)
        await route(voice, "Where is pickup?", handoff)
        ready("job-1", "hours", "store", old_hours)
        ready("job-2", "pickup", "pickup", pickup)
        voice.model.replies.append(model_stream(((heard, None), (f" {remaining}", "stop"))))
        await voice.start()
        try:
            text, handle = await utterance()
            assert text == f"{heard} {remaining}"
            user_state("speaking")
            handle.finish(heard, interrupted=True)
            assert voice.worknote.pending_publications() == sources
            assert voice._playback[-1]["recorded_sentence_prefix"] == heard

            if mode == "follow_up":
                voice.session.agent_state = "speaking"
                user_state("listening")
                await route(voice, "Is there parking too?", handoff)
                assert {item.resume_after for item in voice._pending} == {"job-3"}
                ready("job-3", "parking", "parking", parking)
                sources.add(("job-3", "parking"))
                expected = f"{parking} {remaining}"
            elif mode == "updated":
                ready("job-1", "new-hours", "store", new_hours, revision=1)
                sources = {("job-1", "new-hours"), ("job-2", "pickup")}
                expected = f"{pickup} {new_hours}"
            else:
                expected = remaining
            voice.model.replies.append(expected)
            voice.session.agent_state = "listening"
            user_state("listening")
            text, resumed = await utterance()
            assert text == expected
            assert voice.worknote.pending_publications() == sources
            writer_context, _ = voice.model.calls[-1]
            request = "\n".join(item.raw_text_content for item in writer_context.items)
            if mode == "updated":
                assert old_hours not in request
                assert new_hours in request
            else:
                assert request.count(f"Earlier unfinished wording:\n{remaining}") == 1
            assert request.count(pickup) == 1
            if mode == "follow_up":
                user_state("speaking")
                resumed.finish(parking, interrupted=True)
                assert voice.worknote.pending_publications() == sources
                assert set(voice._playback[-1]["work_refs"]) == {"store", "pickup", "parking"}
                voice.model.replies.append(remaining)
                user_state("listening")
                text, resumed = await utterance()
                assert text == remaining
            resumed.finish(text)
            assert not voice.worknote.pending_publications()
            refs = {"store", "pickup", "parking"} if mode == "follow_up" else {"store", "pickup"}
            assert set(voice._playback[-1]["work_refs"]) == refs
            assert voice._playback[-1]["results"] == []
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("independent_result", [False, True])
def test_cut_unheard_writer_draft_retains_original_results(voice, independent_result):
    async def utterance():
        return await asyncio.wait_for(voice.session.utterances.get(), 1)

    def user_state(state):
        voice.session.user_state = state
        voice.session.handlers["user_state_changed"](SimpleNamespace(new_state=state))

    async def exercise():
        facts = "Your order arrives Friday. Tracking number ABC123."
        other = "The east pickup desk closes at seven."
        apology = "I am sorry. I will stop now."
        silent = '{"action":"speak","speech":""}'
        await route(voice, "Please check my delivery.", '{"action":"delegate","speech":""}')
        waiting, resume = asyncio.Event(), asyncio.Event()
        voice.model.replies.append(
            model_stream([(facts, None), (" Follow the tracking link.", "stop")], waiting=waiting, resume=resume)
        )
        publish(voice, "job-1", message(facts))
        if independent_result:
            publish(voice, "other", message(other, item_id="item-other"))
        originals = list(voice._pending)
        await voice.start()
        try:
            source, original = await utterance()
            assert await anext(source) == facts
            next_words = asyncio.create_task(anext(source))
            await asyncio.wait_for(waiting.wait(), 1)
            user_state("speaking")
            next_words.cancel()
            with pytest.raises(asyncio.CancelledError):
                await next_words
            original.finish("", interrupted=True)
            assert voice._pending == originals

            await route(voice, "Stop.", silent)
            voice.model.replies.append(apology)
            user_state("listening")
            draft, cut = await utterance()
            assert draft == apology
            user_state("speaking")
            cut.finish(draft, interrupted=True, accepted_audio=False)
            assert voice._playback[-1]["recorded_sentence_prefix"] == ""
            assert voice._pending == originals

            await route(voice, "Please continue with the delivery details.", silent)
            voice.model.replies.append(f"{facts} {other}" if independent_result else facts)
            user_state("listening")
            text, continued = await utterance()
            context, _ = voice.model.calls[-1]
            evidence = "\n".join(item.raw_text_content for item in context.items)
            assert evidence.count(facts) == 1
            assert evidence.count(other) == independent_result
            assert apology not in evidence
            continued.finish(text)
            assert not voice._pending
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_writer_fallback_keeps_unfinished_speech_from_independent_work(voice):
    async def exercise():
        heard = "Delivery is tomorrow."
        unfinished = "Pickup is at the west desk."
        await voice.start()
        try:
            voice.model.replies.append(f"{heard} {unfinished}")
            publish(voice, "delivery", message(f"{heard} {unfinished}", item_id="delivery-result"))
            publish(
                voice,
                "delivery",
                {"type": "response.completed", "response": {"id": "delivery", "status": "completed"}},
            )
            _, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            voice.session.user_state = "speaking"
            voice.session.handlers["user_state_changed"](SimpleNamespace(new_state="speaking"))
            handle.finish(heard, interrupted=True)

            voice.session.user_state = "listening"
            await route(voice, "How many red bags are left?", '{"action":"delegate","speech":""}')
            assert voice._resume_waiting == {"job-1"}
            voice.model.replies.extend([("Five red", "length"), unfinished])
            publish(voice, "job-1", message("Five red bags are left."))
            publish(voice, "job-1", {"type": "response.completed", "response": {"id": "job-1", "status": "completed"}})
            voice.session.handlers["user_state_changed"](SimpleNamespace(new_state="listening"))

            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == "Five red bags are left."
            assert any(unfinished in item.raw_text_content for item in voice.model.calls[-1][0].items)
            handle.finish(text)
            assert not voice._resume_waiting
            assert [item.text for item in voice._pending] == [unfinished]

            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == unfinished
            handle.finish(text)
            assert voice._playback[-1]["results"] == [{"delegation_id": "delivery", "item_id": "delivery-result"}]
            assert not voice._pending
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streamed"])
def test_rejected_speech_scheduling_keeps_the_answer_pending(voice, monkeypatch, streamed):
    async def exercise():
        rejected, closed = asyncio.Event(), asyncio.Event()
        say = voice.session.say
        attempts = []

        def reject_once(text):
            attempts.append(text)
            if len(attempts) == 1:
                rejected.set()
                raise RuntimeError("AgentSession is closing, cannot use say()")
            return say(text)

        monkeypatch.setattr(voice.session, "say", reject_once)
        settled = Mock(wraps=voice.worknote.said)
        monkeypatch.setattr(voice.worknote, "said", settled)
        canonical = "Nineteen bags remain."
        draft = "We counted nineteen bags."
        independent = "Delivery is tomorrow."
        earlier = None
        if streamed:
            voice.model.replies.append(model_stream([(draft, None), (" Seven are blue.", "stop")], closed=closed))
        else:
            earlier = implementation.Result(
                "older", "older-result", "The blue bags are discounted.", unfinished=True, resume_after="job-1"
            )
            voice._pending.append(earlier)
            voice.model.replies.append(f"{draft} {earlier.text}")
        attribution = None if streamed else Attribution("stock", "owner-stock", 0, individual_playback=True)
        await voice.start()
        try:
            voice.ready(implementation.ReadyResult("job-1", "stock-result", canonical, attribution=attribution))
            await asyncio.wait_for(rejected.wait(), 1)
            voice.model.replies.append(independent)
            publish(voice, "job-2", message(independent, item_id="delivery-result"))
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == independent
            assert isinstance(attempts[0], str) is not streamed
            assert closed.is_set() == streamed
            assert not voice._playback
            settled.assert_not_called()
            *remembered, parked = voice._pending
            assert remembered == ([earlier] if earlier else [])
            assert (parked.item, parked.text) == ("stock-result", canonical)
            assert voice._writer_waiting == {parked}
            if earlier:
                initial_context, _ = voice.model.calls[0]
                messages = "\n".join(item.raw_text_content for item in initial_context.items)
                assert f"Earlier unfinished wording:\n{earlier.text}" in messages
            handle.finish(text)
            await asyncio.sleep(0)
            assert voice.session.utterances.empty()
            assert len(attempts) == 2

            assert await route(voice, "Please continue.", '{"action":"wait","speech":""}') == []
            resumed = f"{canonical} {earlier.text}" if earlier else canonical
            voice.model.replies.append(resumed)
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == resumed
            if earlier:
                settled.assert_any_call(earlier.delegation, attribution=earlier.attribution, item_id=earlier.item)
            handle.finish(text)
            assert not voice._pending
            assert not voice._writer_waiting
            assert voice._playback[-1]["complete_conveyance"]
        finally:
            await voice.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("prefix", "outcome"),
    [
        ("", "recovered"),
        ("Nineteen remain.", "recovered"),
        ("", "exhausted"),
        ("Nineteen remain.", "exhausted"),
        ("Nineteen remain.", "exhausted_after_caller"),
        ("Nineteen remain.", "fatal_retry"),
        ("Nineteen remain.", "caller"),
        ("Nineteen remain.", "caller_cut_first"),
        ("Nineteen remain.", "rejected_retry"),
        ("", "fatal"),
    ],
)
def test_tts_failure_retries_only_unplayed_result_words(voice, monkeypatch, prefix, outcome):
    def fail_tts(retryable=True):
        failure = tts.TTSError(
            timestamp=0,
            label="tts",
            error=APIConnectionError("Synthesis unavailable", retryable=retryable),
            recoverable=False,
        )
        voice.session.handlers["error"](SimpleNamespace(error=failure))
        return failure.recoverable

    async def exercise():
        await voice.start()
        try:
            reply = "Nineteen remain. Seven are blue."
            if outcome == "exhausted_after_caller":
                reply += " Three are green."
            voice.model.replies.append(reply)
            publish(voice, "job-1", message(reply))
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == reply
            retryable = outcome != "fatal"
            if outcome == "caller_cut_first":
                handle.interrupt()
            assert fail_tts(retryable) is retryable
            assert handle.interrupted is retryable
            caller_spoke = outcome in ("caller", "caller_cut_first")
            if caller_spoke:
                voice.session.user_state = "speaking"
                voice.session.handlers["user_state_changed"](SimpleNamespace(new_state="speaking"))

            def check_cut(item):
                assert item.interrupted
                assert voice.interrupted_by_tts(item.id) is (outcome != "caller_cut_first")
                assert not voice.interrupted_by_tts("unrelated")

            handle.finish(prefix, on_item=check_cut)
            assert not voice._playback[-1]["complete_conveyance"]
            assert voice._playback[-1]["recorded_sentence_prefix"] == prefix

            if caller_spoke or outcome == "fatal":
                await asyncio.sleep(0)
                assert voice.session.utterances.empty()
                if caller_spoke:
                    (remaining,) = voice._pending
                    assert remaining.unfinished and remaining.text == "Seven are blue."
                else:
                    assert not voice._pending
                return

            if outcome == "rejected_retry":
                rejected = asyncio.Event()

                def reject_retry(text):
                    assert text == "Seven are blue."
                    rejected.set()
                    raise RuntimeError("AgentSession is closing, cannot use say()")

                monkeypatch.setattr(voice.session, "say", reject_retry)
                await asyncio.wait_for(rejected.wait(), 1)
                (remaining,) = voice._pending
                assert remaining.unfinished and remaining.text == "Seven are blue."
                assert voice._writer_waiting == {remaining}
                (receipt,) = voice._playback
                assert receipt["recorded_sentence_prefix"] == prefix
                assert not receipt["complete_conveyance"]
                assert voice.session.utterances.empty()
                return

            text, retry = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == reply.removeprefix(prefix).strip()
            assert not voice.delegation.inputs
            assert len(voice.model.calls) == 1
            if outcome == "recovered":
                retry.finish(text)
                (receipt,) = voice._playback
                assert receipt["complete_conveyance"]
                assert receipt["recorded_sentence_prefix"] == reply
                assert receipt["results"] == [{"delegation_id": "job-1", "item_id": "item-1"}]
            elif outcome == "fatal_retry":
                assert fail_tts(retryable=False) is False
                retry.finish("")
                assert voice._playback[-1]["playback_state"] == "not_heard"
                assert not voice._writer_waiting
            elif prefix:
                settled = Mock(wraps=voice.worknote.said)
                monkeypatch.setattr(voice.worknote, "said", settled)
                assert fail_tts() is True
                if outcome == "exhausted_after_caller":
                    await route(voice, "Please continue.", '{"action":"wait","speech":""}')
                    remaining = "Three are green."
                    voice.model.replies.append(remaining)
                    retry.finish("Seven are blue.")
                    assert not voice._writer_waiting
                else:
                    remaining = "Seven are blue."
                    retry.finish("")
                    await asyncio.sleep(0)
                    assert voice.session.utterances.empty()
                    (parked,) = voice._pending
                    assert parked.unfinished and parked.text == remaining and parked.item == "item-1"
                    assert voice._writer_waiting == {parked}
                    independent = "Delivery is tomorrow."
                    voice.model.replies.append(independent)
                    publish(voice, "job-2", message(independent, item_id="delivery"))
                    text, independent_handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
                    assert text == independent
                    independent_handle.finish(text)
                    await route(voice, "Please continue.", '{"action":"wait","speech":""}')
                    voice.model.replies.append(remaining)
                text, resumed = await asyncio.wait_for(voice.session.utterances.get(), 1)
                assert text == remaining
                assert all(call.kwargs["item_id"] != "item-1" for call in settled.call_args_list)
                resumed.finish(text)
                assert [call.kwargs["item_id"] for call in settled.call_args_list].count("item-1") == 1
                assert voice._playback[-1]["results"] == [{"delegation_id": "job-1", "item_id": "item-1"}]
                assert voice._playback[-1]["recorded_sentence_prefix"] == remaining
            else:
                assert fail_tts() is False
                retry.finish("")
                (receipt,) = voice._playback
                assert receipt["recorded_sentence_prefix"] == ""
                assert receipt["playback_state"] == "not_conveyed"
                assert not receipt["complete_conveyance"]
            await asyncio.sleep(0)
            assert voice.session.utterances.empty()
            assert not voice._pending
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_unfinished_reply_waits_for_the_new_request_without_holding_independent_answers(voice):
    async def exercise():
        await voice.start()
        try:
            voice._pending.append(implementation.Result("older", "item-old", "Seven blue bags.", unfinished=True))
            assert await route(voice, "Please check the red bags instead.", '{"action":"delegate","speech":""}') == []
            starting = Provenance("conversation", "job-1", "owner-red", 0, (), OwnerState())
            publish(
                voice,
                "job-1",
                {
                    "type": "response.created",
                    "response": {"id": "job-1", "status": "in_progress"},
                    WORK_PROVENANCE_KEY: encode_provenance(starting),
                },
            )
            await asyncio.sleep(0)
            assert voice.session.utterances.empty()
            assert len(voice.model.calls) == 1

            voice.model.replies.append("Delivery is tomorrow.")
            publish(voice, "independent", message("Delivery is tomorrow.", item_id="item-delivery"))
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == "Delivery is tomorrow."
            assert "Seven blue bags." not in voice.model.calls[-1][0].items[-1].raw_text_content
            handle.finish(text)

            voice.model.replies.append("There are five red bags.")
            voice._pending.append(
                implementation.Result(
                    "job-1",
                    "item-red",
                    "Five red bags.",
                    Attribution("branch-red", "owner-red", 1, task_ref="work-red", individual_playback=True),
                )
            )
            voice._ready.set()
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == "There are five red bags."
            context = voice.model.calls[-1][0].items
            assert "Earlier unfinished wording:\nSeven blue bags." in context[-2].raw_text_content
            assert "Five red bags." in context[-1].raw_text_content
            handle.finish(text)
            assert voice._playback[-1]["results"] == [
                {"delegation_id": "job-1", "item_id": "item-red", "branch_ref": "branch-red", "task_ref": "work-red"}
            ]
            assert not voice._pending
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_writer_budget_defers_the_next_answer_and_keeps_the_latest_caller_turn(voice):
    history = voice.agent.chat_ctx.copy()
    earlier = "Unrelated earlier caller detail. " * 300
    history.add_message(role="user", content=earlier)
    history.add_message(role="assistant", content="Earlier reply.")
    history.add_message(role="user", content="How many red bags are there?")
    asyncio.run(voice.agent.update_chat_ctx(history))
    first = implementation.Result("red", "item-red", "Five red bags.")
    second = implementation.Result("blue", "item-blue", "Details of the blue bags. " * 300)
    full_history = voice._history_messages(history)
    expected = voice._writer_messages([first], [], full_history[-1:])
    voice.memory = ContextConfig(context_tokens=sum(map(message_tokens, expected)))

    batch, linked, messages = voice._fit_writer([first, second], [])

    assert batch == [first]
    assert not linked
    assert messages == expected
    assert [item.raw_text_content for item in voice.agent.chat_ctx.items] == [
        earlier,
        "Earlier reply.",
        "How many red bags are there?",
    ]


def test_accumulated_app_notes_leave_room_for_both_roles(voice):
    async def exercise():
        voice.memory = ContextConfig(context_tokens=4500)
        voice._instructions.append("Use the store's inventory terms.")
        for index in range(45):
            await voice.append_thinking(f"Inventory update {index}. " + "Stock figures are being verified. " * 60)
        caller = "How many red bags are left?"
        assert await route(voice, caller, '{"action":"delegate","speech":""}') == []
        context = voice.model.calls[-1][0].items
        talker = [{"role": item.role, "content": item.raw_text_content} for item in context]

        history = voice.agent.chat_ctx.copy()
        history.add_message(role="user", content=caller)
        await voice.agent.update_chat_ctx(history)
        answer = implementation.Result("red", "item-red", "Five red bags are left.")
        batch, _, writer = voice._fit_writer([answer], [])
        assert batch == [answer]
        for messages in (talker, writer):
            assert messages is not None
            assert sum(map(message_tokens, messages)) <= voice.memory.context_tokens
            content = "\n".join(row["content"] for row in messages)
            assert caller in content
            assert "Use the store's inventory terms." in content
            assert "Inventory update 44." in content
            assert "Inventory update 0." not in content
        assert answer.text in writer[-1]["content"]
        handoff = voice.delegation.inputs[-1][0][CALLER_CONTEXT]
        assert handoff["caller_turns"][-1][1] == caller
        omitted, *notes, instruction = handoff["notes"]
        assert omitted == voice.prompts.transcript.omitted
        assert sum(len(text) + 1 for text in notes) <= MAX_TRANSCRIPT_CHARS
        assert "Inventory update 44." in notes[-1]
        assert instruction.endswith("Use the store's inventory terms.")

    asyncio.run(exercise())


def test_handoff_keeps_notes_added_during_a_failed_or_accepted_request(voice, monkeypatch):
    async def exercise():
        attempts = []

        async def delegate(items):
            attempts.append(items[0][CALLER_CONTEXT]["notes"])
            if len(attempts) == 1:
                await voice.append_thinking("Arrived during the failed request.")
                raise RuntimeError("Backend unavailable")
            if len(attempts) == 2:
                await voice.append_thinking("Arrived during the accepted request.")
            return f"job-{len(attempts)}"

        monkeypatch.setattr(voice.delegation, "delegate", delegate)
        label = voice.prompts.transcript.context
        await voice.append_thinking("First app update.")
        typed = "A typed note before the next voice request."
        voice.typed(typed)
        with pytest.raises(RuntimeError, match="Backend unavailable"):
            await voice._delegate()
        await voice._delegate()
        await voice._delegate()

        assert attempts == [
            [f"{label}: First app update.", f"{voice.prompts.typed_request_label} {typed}"],
            [
                f"{label}: First app update.",
                f"{voice.prompts.typed_request_label} {typed}",
                f"{label}: Arrived during the failed request.",
            ],
            [f"{label}: Arrived during the accepted request."],
        ]

    asyncio.run(exercise())


def test_handoff_bounds_old_turns_and_playback_without_losing_new_input(voice, monkeypatch):
    async def exercise():
        for index in range(80):
            voice.caller_turns.append((next(voice.sequence), f"Earlier turn {index}: " + "old words " * 80))
            voice._playback.append(
                {
                    "sequence": next(voice.sequence),
                    "playback_state": "complete",
                    "audio_started": True,
                    "recorded_sentence_prefix": "Earlier audio. " * 50,
                    "results": [{"delegation_id": "prior", "item_id": f"item-{index}"}],
                }
            )
        proposal = {
            "sequence": voice._playback[-1]["sequence"],
            "playback_state": "complete",
            "audio_started": True,
            "recorded_sentence_prefix": "Your cart total is $10.04. Place the order?",
            "results": [{"delegation_id": "checkout", "item_id": "proposal"}],
        }
        voice._playback[-1] = proposal
        latest = (next(voice.sequence), "Yes, place the order.")
        voice.caller_turns.append(latest)
        await voice.append_thinking("Current application context.")
        calls = []

        async def delegate(items):
            calls.append(items[0][CALLER_CONTEXT])
            if len(calls) == 1:
                voice.caller_turns.append((next(voice.sequence), "New input arrived while delegating."))
            return f"job-{len(calls)}"

        monkeypatch.setattr(voice.delegation, "delegate", delegate)
        await voice._delegate()
        await voice._delegate()

        first, second = calls
        assert first["caller_turns"][-1] == latest
        assert first["playback"][-1] == proposal
        caller_chars = sum(len(words) for _, words in first["caller_turns"])
        playback_chars = sum(len(row["recorded_sentence_prefix"]) for row in first["playback"])
        assert caller_chars + playback_chars < MAX_TRANSCRIPT_CHARS
        assert first["notes"][0] == voice.prompts.transcript.omitted
        assert first["notes"][-1].endswith("Current application context.")
        assert [words for _, words in second["caller_turns"]] == ["New input arrived while delegating."]
        assert second["playback"] == []

    asyncio.run(exercise())


def test_one_oversized_typed_note_does_not_evict_usable_app_context(voice):
    async def exercise():
        await voice.append_thinking("The requested bags are red.")
        oversized = "A" * (4 * voice.memory.context_tokens + MAX_TRANSCRIPT_CHARS)
        voice.typed(oversized)
        assert await route(voice, "How many are there?", '{"action":"delegate","speech":""}') == []

        rendered = "\n".join(item.raw_text_content for item in voice.model.calls[-1][0].items)
        assert "The requested bags are red." in rendered
        assert oversized not in rendered
        assert voice.delegation.inputs[0][0][CALLER_CONTEXT]["notes"] == [
            voice.prompts.transcript.omitted,
            f"{voice.prompts.transcript.context}: The requested bags are red.",
        ]

    asyncio.run(exercise())


@pytest.mark.parametrize("unfinished", [False, True])
def test_linked_correction_keeps_earlier_answer_out_of_speech_across_writer_scopes(voice, unfinished):
    async def exercise():
        note, ownership = voice.worknote, voice.reader.ownership
        handoff = '{"action":"delegate","speech":""}'
        await route(voice, "Check my appointment.", handoff)
        await route(voice, "Check my updated appointment.", handoff)
        ownership.bindings.update(
            before=Binding("before", "owner-before", 0),
            after=Binding("after", "owner-after", 0, predecessors=("before",), predecessor_items=("item-before",)),
        )
        ownership.owners.update(
            {
                "owner-before": OwnerView(0, OwnerState(("before",), settled=("before",))),
                "owner-after": OwnerView(0, OwnerState(("after",), settled=("after",))),
            }
        )
        ownership.transports.update({"owner-before": "job-1", "owner-after": "job-2"})
        ownership.request_sources["after"] = frozenset({"job-2"})
        note.sync_ownership(ownership)
        old = implementation.Result(
            "job-1",
            "item-before",
            "The appointment starts at nine.",
            Attribution("before", "owner-before", 0),
            unfinished=unfinished,
        )
        corrected = implementation.Result(
            "job-2",
            "item-after",
            "The appointment now starts at noon.",
            Attribution("after", "owner-after", 0, focused=True),
        )
        independent = implementation.Result("other", "item-other", "Delivery is tomorrow.")
        voice._pending.extend((independent, old, corrected))
        assert voice._ready_results() == ([independent], [])
        voice._pending.pop(0)

        voice.model.replies.append('{"speak":"Unexpected structured reply."}')
        await voice.start()
        try:
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == corrected.text
            messages = voice.model.calls[-1][0].items
            assert old.text in messages[-2].raw_text_content
            assert corrected.text in messages[-1].raw_text_content
            assert old.text not in messages[-1].raw_text_content
            if unfinished:
                assert not voice._playback
            else:
                [omitted] = voice._playback
                assert omitted["playback_state"] == "not_conveyed"
                assert omitted["results"] == [old.evidence()]
            handle.finish(text)
            assert not voice._pending
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_unaccepted_audio_is_carried_as_not_conveyed_in_a_bounded_handoff(voice):
    async def exercise():
        handoff = '{"action":"delegate","speech":""}'
        await route(voice, "How many are left?", handoff)
        await voice.start()
        try:
            voice.model.replies.append("There are nineteen left.")
            publish(voice, "job-1", message("Nineteen remain."))
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert voice.worknote.pending_publications() == {("job-1", "item-1")}
            handle.finish(text, accepted_audio=False)
            assert not voice.worknote.pending_publications()
            question = "Can you check again? "
            await route(voice, question * (MAX_TRANSCRIPT_CHARS // len(question)), handoff)
            (receipt,) = voice.delegation.inputs[-1][0][CALLER_CONTEXT]["playback"]
            assert receipt["results"] == [{"delegation_id": "job-1", "item_id": "item-1"}]
            assert receipt["recorded_sentence_prefix"] == ""
            assert receipt["playback_state"] == "not_conveyed"
            assert not receipt["complete_conveyance"]
        finally:
            await voice.aclose()

    asyncio.run(exercise())


def test_an_app_tool_response_keeps_interrupted_wording_waiting(voice):
    async def exercise():
        await voice.start()
        try:
            voice._pending.append(implementation.Result("older", "item-old", "Seven blue bags.", unfinished=True))
            assert await route(voice, "Check the red bags instead.", '{"action":"delegate","speech":""}') == []
            publish(
                voice,
                "job-1",
                {
                    "type": "response.output_item.done",
                    "item": {"id": "inventory-call", "type": "function_call", "name": "inventory"},
                },
            )
            publish(
                voice,
                "job-1",
                {"type": "response.completed", "response": {"id": "job-1", "status": "completed"}},
            )
            await asyncio.sleep(0)
            assert voice.worknote.entries["job-1"].waits_for_app
            assert voice._resume_waiting == {"job-1"}
            assert voice.session.utterances.empty()
            assert len(voice.model.calls) == 1

            publish(
                voice,
                "job-1",
                {"type": "response.incomplete", "response": {"id": "job-1", "status": "cancelled"}},
            )
            assert not voice._resume_waiting
        finally:
            await voice.aclose()

    asyncio.run(exercise())
