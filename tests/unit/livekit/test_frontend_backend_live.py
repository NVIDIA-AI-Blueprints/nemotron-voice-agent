# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107
"""Exercise the LiveKit frontend turn/result boundary with model and playback test doubles."""

import asyncio
import json
from collections import deque
from dataclasses import replace
from itertools import count
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from livekit.agents import APIConnectionError, llm, tts
from openai.types.chat import ChatCompletion
from pydantic import ValidationError

from nemotron_voice_agent.core.delegation.items import dialogue_items
from nemotron_voice_agent.core.delegation_contract import CALLER_CONTEXT, MAX_TRANSCRIPT_CHARS, WORK_PROVENANCE_KEY
from nemotron_voice_agent.core.fbl_ownership import OwnerView
from nemotron_voice_agent.core.fbl_prompts import load_prompts
from nemotron_voice_agent.core.fbl_requests import message_tokens
from nemotron_voice_agent.core.fbl_settings import ContextConfig
from nemotron_voice_agent.core.work_provenance import Attribution, Binding, OwnerState, Provenance, encode_provenance
from nemotron_voice_agent.livekit.examples.frontend_backend_live import backend, room
from nemotron_voice_agent.livekit.examples.frontend_backend_live import frontend as implementation
from nemotron_voice_agent.livekit.examples.generic_assistant.config import load_config
from nemotron_voice_agent.livekit.examples.generic_assistant.scenarios import get_scenario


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
        text, finish_reason = reply if isinstance(reply, tuple) else (reply, "stop")
        return ChatCompletion(
            id="writer",
            object="chat.completion",
            created=0,
            model=options["model"],
            choices=[{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
        )

    async def aclose(self):
        pass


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
def voice(monkeypatch):
    model = Model()
    monkeypatch.setattr(implementation, "AgentSession", Session)
    monkeypatch.setattr(implementation, "build_llm", lambda _, *, client: model)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=model.complete)), close=model.aclose
    )
    client.with_options = lambda **_: client
    monkeypatch.setattr(implementation, "AsyncOpenAI", lambda **_: client)
    monkeypatch.setattr(implementation, "build_stt", lambda _: object())
    monkeypatch.setattr(implementation, "build_tts", lambda *_: object())
    monkeypatch.setattr(implementation.silero.VAD, "load", lambda: object())
    return implementation.Frontend(load_config("server"), Work(), instructions="Take inventory questions.")


async def route(voice, words, result):
    message = llm.ChatMessage(role="user", content=[words])
    history = voice.agent.chat_ctx.copy()
    await voice.agent.on_user_turn_completed(history, message)
    assert voice.delegation.open_calls == 1
    history.items.append(message)
    voice.model.replies.append(result)
    return [speech async for speech in voice.agent.llm_node(history, [], None)]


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
    direct = implementation.Frontend(load_config("server"), Work(), instructions="Answer callers.", direct_media=True)
    assert voice.session.options["aec_warmup_duration"] is implementation.NOT_GIVEN
    assert direct.session.options["aec_warmup_duration"] is None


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
            await cafe.route(history)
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


@pytest.mark.parametrize(
    ("finish_reason", "content", "rewritten"),
    [
        ("stop", "Thursday costs $20.", True),
        ("stop", "The literal text is <think> in this example.", True),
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


@pytest.mark.parametrize("custom", [False, True])
def test_talker_routes_the_committed_caller_turn_and_never_speaks_json(voice, custom):
    if custom:
        config = load_config(
            "server",
            env={"LIVEKIT_UI_CUSTOM_ENDPOINTS": "1"},
            choices={"llm": {"custom": {"base_url": "http://localhost:8000/v1", "model_id": "custom/model"}}},
        )
        voice = implementation.Frontend(config, Work(), instructions="Take inventory questions.")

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
        if custom:
            assert "response_format" not in options
        else:
            assert options["response_format"]["type"] == "json_schema"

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
            return text

        monkeypatch.setattr(voice, "_write", write)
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


def test_ready_answers_wait_during_hold_and_display_stays_out_of_writer(voice):
    async def exercise():
        await voice.start()
        try:
            assert await route(voice, "Wait a moment.", '{"action":"wait","speech":"","hold_speech":true}') == []
            display = []
            voice.display = lambda *args: display.append(args)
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
            assert options["stream"] is False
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


def test_expired_speech_hold_checks_in_once_and_leaves_the_answer_queued(voice):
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
            state_changed(SimpleNamespace(new_state="listening"))
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            assert text == "Ready to continue?"
            context, _ = voice.model.calls[-1]
            request = "\n".join(item.raw_text_content for item in context.items)
            assert "seconds ago" in request
            assert "Order 42 is ready." not in request
            handle.finish(text)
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


@pytest.mark.parametrize(
    ("prefix", "outcome"),
    [
        ("", "recovered"),
        ("Nineteen remain.", "recovered"),
        ("", "exhausted"),
        ("Nineteen remain.", "caller"),
        ("Nineteen remain.", "caller_cut_first"),
        ("", "fatal"),
    ],
)
def test_tts_failure_retries_only_unplayed_result_words(voice, prefix, outcome):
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
            else:
                assert fail_tts() is False
                retry.finish("")
                assert not voice._playback[-1]["complete_conveyance"]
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


def test_unaccepted_audio_is_not_evidence_of_a_played_result(voice):
    async def exercise():
        await voice.start()
        try:
            voice.model.replies.append("There are nineteen left.")
            publish(voice, "job-1", message("Nineteen remain."))
            text, handle = await asyncio.wait_for(voice.session.utterances.get(), 1)
            handle.finish(text, accepted_audio=False)
            await route(voice, "Can you check again?", '{"action":"delegate","speech":""}')
            receipt = voice.delegation.inputs[-1][0][CALLER_CONTEXT]["playback"][-1]
            assert receipt["results"] == [{"delegation_id": "job-1", "item_id": "item-1"}]
            assert receipt["recorded_sentence_prefix"] == ""
            assert receipt["playback_state"] == "not_heard"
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
