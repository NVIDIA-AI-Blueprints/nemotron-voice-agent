# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Text Decision routing through the normal Pipecat FBL pipeline."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from nemotron_voice_agent.core.fbl_decision_models import TextDecisionEndpoint
from nemotron_voice_agent.core.live.server_delegation.passthrough import ClientRoutes, ServerDelegation
from nemotron_voice_agent.core.live.session import tool_calling
from nemotron_voice_agent.core.text_decision_client import ChoiceAnswer, TextDecisionClient, TextDecisionResult
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.adapter import CascadeAdapter
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.talker import RESPONSE_FORMATS, routing_tools
from tests.unit.pipecat.frontend_helpers import PROMPTS, SEED, CallHarness, chunk, decision, tool_call, writer_reply


@pytest.mark.parametrize("style", ["json", "tools"])
def test_idle_backchannel_settles_without_talker_or_delegation(monkeypatch, style):
    """A high-confidence idle acknowledgment can finish the turn locally in either Talker style."""
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer("backchannel", 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "backchannel", 0.95, 0.3)
        seed = [*SEED, {"role": "assistant", "content": "The cafe closes at five."}]
        async with CallHarness(style=style, seed=seed, text_decision=endpoint) as call:
            await call.say("Uh-huh")
            await call.until(lambda: probe.await_count == 1 and not call.port.pending_turns, "settled caller turn")
            state = probe.await_args.kwargs["state"]
            assert state["latest_caller_turn"] == "Uh-huh"
            assert any("The cafe closes at five." in message["content"] for message in state["routing_messages"])
            assert not call.chat.requests
            assert not call.port.inputs
            assert not call.port.failed_turns

    asyncio.run(exercise())


@pytest.mark.parametrize("retained", [False, True])
def test_typed_context_during_classification_reaches_talker(monkeypatch, retained):
    """Staging typed context makes an outstanding backchannel prediction stale."""

    async def exercise():
        started, release = asyncio.Event(), asyncio.Event()

        async def classify(**_request):
            started.set()
            await release.wait()
            return TextDecisionResult({"turn_action": ChoiceAnswer("backchannel", 0.99)}, 1)

        probe = AsyncMock(side_effect=classify)
        monkeypatch.setattr(TextDecisionClient, "decide", probe)
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "backchannel", 0.95, 1)
        spoken = "Yes, use that one."
        typed = "Confirm the Main Street pickup location with the caller."
        item = {
            "type": "response.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": typed}]},
        }
        async with CallHarness(decision("delegate"), text_decision=endpoint) as call:
            adapter = object.__new__(CascadeAdapter)
            adapter.voice = call.voice
            delegation = ServerDelegation(object())
            delegation.routes = ClientRoutes(lambda *_args, **_kwargs: None)
            delegation.listen(call.voice.reader)
            session = SimpleNamespace(frontend=adapter, delegation=delegation)
            await call.say(spoken)
            await asyncio.wait_for(started.wait(), timeout=1)
            if retained:
                await tool_calling.prepare_item_create(session, item, "context-item")()
            else:
                await tool_calling.item_create(session, item, "websocket", "context-item")
            assert len(delegation.routes.messages) == 1
            assert not call.voice.reader.requests
            release.set()

            await call.until(lambda: not call.port.pending_turns, "settled caller turn")
            probe.assert_awaited_once()
            assert typed not in str(probe.await_args.kwargs["state"])
            assert len(call.chat.requests) == len(call.port.inputs) == 1
            assert typed in str(call.chat.requests)
            assert spoken in call.port.text()
            assert not call.port.failed_turns

    asyncio.run(exercise())


def test_open_work_keeps_normal_routing(monkeypatch):
    """A short approval can reach open work even when the classifier would suggest a local wait."""
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer("route", 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "backchannel", 0.95, 0.3)
        async with CallHarness(decision("delegate"), decision("delegate"), text_decision=endpoint) as call:
            await call.delegate("Check my booking")
            assert probe.await_count == 1
            probe.return_value = TextDecisionResult({"turn_action": ChoiceAnswer("backchannel", 0.99)}, 1)
            await call.delegate("Yes, change it", count=2)
            assert probe.await_count == 1
            assert "Yes, change it" in call.port.text()

    asyncio.run(exercise())


@pytest.mark.parametrize("mode", ["backchannel", "route"])
def test_grouped_caller_turns_keep_normal_routing(monkeypatch, mode):
    """An earlier request still needs routing when a later acknowledgment is in the same batch."""
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer("backchannel", 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", mode, 0.95, 0.3)
        call = CallHarness(text_decision=endpoint)
        try:
            call.context.add_message({"role": "user", "content": "Look up my order"})
            call.context.add_message({"role": "user", "content": "Okay"})
            call.voice.hold_pending_caller_turns()
            first = await call.voice.next_call(call.context)
            assert first is not None
            assert first.spec == call.voice.routing_spec
            assert probe.await_count == 0
        finally:
            await call.voice.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("style", ["json", "tools"])
def test_full_routing_waits_for_open_work_without_another_handoff(monkeypatch, style):
    """A wait during an active lookup leaves delivery of the eventual result to the Writer."""
    probe = AsyncMock(side_effect=[None, TextDecisionResult({"turn_action": ChoiceAnswer("wait", 0.99)}, 1)])
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 0.3)
        lead_in = "I'll check your order."
        route = (
            decision("delegate", lead_in)
            if style == "json"
            else tool_call("delegate", json.dumps({"lead_in": lead_in}))
        )
        async with CallHarness(
            route, writer_reply("The order ships on Friday."), style=style, text_decision=endpoint
        ) as call:
            await call.delegate("When will my order ship?")
            call.port.started("del_1")
            await call.hear(lead_in)
            await call.say("Okay, got it")
            await call.until(lambda: probe.await_count == 2 and not call.port.pending_turns, "settled acknowledgment")
            state = probe.await_args.kwargs["state"]
            assert state["work_open"]
            assert any(lead_in in message["content"] for message in state["routing_messages"])
            assert len(call.chat.requests) == len(call.port.inputs) == 1
            call.port.answer("del_1", "The order ships on Friday.")
            await call.hear(lead_in, "The order ships on Friday.")
            assert len(call.port.inputs) == 1
            assert not call.port.failed_turns

    asyncio.run(exercise())


@pytest.mark.parametrize("style", ["json", "tools"])
def test_full_routing_words_the_selected_delegation_and_forwards_an_approval(monkeypatch, style):
    """A selected approval uses the existing handoff, including the tool style's native call ID."""
    probe = AsyncMock(side_effect=[None, TextDecisionResult({"turn_action": ChoiceAnswer("delegate", 0.99)}, 1)])
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 0.3)
        question = "Would you like me to move the order to Saturday?"
        lead_in = "I'll request Saturday."
        initial, approved = (
            (decision("delegate"), decision("delegate", lead_in))
            if style == "json"
            else (tool_call("delegate"), tool_call("delegate", json.dumps({"lead_in": lead_in})))
        )
        async with CallHarness(initial, writer_reply(question), approved, style=style, text_decision=endpoint) as call:
            await call.delegate("Can we move my order?")
            call.port.started("del_1")
            call.port.result("del_1", question, "msg_question")
            await call.hear(question)
            await call.delegate("Yes", count=2)
            assert call.port.text().endswith("Yes")
            assert probe.await_args.kwargs["state"]["work_open"]
            assert any(
                question in message["content"] for message in probe.await_args.kwargs["state"]["routing_messages"]
            )
            request = call.request()
            assert "Choose the action in this order" not in request["messages"][0]["content"]
            assert "Choose the action in this order" in call.request(0)["messages"][0]["content"]
            if style == "json":
                schema = request["response_format"]["json_schema"]["schema"]
                ordinary = call.request(0)["response_format"]["json_schema"]["schema"]
                assert schema == {
                    **ordinary,
                    "properties": {
                        **ordinary["properties"],
                        "action": {**ordinary["properties"]["action"], "enum": ["delegate"]},
                    },
                }
            else:
                assert [tool["function"]["name"] for tool in request["tools"]] == ["delegate"]
            await call.hear(question, lead_in)
            assert not call.port.failed_turns

    asyncio.run(exercise())


@pytest.mark.parametrize("style", ["json", "tools"])
def test_full_routing_speaks_without_exposing_backend_tools(monkeypatch, style):
    """A selected local reply gives the Talker only the speech action."""
    probe = AsyncMock(side_effect=[None, TextDecisionResult({"turn_action": ChoiceAnswer("speak", 0.99)}, 1)])
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 0.3)
        reply = "The lookup is still running."
        initial = decision("delegate") if style == "json" else tool_call("delegate")
        wording = decision("speak", reply) if style == "json" else [chunk(reply), chunk(finish="stop")]
        async with CallHarness(initial, wording, style=style, text_decision=endpoint) as call:
            await call.delegate("Check my order")
            call.port.started("del_1")
            if style == "tools":
                call.context.set_tools(routing_tools(PROMPTS.cascade))
                call.context.set_tool_choice("auto")
            await call.say("Are you still checking?")
            await call.hear(reply)
            assert len(call.port.inputs) == 1
            assert probe.await_args.kwargs["state"]["work_open"]
            request = call.request()
            assert "Choose the action in this order" not in request["messages"][0]["content"]
            if style == "json":
                schema = request["response_format"]["json_schema"]["schema"]
                assert schema["properties"]["action"]["enum"] == ["speak"]
                assert schema["properties"]["hold_speech"]["type"] == ["boolean", "null"]
                assert "hold_speech" in schema["required"]
            else:
                assert not request.get("tools")
                assert "tool_choice" not in request
            assert not call.port.failed_turns

    asyncio.run(exercise())


def test_selected_prompt_only_json_keeps_the_configured_response_format(monkeypatch):
    """A prompt-only provider receives field instructions without a transport-level schema."""
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer("speak", 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 0.3)
        reply = "I can answer that."
        async with CallHarness(decision("speak", reply), text_decision=endpoint) as call:
            call.voice.routing_format = RESPONSE_FORMATS["none"]
            await call.say("Can you help?")
            await call.hear(reply)
            [request] = call.chat.requests
            assert "response_format" not in request
            system = request["messages"][0]["content"]
            assert "hold_speech" in system
            assert "Choose the action in this order" not in system

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("chosen", "worded", "handoffs"),
    [("speak", "delegate", 0), ("delegate", "speak", 1)],
)
def test_full_routing_rejects_wording_for_a_different_action(monkeypatch, chosen, worded, handoffs):
    """Wrong-action wording cannot change the decision or leak a conflicting spoken reply."""
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer(chosen, 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 0.3)
        recovered = "I can check on that."
        fallback = [decision("speak", recovered)] if chosen == "speak" else []
        async with CallHarness(decision(worded, "Incorrect wording."), *fallback, text_decision=endpoint) as call:
            await call.say("Follow up about my order")
            await call.until(lambda: call.chat.requests and not call.port.pending_turns, "settled selected action")
            assert len(call.port.inputs) == handoffs
            if chosen == "speak":
                await call.hear(recovered)
                assert len(call.chat.requests) == 2
                assert not call.port.failed_turns
            else:
                assert len(call.chat.requests) == 1
                assert not call.said()

    asyncio.run(exercise())


@pytest.mark.parametrize("style", ["json", "tools"])
@pytest.mark.parametrize("failed", ["empty", "provider"])
def test_failed_selected_speech_retries_ordinary_routing_before_handoff(monkeypatch, style, failed):
    """An empty or failed wording request can hand work over once through ordinary routing."""
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer("speak", 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 0.3)
        empty = decision("speak") if style == "json" else [chunk(finish="stop")]
        wording = empty if failed == "empty" else RuntimeError("provider unavailable")
        ordinary = decision("delegate") if style == "json" else tool_call("delegate")
        async with CallHarness(wording, ordinary, style=style, text_decision=endpoint) as call:
            await call.delegate("What's in my cart now?")
            selected, recovered = call.chat.requests
            assert "Choose the action in this order" not in selected["messages"][0]["content"]
            assert "Choose the action in this order" in recovered["messages"][0]["content"]
            assert selected["messages"][-1] == recovered["messages"][-1]
            if style == "json":
                schema = recovered["response_format"]["json_schema"]["schema"]
                assert schema["properties"]["action"]["enum"] == ["speak", "delegate", "wait"]
            else:
                assert not selected.get("tools")
                assert [tool["function"]["name"] for tool in recovered["tools"]] == ["delegate", "wait"]
            assert "What's in my cart now?" in call.port.text()
            assert not call.port.failed_turns
            probe.assert_awaited_once()

    asyncio.run(exercise())


def test_current_selected_handoff_survives_a_wording_provider_failure(monkeypatch):
    """Reserve a still-current handoff before reporting the wording failure to the pipeline."""
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer("delegate", 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 0.3)
        async with CallHarness(ConnectionError("provider unavailable"), text_decision=endpoint) as call:
            failed = call.voice.failed
            recovery = []

            def observe_reservation(active, error):
                failed(active, error)
                delivery = call.voice.input_delivery.get(id(active.plan.covers[0]), {})
                recovery.append((bool(call.voice.failures), delivery.get("state")))

            monkeypatch.setattr(call.voice, "failed", observe_reservation)
            await call.delegate("Check my order")
            assert recovery == [(False, "never_forwarded")]
            probe.assert_awaited_once()
            assert len(call.chat.requests) == len(call.port.inputs) == 1
            assert not call.said()
            assert not call.port.pending_turns

    asyncio.run(exercise())


def test_wording_failure_with_new_app_context_routes_a_fresh_snapshot(monkeypatch):
    """An ordinary retry never uses context that changed during the failed wording attempt."""
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer("speak", 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        release = asyncio.Event()
        stale = [chunk('{"action":"speak","speech":""}'), release, chunk(finish="stop")]
        app_context = "Inventory now shows two bikes."
        reply = "Two bikes are in stock."
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 0.3)
        async with CallHarness(stale, decision("speak", reply), text_decision=endpoint) as call:
            await call.say("How many bikes are in stock?")
            await call.until(lambda: len(call.chat.requests) == 1, "selected speech in flight")
            call.voice.thinking(app_context)
            release.set()
            await call.hear(reply)
            old, fresh = call.chat.requests
            assert app_context not in str(old["messages"])
            assert app_context in str(fresh["messages"])
            assert "Choose the action in this order" in fresh["messages"][0]["content"]
            probe.assert_awaited_once()
            assert not call.port.failed_turns

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("style", "stage"),
    [("json", "wording"), ("tools", "wording"), ("json", "closing"), ("json", "opening")],
    ids=["json-wording", "tool-wording", "provider-close", "provider-open-failure"],
)
def test_selected_handoff_is_reconsidered_when_worker_starts_tool_during_wording(monkeypatch, style, stage):
    """A conditional follow-up uses current work before dispatching a second handoff."""
    probe = AsyncMock(side_effect=[None, TextDecisionResult({"turn_action": ChoiceAnswer("delegate", 0.99)}, 1)])
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 0.3)
        release = asyncio.Event()
        requester = "Retry the order lookup only if the first lookup tool has not started."
        initial, worded, updated = (
            (decision("delegate"), decision("delegate", "I'll send it again."), decision("wait"))
            if style == "json"
            else (
                tool_call("delegate"),
                tool_call("delegate", json.dumps({"lead_in": "I'll send it again."}), call_id="repeat"),
                tool_call("wait", call_id="wait"),
            )
        )
        answer = "Your order ships today."
        pending = [chunk(""), release, *worded] if stage == "wording" else worded
        async with CallHarness(
            initial, pending, updated, writer_reply(answer), style=style, text_decision=endpoint
        ) as call:
            await call.delegate("Check my order")
            call.port.started("del_1")
            if stage != "wording":
                create = call.chat.create
                at_boundary = asyncio.Event()

                async def create_with_provider_pause(**options):
                    stream = await create(**options)
                    if len(call.chat.requests) == 2:
                        if stage == "opening":
                            at_boundary.set()
                            await release.wait()
                            await stream.close()
                            raise ConnectionError("wording provider unavailable")
                        close = stream.close

                        async def delayed_close():
                            at_boundary.set()
                            await release.wait()
                            await close()

                        stream.close = delayed_close
                    return stream

                monkeypatch.setattr(call.chat, "create", create_with_provider_pause)
            await call.say(requester)
            await call.until(lambda: len(call.chat.requests) == 2, "selected delegation wording")
            if stage != "wording":
                await asyncio.wait_for(at_boundary.wait(), 1)
            assert call.voice.call.plan.selected.action == "delegate"
            before = call.voice.worknote.routing_revision()
            call.port.send(
                "del_1", "response.output_item.added", item={"type": "mcp_call", "name": "get_order", "id": "lookup"}
            )
            assert call.voice.worknote.routing_revision() != before
            release.set()

            await call.until(lambda: not call.port.pending_turns, "settled conditional request")
            assert len(call.port.inputs) == 1
            assert probe.await_count == 2
            assert len(call.chat.requests) == 3
            assert "Choose the action in this order" in call.request()["messages"][0]["content"]
            assert call.request()["messages"][-1]["content"] == requester
            assert not call.port.failed_turns
            assert not call.errors
            call.port.answer("del_1", answer)
            await call.hear(answer)

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("prefix", "context_changed"),
    [("", True), (" \t\n", True), (" ", False), ("Five bikes are in stock. ", True)],
    ids=["empty-prefix", "blank-prefix", "stable-with-blank-prefix", "after-speech"],
)
def test_app_context_change_during_selected_reply_respects_started_speech(monkeypatch, prefix, context_changed):
    """Refresh a selected reply until its first words reach speech."""
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer("speak", 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 0.3)
        paused = asyncio.Event()

        class ReplyPause(asyncio.Event):
            async def wait(self):
                paused.set()
                return await super().wait()

        release = ReplyPause()
        previous = "Five bikes are in stock. You can reserve one."
        corrected = "Two bikes are in stock."
        app_context = "The latest count shows two bikes in stock."
        started_speech = bool(prefix.strip())
        reroute = context_changed and not started_speech
        remainder = previous.removeprefix(prefix) if started_speech else previous
        wording = [
            chunk('{"action":"speak","speech":' + json.dumps(prefix)[:-1]),
            release,
            chunk(json.dumps(remainder)[1:] + "}"),
            chunk(finish="stop"),
        ]
        fallback = [decision("speak", corrected)] if reroute else []
        async with CallHarness(wording, *fallback, text_decision=endpoint) as call:
            call.voice.thinking("The earlier count showed five bikes in stock.")
            await call.say("How many bikes are in stock?")
            await asyncio.wait_for(paused.wait(), 1)
            if started_speech:
                await call.until(lambda: "Five bikes are in stock." in call.tts.spoken, "first sentence goes to TTS")
            else:
                assert not call.tts.spoken
            if context_changed:
                call.voice.thinking(app_context)
            release.set()

            await call.until(lambda: not call.port.pending_turns, "settled caller turn")
            spoken = corrected if reroute else previous
            await call.hear(spoken)
            assert len(call.chat.requests) == (2 if reroute else 1)
            if reroute:
                assert app_context in str(call.request()["messages"])
                assert "Choose the action in this order" in call.request()["messages"][0]["content"]
            probe.assert_awaited_once()
            assert not call.port.inputs
            assert not call.port.failed_turns

    asyncio.run(exercise())


@pytest.mark.parametrize("style", ["json", "tools"])
def test_decisions_off_keep_ordinary_talker_prompt_and_format(monkeypatch, style):
    """With the feature disabled the Talker makes the complete routing decision as before."""
    probe = AsyncMock()
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        wording = decision("delegate") if style == "json" else tool_call("delegate")
        async with CallHarness(wording, style=style) as call:
            await call.delegate("What's in my cart now?")
            [request] = call.chat.requests
            assert "Choose the action in this order" in request["messages"][0]["content"]
            if style == "json":
                schema = request["response_format"]["json_schema"]["schema"]
                assert schema["properties"]["action"]["enum"] == ["speak", "delegate", "wait"]
            else:
                assert [tool["function"]["name"] for tool in request["tools"]] == ["delegate", "wait"]
            probe.assert_not_awaited()

    asyncio.run(exercise())


def test_full_routing_preserves_incomplete_stream_recovery(monkeypatch):
    """A selected local reply retains native recovery when its wording stops after speech started."""
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer("speak", 0.99)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 0.3)
        async with CallHarness(
            decision("speak", "Your order is still in progress.", finish="length"), text_decision=endpoint
        ) as call:
            await call.say("Are you still checking?")
            await call.until(lambda: call.port.failed_turns == 1, "streamed reply settles as incomplete")
            assert not call.port.inputs
            assert len(call.chat.requests) == 1

    asyncio.run(exercise())


@pytest.mark.parametrize("change", ["result", "tool_started"])
def test_full_routing_discards_a_decision_when_work_changes(monkeypatch, change):
    """A late classifier choice cannot steer work whose state changed during the request."""

    async def exercise():
        started, release = asyncio.Event(), asyncio.Event()

        async def classify(**kwargs):
            if kwargs["state"]["latest_caller_turn"] != "Okay":
                return None
            started.set()
            await release.wait()
            return TextDecisionResult({"turn_action": ChoiceAnswer("delegate", 0.99)}, 1)

        probe = AsyncMock(side_effect=classify)
        monkeypatch.setattr(TextDecisionClient, "decide", probe)
        endpoint = TextDecisionEndpoint("http://decision/v1", "test-decision", "route", 0.95, 1)
        async with CallHarness(
            decision("delegate"), decision("wait"), writer_reply("Your order ships today."), text_decision=endpoint
        ) as call:
            await call.delegate("Check my order")
            call.port.started("del_1")
            await call.say("Okay")
            await asyncio.wait_for(started.wait(), 1)
            result = "Your order ships today."
            if change == "result":
                call.port.answer("del_1", result)
            else:
                call.port.send(
                    "del_1",
                    "response.output_item.added",
                    item={"type": "mcp_call", "name": "get_order", "id": "lookup"},
                )
            release.set()
            if change == "tool_started":
                await call.until(lambda: len(call.chat.requests) == 2 and not call.port.pending_turns, "fresh routing")
                call.port.answer("del_1", result)
            await call.hear(result)
            assert probe.await_count == 2
            assert len(call.port.inputs) == 1
            assert not call.port.pending_turns

    asyncio.run(exercise())
