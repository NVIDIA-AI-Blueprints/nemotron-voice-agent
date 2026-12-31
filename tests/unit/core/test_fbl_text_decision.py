# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test Text Decision scheduling and eligibility without a model server."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from nemotron_voice_agent.core.fbl_decision import TalkerDecision
from nemotron_voice_agent.core.fbl_decision_models import DecisionModelsConfig, TextDecisionEndpoint
from nemotron_voice_agent.core.fbl_prompts import load_prompts
from nemotron_voice_agent.core.fbl_requests import Layout
from nemotron_voice_agent.core.fbl_text_decision import (
    WORDING_FAILED,
    TextRouting,
    apply_worded_route,
    routing_state,
    wording_instruction,
)
from nemotron_voice_agent.core.text_decision_client import ChoiceAnswer, TextDecisionClient, TextDecisionResult


def test_shadow_can_record_talker_while_provider_waits(monkeypatch):
    """A slow shadow never blocks or decides the turn and is cancelled at session close."""

    async def exercise():
        started, blocked, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def classify(self, **options):
            assert set(options["questions"]["turn_action"]["criteria"]) == {"wait", "speak", "delegate", "talker"}
            started.set()
            try:
                await blocked.wait()
            finally:
                cancelled.set()

        monkeypatch.setattr(TextDecisionClient, "decide", classify)
        observe = Mock()
        classifier = TextRouting(TextDecisionEndpoint("http://decision/v1", "test", "shadow", 0.95, 1), observe)
        try:
            async with asyncio.timeout(0.1):
                assert await classifier.decide({}, (1,), idle=False) is None
                await started.wait()
                classifier.record_talker((1,), TalkerDecision("delegate"))
            observe.assert_called_once_with("text_decision.talker", caller_turns=(1,), action="delegate", recovery=None)
            assert not cancelled.is_set()
        finally:
            await classifier.aclose()
        assert cancelled.is_set()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("choice", "confidence", "expected"),
    [
        ("wait", 0.99, "wait"),
        ("speak", 0.99, "speak"),
        ("delegate", 0.99, "delegate"),
        ("delegate", 0.94, None),
        ("wait", None, None),
        ("talker", 0.99, None),
        ("backchannel", 0.99, None),
    ],
)
def test_route_uses_the_same_classifier_during_active_work(monkeypatch, choice, confidence, expected):
    """Score complete caller turns with their conversation and work state in the new mode."""
    monkeypatch.delenv("DISABLED_SERVICE_SLOTS", raising=False)
    configured = DecisionModelsConfig.model_validate({"text": {"mode": "route"}})
    assert configured.services() == {"text-decisions": ["nemotron-decision-8b"]}
    probe = AsyncMock(return_value=TextDecisionResult({"turn_action": ChoiceAnswer(choice, confidence)}, 1))
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        classifier = TextRouting(TextDecisionEndpoint("http://decision/v1", "test", "route", 0.95, 1), Mock())
        state = routing_state(
            "Yes",
            [{"role": "assistant", "content": "Should I change the date?"}],
            work_open=True,
            answer_pending=False,
            speech_held=False,
        )
        try:
            result = await classifier.decide(state, (1,), idle=False)
            assert (result.action if result else None) == expected
            assert probe.await_args.kwargs["state"] == state
            assert await classifier.decide(state, (1,), idle=False) is None
            probe.assert_awaited_once()
        finally:
            await classifier.aclose()

    asyncio.run(exercise())


def test_route_leaves_held_speech_and_grouped_turns_to_talker(monkeypatch):
    """Keep user-controlled speech and combined input on the normal route."""
    probe = AsyncMock()
    monkeypatch.setattr(TextDecisionClient, "decide", probe)

    async def exercise():
        classifier = TextRouting(TextDecisionEndpoint("http://decision/v1", "test", "route", 0.95, 1), Mock())
        try:
            assert await classifier.decide({"speech_held": True}, (1,), idle=False) is None
            assert await classifier.decide({"speech_held": False}, (1, 2), idle=False) is None
            probe.assert_not_awaited()
        finally:
            await classifier.aclose()

    asyncio.run(exercise())


def test_wording_can_supply_words_but_cannot_change_the_selected_route():
    """Preserve an accepted route when the Talker words a different one."""
    delegate = TalkerDecision("delegate", diagnostics={"text_decision": "delegate"})
    speak = TalkerDecision("speak", diagnostics={"text_decision": "speak"})
    with_lead_in = TalkerDecision("delegate", call_id="model-call", lead_in="I will check.")
    assert apply_worded_route(delegate, with_lead_in, apology="Sorry.") == TalkerDecision(
        "delegate", diagnostics=delegate.diagnostics, call_id="model-call", lead_in="I will check."
    )
    assert apply_worded_route(speak, with_lead_in, apology="Sorry.") == TalkerDecision(
        "speak", "Sorry.", {**speak.diagnostics, "recovery": WORDING_FAILED}
    )
    assert apply_worded_route(delegate, TalkerDecision("speak", "Your order shipped."), apology="Sorry.") == delegate
    assert (
        apply_worded_route(
            delegate, TalkerDecision("delegate", diagnostics={"recovery": "empty_output"}), apology="Sorry."
        )
        == delegate
    )


def test_selected_wording_keeps_app_and_work_context_without_routing_guidance():
    """Only an ordinary routing request asks the model to pick an action."""
    prompts = load_prompts().cascade
    layout = Layout(prompts, preset_routing="Delegate all fresh checks.")
    args = ("Use dollars and cents.", "An order lookup is running.", "The caller cut the previous reply.")
    ordinary = layout.routing(*args)
    selected = layout.routing(*args, wording=wording_instruction("speak"))

    assert args[0] in selected.system
    assert prompts.routing in ordinary.system
    assert prompts.routing not in selected.system
    assert layout.preset_routing not in selected.system
    assert prompts.decision_cue in ordinary.tail
    assert prompts.decision_cue not in selected.tail
    assert all(value in selected.tail for value in args[1:])
    assert selected.calls


@pytest.mark.parametrize("answer", [None, ChoiceAnswer("route", 0.99), ChoiceAnswer("backchannel", 0.94)])
def test_bad_or_uncertain_classification_keeps_talker(monkeypatch, answer):
    """An unavailable, routing, or low-confidence answer does not bypass the Talker."""
    result = TextDecisionResult({"turn_action": answer}, 1) if answer else None
    monkeypatch.setattr(TextDecisionClient, "decide", AsyncMock(return_value=result))

    async def exercise():
        classifier = TextRouting(TextDecisionEndpoint("http://decision/v1", "test", "backchannel", 0.95, 1), Mock())
        try:
            assert await classifier.decide({}, (1,), idle=True) is None
        finally:
            await classifier.aclose()

    asyncio.run(exercise())
