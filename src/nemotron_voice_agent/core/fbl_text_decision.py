# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional Text Decisions for a finalized FBL caller turn."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from nemotron_voice_agent.core.fbl_decision import ACTIONS, TalkerAction, TalkerDecision
from nemotron_voice_agent.core.text_decision_client import TextDecisionClient

if TYPE_CHECKING:
    from nemotron_voice_agent.core.fbl_decision_models import TextDecisionEndpoint


_BACKCHANNEL_QUESTIONS = {
    "turn_action": {
        "type": "choice",
        "instructions": (
            "Classify only the latest finalized caller turn. Read the routing messages, application rules, "
            "and work state as context. Choose the normal Talker route whenever a reply, work, or a decision "
            "about work or speech may be needed."
        ),
        "criteria": {
            "backchannel": (
                "Only a passive conversational acknowledgment that needs no reply or action. It does not "
                "provide an answer, approval, or correction, request anything, or ask to start, stop, hold, "
                "or resume work or speech."
            ),
            "route": (
                "Use the normal Talker route for any request, question, answer, control, new information, "
                "uncertain intent, or application rule that calls for a response or backend work."
            ),
        },
    }
}

_ROUTING_QUESTIONS = {
    "turn_action": {
        "type": "choice",
        "instructions": (
            "Classify what the latest caller is asking for. If they ask what is true of an application "
            "record now, delegate a fresh check. If they refer to an earlier reply and ask what it said, "
            "speak from history. Application rules about lookups take precedence. Use preceding turns to "
            "tell a passive acknowledgment from an answer or approval. Select talker when uncertain."
        ),
        "criteria": {
            "wait": (
                "The caller merely acknowledges what they heard and gives no new task input. "
                "Keep existing work and queued answers going. Choose talker if the caller may be answering "
                "a question, approving a proposal, making a correction, or controlling speech."
            ),
            "speak": (
                "Ordinary conversation, a presence check, progress of work already listed, or a recap of what "
                "was already said. A recap refers to the previous reply itself. "
                "A question about the current record belongs to delegate."
            ),
            "delegate": (
                "A new lookup, a change, other backend work, or clear task input. Requests for the current "
                "or latest contents, value, or state of an application record are lookups even when earlier "
                "replies stated some details. Task input includes corrections, answers to worker questions, "
                "proposal approvals, and requests to start, stop, pause, or resume backend work."
            ),
            "talker": (
                "The intent, target, or required action is uncertain, turns may be incomplete, or the caller "
                "controls speech, including asking the agent to be quiet or to continue a pending reply. "
                "Let the Talker make the usual routing decision in these cases."
            ),
        },
    }
}


def wording_instruction(action: TalkerAction, *, tools: bool = False) -> str:
    """Give the Talker the selected action's wording task and output format."""
    style = (
        "Follow the application's language, style, disclosures, restrictions, and silence instructions. "
        "Use conversation and work status as context. Keep internal routing and reasoning private."
    )
    if action == "delegate":
        task = (
            "Write one brief, neutral acknowledgment that the request is being looked into, when speech is allowed. "
            "Leave questions, task details, and claims about actions or outcomes to the backend result."
        )
        output = (
            "Call delegate with the acknowledgment in lead_in. Omit lead_in for a silent handoff. "
            "Return no accompanying text."
            if tools
            else 'Return one JSON object with "action": "delegate", "speech": "", "hold_speech": null, '
            'and the acknowledgment in "lead_in". Use an empty "lead_in" for a silent handoff.'
        )
    else:
        task = (
            "Answer the latest caller turn directly from verified facts in the conversation and current work status. "
            "Preserve known values, totals, and units as given. A request, proposal, or handoff does not establish "
            "completion. If answering needs new information or backend work, return no speech."
        )
        output = (
            "Return only the words to speak."
            if tools
            else 'Return one JSON object with "action": "speak", the reply in "speech", '
            '"lead_in": "", and "hold_speech": null. Use an empty "speech" when you cannot answer from context.'
        )
    return "\n\n".join((task, style, output))


WORDING_FAILED = "wording_failed"


def apply_worded_route(selected: TalkerDecision, worded: TalkerDecision, *, apology: str) -> TalkerDecision:
    """Preserve the selected action and accept wording only for that action."""
    if (
        worded.action != selected.action
        or "recovery" in worded.diagnostics
        or (selected.action == "speak" and not worded.speech.strip())
    ):
        if selected.action == "speak":
            return replace(selected, speech=apology, diagnostics={**selected.diagnostics, "recovery": WORDING_FAILED})
        return selected
    return replace(
        selected,
        speech=worded.speech,
        lead_in=worded.lead_in,
        call_id=worded.call_id,
        diagnostics={**worded.diagnostics, **selected.diagnostics},
    )


def routing_state(
    caller_turn: str, messages: Sequence[dict], *, work_open: bool, answer_pending: bool, speech_held: bool
) -> dict[str, Any]:
    """Snapshot the existing Talker input as text with explicit caller and work state."""
    return {
        "latest_caller_turn": caller_turn,
        "routing_messages": [
            {"role": message["role"], "content": message["content"]}
            for message in messages
            if isinstance(message.get("content"), str) and message["content"]
        ],
        "work_open": work_open,
        "answer_pending": answer_pending,
        "speech_held": speech_held,
    }


class TextRouting:
    """Observe or select FBL routing with an optional decision service."""

    def __init__(self, endpoint: TextDecisionEndpoint, observe: Callable[..., None]):
        """Bind one session's classifier and observation hook."""
        self.mode = endpoint.mode
        self._timeout = endpoint.timeout_seconds
        self._threshold = endpoint.threshold
        self._observe = observe
        self._client = TextDecisionClient(
            base_url=endpoint.base_url, model_id=endpoint.model_id, timeout_secs=self._timeout
        )
        self._shadow: asyncio.Task | None = None
        self._last_turn: tuple[str | int, ...] | None = None

    async def decide(self, state: dict, turn: tuple[str | int, ...], *, idle: bool) -> TalkerDecision | None:
        """Keep shadow scoring off the speech path and protect held or grouped input."""
        if turn == self._last_turn:
            return None
        if self.mode == "shadow":
            if self._shadow is not None and not self._shadow.done():
                self._shadow.cancel()
                return None
            self._last_turn = turn
            self._shadow = asyncio.create_task(self._decide(state, turn), name="fbl-text-decision")
            return None
        if self.mode == "backchannel" and not idle:
            return None
        if self.mode == "route" and (len(turn) != 1 or state.get("speech_held")):
            return None
        self._last_turn = turn
        return await self._decide(state, turn)

    def record_talker(self, turn: tuple[str | int, ...], decision: TalkerDecision) -> None:
        """Correlate the route actually used with the classifier observation for the same caller input."""
        if turn and self.mode == "shadow":
            self._observe(
                "text_decision.talker",
                caller_turns=turn,
                action=decision.action,
                recovery=decision.diagnostics.get("recovery"),
            )

    async def _decide(self, state: dict, turn: tuple[str | int, ...]) -> TalkerDecision | None:
        questions = _BACKCHANNEL_QUESTIONS if self.mode == "backchannel" else _ROUTING_QUESTIONS
        try:
            async with asyncio.timeout(self._timeout):
                result = await self._client.decide(state=state, questions=questions)
        except TimeoutError:
            result = None
        choice = result.choice("turn_action") if result else ""
        confidence = result.confidence("turn_action") if result else None
        valid = choice in questions["turn_action"]["criteria"]
        self._observe(
            "text_decision.scored",
            caller_turns=turn,
            mode=self.mode,
            choice=choice if valid else "unavailable",
            confidence=confidence if confidence is not None and 0 <= confidence <= 1 else None,
            latency_ms=result.latency_ms if result else None,
        )
        if not valid or confidence is None or not self._threshold <= confidence <= 1:
            return None
        if choice == "backchannel":
            return TalkerDecision("wait", diagnostics={"text_decision": "backchannel"})
        if choice in ACTIONS:
            return TalkerDecision(cast(TalkerAction, choice), diagnostics={"text_decision": choice})
        return None

    def cancel_shadow(self) -> None:
        """Withdraw pending observation when the caller input changes."""
        if self._shadow is not None:
            self._shadow.cancel()

    async def aclose(self) -> None:
        """Cancel any outstanding observation, then close the HTTP client."""
        self.cancel_shadow()
        if self._shadow is not None:
            await asyncio.gather(self._shadow, return_exceptions=True)
        await self._client.aclose()
