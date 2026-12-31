# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The decision format for frontend routing and speech."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from nemotron_voice_agent.core.json_parsing import extract_json_object, terminal_json_object

TalkerAction = Literal["speak", "delegate", "wait"]
ACTIONS = get_args(TalkerAction)
# The parser's reasons, so a caller can tell an unusable decision from the model's own delegation.
UNUSABLE = frozenset({"empty_output", "invalid_json", "invalid_decision", "incomplete_output"})


@dataclass(frozen=True)
class CallSpec:
    """What one model call is, stated by its caller: nothing about a call is inferred from its actions."""

    role: str
    actions: tuple[str, ...]
    hint: str
    lead_in_hint: str | None = None


@dataclass(frozen=True)
class TalkerDecision:
    """One routing or commentary decision, with separate reply and handoff text."""

    action: TalkerAction
    speech: str = ""
    diagnostics: dict = field(default_factory=dict)
    call_id: str = ""
    lead_in: str = field(default="", kw_only=True)
    hold_speech: bool | None = field(default=None, kw_only=True)


def unusable_decision(metadata: dict, reason: str) -> TalkerDecision:
    """Return a ``delegate`` decision for unusable output: no tool ran yet, so delegating never repeats an action."""
    return TalkerDecision("delegate", "", {**metadata, "recovery": reason})


def floored(decision: TalkerDecision, *, work_open: bool, holding: str) -> TalkerDecision:
    """Resolve unusable routing output and treat an empty local reply as silence."""
    if decision.diagnostics.get("recovery") in UNUSABLE:
        return after_failure(decision.diagnostics, work_open=work_open, holding=holding)
    if decision.action != "speak" or decision.speech.strip():
        return decision
    return TalkerDecision("wait", "", {**decision.diagnostics, "recovery": "empty_speak"})


def after_failure(diagnostics: dict, *, work_open: bool, holding: str) -> TalkerDecision:
    """Keep a failed decision local while work is open, or delegate once when idle."""
    if not work_open:
        return TalkerDecision("delegate", "", diagnostics)
    if not holding.strip():
        return TalkerDecision("wait", "", diagnostics)
    held = {**diagnostics, "recovery": "holding", "failed": diagnostics.get("recovery")}
    return TalkerDecision("speak", holding, held)


def speech_hold_change(decision: TalkerDecision, *, from_caller: bool, routing_failed: bool) -> bool | None:
    """Change the speech hold only on a usable caller decision."""
    if not from_caller or routing_failed or "recovery" in decision.diagnostics:
        return None
    return decision.hold_speech if decision.action == "wait" else False


def decision_from_output_text(text: str, metadata: dict, *, finish_reason: str | None) -> TalkerDecision:
    """Read the completed routing decision."""
    if finish_reason not in (None, "stop"):
        return unusable_decision(metadata, "incomplete_output")
    if not (text or "").strip():
        return unusable_decision(metadata, "empty_output")
    data = extract_json_object(text)
    if not data:
        return unusable_decision(metadata, "invalid_json")
    hold = data.get("hold_speech")
    if (
        set(data) - {"lead_in", "hold_speech"} != {"action", "speech"}
        or data["action"] not in ACTIONS
        or not isinstance(data["speech"], str)
        or not isinstance(lead_in := data.get("lead_in", ""), str)
        or (hold is not None and not isinstance(hold, bool))
    ):
        return unusable_decision(metadata, "invalid_decision")
    action = data["action"]
    return TalkerDecision(
        action,
        data["speech"] if action == "speak" else "",
        metadata,
        lead_in=lead_in if action == "delegate" else "",
        hold_speech=hold if action == "wait" else None,
    )


def speech_from_output_text(
    text: str | None, metadata: dict, *, finish_reason: str | None, invalid: bool = False
) -> TalkerDecision:
    """Accept Writer speech only when the model finished, including a deliberate empty reply."""
    if invalid or (text is not None and not isinstance(text, str)):
        return unusable_decision(metadata, "invalid_decision")
    if finish_reason != "stop":
        return unusable_decision(metadata, "incomplete_output")
    if (speech := writer_text(text or "")) is None:
        return unusable_decision(metadata, "invalid_decision")
    return TalkerDecision("speak", speech, metadata)


def writer_text(text: str) -> str | None:
    """Accept plain Writer speech or deliberate silence and reject a structured response."""
    speech = text.strip()
    return speech if terminal_json_object(speech) is None else None


def delegated(arguments: Any, diagnostics: dict) -> TalkerDecision:
    """Return the decision of a ``delegate`` call, its ``lead_in`` argument the lead-in when it is text."""
    lead_in = arguments.get("lead_in") if isinstance(arguments, Mapping) else None
    return TalkerDecision("delegate", diagnostics=diagnostics, lead_in=lead_in if isinstance(lead_in, str) else "")


def waited(arguments: Any, diagnostics: dict) -> TalkerDecision:
    """Return the silent decision, with an optional caller-requested change to queued speech."""
    hold = arguments.get("hold_speech") if isinstance(arguments, Mapping) else None
    if hold is not None and not isinstance(hold, bool):
        return unusable_decision(diagnostics, "invalid_decision")
    return TalkerDecision("wait", diagnostics=diagnostics, hold_speech=hold)


# The routing tools, in the order they are offered and win when a reply calls more than one.
TOOL_DECISIONS: dict[str, Callable[[Any, dict], TalkerDecision]] = {
    "delegate": delegated,
    "wait": waited,
}


def decision_schema(spec: CallSpec) -> dict:
    """Return the decision schema, keeping the Talker's fields when actions are constrained."""
    speech = {"type": "string"}
    if spec.hint:
        speech["description"] = spec.hint
    properties = {"action": {"type": "string", "enum": list(spec.actions)}, "speech": speech}
    if spec.lead_in_hint is not None:
        properties["lead_in"] = {"type": "string", "description": spec.lead_in_hint}
    if spec.role == "talker" or "wait" in spec.actions:
        properties["hold_speech"] = {
            "type": ["boolean", "null"],
            "description": "For wait, true pauses speech and false resumes it. Use null otherwise.",
        }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
