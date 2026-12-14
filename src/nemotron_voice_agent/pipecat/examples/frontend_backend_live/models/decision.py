# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The decision format for frontend routing and speech."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from nemotron_voice_agent.pipecat.shared.json_parsing import extract_json_object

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
    sections: int = field(default=0, kw_only=True)


@dataclass(frozen=True)
class TalkerDecision:
    """One routing or commentary decision, with separate reply, handoff, and optional numbered speech."""

    action: TalkerAction
    speech: str = ""
    diagnostics: dict = field(default_factory=dict)
    call_id: str = ""
    lead_in: str = field(default="", kw_only=True)
    sections: tuple[str, ...] | None = field(default=None, kw_only=True)


def unusable_decision(metadata: dict, reason: str) -> TalkerDecision:
    """Return a ``delegate`` decision for unusable output: no tool ran yet, so delegating never repeats an action."""
    return TalkerDecision("delegate", "", {**metadata, "recovery": reason})


def decision_from_output_text(
    text: str, metadata: dict, *, finish_reason: str | None, sections: int = 0
) -> TalkerDecision:
    """Read the completed decision and require each numbered speech field exactly once when requested."""
    if finish_reason == "length":
        return unusable_decision(metadata, "incomplete_output")
    if not (text or "").strip():
        return unusable_decision(metadata, "empty_output")
    if sections:
        try:
            data = json.loads(text, object_pairs_hook=_unique_fields)
        except ValueError:
            return unusable_decision(metadata, "invalid_json")
        keys = section_keys(sections)
        if (
            not isinstance(data, dict)
            or set(data) != {"action", *keys}
            or data["action"] != "speak"
            or any(not isinstance(data[key], str) for key in keys)
        ):
            return unusable_decision(metadata, "invalid_decision")
        wording = tuple(data[key].strip() for key in keys)
        return TalkerDecision("speak", " ".join(filter(None, wording)), metadata, sections=wording)
    data = extract_json_object(text)
    if not data:
        return unusable_decision(metadata, "invalid_json")
    if (
        set(data) not in ({"action", "speech"}, {"action", "speech", "lead_in"})
        or data["action"] not in ACTIONS
        or not isinstance(data["speech"], str)
        or not isinstance(lead_in := data.get("lead_in", ""), str)
    ):
        return unusable_decision(metadata, "invalid_decision")
    action = data["action"]
    return TalkerDecision(
        action,
        data["speech"] if action == "speak" else "",
        metadata,
        lead_in=lead_in if action == "delegate" else "",
    )


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("The reply repeats a field.")
    return fields


def section_keys(count: int) -> tuple[str, ...]:
    """Name the speech slots by their input's order within one Writer request."""
    return tuple(f"update_{index}" for index in range(1, count + 1))


def delegated(arguments: Any, diagnostics: dict) -> TalkerDecision:
    """Return the decision of a ``delegate`` call, its ``lead_in`` argument the lead-in when it is text."""
    lead_in = arguments.get("lead_in") if isinstance(arguments, Mapping) else None
    return TalkerDecision("delegate", diagnostics=diagnostics, lead_in=lead_in if isinstance(lead_in, str) else "")


def waited(arguments: Any, diagnostics: dict) -> TalkerDecision:
    """Return the decision of a ``wait`` call: nothing is said and nothing is handed over."""
    return TalkerDecision("wait", "", diagnostics)


# The routing tools, in the order they are offered and win when a reply calls more than one.
TOOL_DECISIONS: dict[str, Callable[[Any, dict], TalkerDecision]] = {
    "delegate": delegated,
    "wait": waited,
}


def decision_schema(spec: CallSpec) -> dict:
    """Return the schema for the call's actions and either one speech field or numbered speech fields."""
    speech = {"type": "string"}
    if spec.hint:
        speech["description"] = spec.hint
    properties = {"action": {"type": "string", "enum": list(spec.actions)}}
    if spec.sections:
        for index, key in enumerate(section_keys(spec.sections), 1):
            properties[key] = {**speech, "description": f"Spoken words for Update {index}. {spec.hint}".rstrip()}
    else:
        properties["speech"] = speech
    if spec.lead_in_hint is not None:
        properties["lead_in"] = {"type": "string", "description": spec.lead_in_hint}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
