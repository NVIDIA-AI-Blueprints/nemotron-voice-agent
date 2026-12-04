# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Responses items and their model-facing projections."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

from openai.types.responses import ResponseInputFileContentParam, ResponseInputImageContentParam
from pydantic import TypeAdapter, ValidationError

if TYPE_CHECKING:
    from nemotron_voice_agent.pipecat.shared.delegation_contract import CallerContext

TEXT_PART_TYPES = frozenset({"input_text", "output_text", "text"})
_MEDIA_PARTS = {
    "input_image": (TypeAdapter(ResponseInputImageContentParam), ("file_id", "image_url")),
    "input_file": (TypeAdapter(ResponseInputFileContentParam), ("file_data", "file_id", "file_url")),
}
_OUTPUT_PART_TYPES = TEXT_PART_TYPES | frozenset(_MEDIA_PARTS)


class WorkerData(dict):
    """A Core-authored worker data message with the usual wire shape and internal provenance."""

    def __init__(self, item: dict, *, starts_request: bool = True, **fields: object) -> None:
        """Record whether the item starts a request group."""
        super().__init__(item, **fields)
        self.starts_request = starts_request


class WorkRecords(dict):
    """Work state for the current worker request."""

    def __init__(self, item: dict | None = None, *, snapshot: tuple[str, str] | None = None, **fields: object) -> None:
        """Identify an optional snapshot by its task and kind for request-time projection."""
        super().__init__(item if item is not None else {}, **fields)
        self.snapshot = snapshot


class QuestionReplyRecords(WorkRecords):
    """A question snapshot and the reply references that belong to this update."""

    def __init__(self, task_id: str, questions: str, references: str) -> None:
        """Retain the original combined block, with its two parts available for projection."""
        self.questions = f"Questions at this update\n{questions}"
        self.references = f"Caller input references\n{references}"
        super().__init__(
            _message("developer", f"{self.questions}\n\n{self.references}"),
            snapshot=(task_id, "questions"),
        )


class CallerDialogue(dict):
    """One caller input with its structured transcript attached for model rendering."""

    def __init__(self, item: dict, context: CallerContext) -> None:
        """Keep its original identity and the recorded turns it represents."""
        super().__init__(item)
        self.context = context


class RoutedInput(WorkerData):
    """The conductor's assignment and the caller evidence scoped to that assignment."""

    def __init__(self, item: dict, scope: dict, *, starts_request: bool) -> None:
        """Keep the structured scope alongside the retained input item."""
        super().__init__(item, starts_request=starts_request)
        self.scope = scope


class WorkerDraft(dict):
    """Unpublished model text kept in the original worker's context."""

    def reference(self) -> str:
        """Identify the draft when the provider has no message phase."""
        return f"Earlier worker draft (not spoken):\n{message_text(self)}"


class WorkerAnswer(dict):
    """A worker's earlier answer, with its original identity for native session history."""

    def reference(self) -> str:
        """Render the answer as private reference data in a model request."""
        return f"Earlier worker answer (may not have played):\n{message_text(self)}"


def _message(role: str, text: str) -> dict:
    return {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}


def playback_note(receipt: dict) -> str:
    """State a material playback limit without exposing the receipt's bookkeeping."""
    complete = receipt.get("complete_conveyance", receipt.get("playback_state") == "complete")
    if receipt.get("kind") != "result" or complete:
        return ""
    if receipt.get("recorded_sentence_prefix"):
        return "Only part of the worker answer was recorded as played."
    return "A worker answer was ready, with no recorded speech to the caller."


def _handoff_dialogue(turns: list[tuple[int, str, str]]) -> str:
    speakers = {
        "user": "Caller",
        "assistant": "Assistant",
        "partial": "Assistant (recorded partial playback)",
        "playback": "Playback evidence",
    }
    callers = [index for index, (_, role, _) in enumerate(turns) if role == "user"]
    sections = [("Recorded conversation in this handoff", turns)]
    if callers:
        end = callers[-1] + 1
        preceding_speech = next(
            (index for index in range(end - 2, -1, -1) if turns[index][1] in ("assistant", "partial")), -1
        )
        start = next(index for index in callers if index > preceding_speech)
        sections = [
            ("Recorded conversation in this handoff", turns[:start]),
            ("Caller input in this handoff", turns[start:end]),
            ("Recorded playback after this caller input", turns[end:]),
        ]
    return "\n\n".join(
        heading + "\n" + "\n".join(f"{speakers[role]}: {text}" for _, role, text in lines)
        for heading, lines in sections
        if lines
    )


def dialogue_items(context: CallerContext, *, transcript: bool = False) -> list[dict]:
    """Render the caller's words and recorded assistant speech in order, with context separate."""
    turns = [(seq, "user", text) for seq, text in context["caller_turns"]]
    notes = context["notes"]
    for receipt in context["playback"]:
        sequence, spoken = receipt["sequence"], receipt.get("recorded_sentence_prefix")
        if note := playback_note(receipt):
            if transcript:
                turns.append((sequence, "partial", spoken) if spoken else (sequence, "playback", note))
            else:
                evidence = f"Playback evidence\nAssistant (partial playback): {spoken}\n{note}" if spoken else note
                turns.append((sequence, "developer", evidence))
        elif spoken:
            turns.append((sequence, "assistant", spoken))
    items = []
    if notes:
        text = "Application context\n" + "\n".join(dict.fromkeys(notes))
        items.append(WorkerData(_message("developer", text), starts_request=False))
    turns.sort(key=lambda turn: turn[0])
    if transcript:
        if dialogue := _handoff_dialogue(turns):
            items.append(WorkerData(_message("user", dialogue + "\n"), starts_request=False))
        return items
    for _, role, text in turns:
        item = _message(role, text)
        items.append(item)
    return items


def _scoped_context(scope: dict) -> str:
    groups = [f"Task assignment\n{scope['task_input']}"]
    turns = []
    for source in scope.get("source_message_ids", ()):
        turns.extend(
            (row.get("sequence", 0), f"Caller excerpt selected by the conductor: {row['text']}")
            for row in scope.get("source_excerpts", ())
            if row["source_message_id"] == source
        )
        for row in scope.get("playback", ()):
            if row["source_message_id"] != source:
                continue
            sequence = row.get("sequence", 0)
            note = playback_note(row)
            if spoken := row.get("recorded_sentence_prefix"):
                label = "Assistant (partial playback)" if note else "Recorded assistant speech"
                turns.append((sequence, f"{label}: {spoken}"))
            if note:
                turns.append((sequence, note))
    if turns:
        turns.sort(key=lambda turn: turn[0])
        groups.append("Relevant conversation\n" + "\n".join(text for _, text in turns))
    if notes := scope.get("notes"):
        groups.append("Application context\n" + "\n".join(notes))
    return "\n\n".join(groups)


def model_items(items: Iterable[dict]) -> Iterator[dict]:
    """Project retained items onto the model's conversation without changing their stored identities."""
    retained = tuple(items)
    current_views = {
        item.snapshot: index
        for index, item in enumerate(retained)
        if isinstance(item, WorkRecords) and not isinstance(item, QuestionReplyRecords)
    }
    snapshots: dict[tuple[str, str], str | list[dict]] = {}
    for index, item in enumerate(retained):
        if isinstance(item, CallerDialogue):
            dialogue = dialogue_items(item.context, transcript=True)
            content = item.get("content")
            parts = (
                [
                    part
                    for part in content
                    if isinstance(part, dict)
                    and isinstance(kind := part.get("type"), str)
                    and kind not in TEXT_PART_TYPES
                ]
                if isinstance(content, list)
                else []
            )
            if parts:
                if not dialogue or dialogue[-1]["role"] != "user":
                    dialogue.append(
                        WorkerData({"type": "message", "role": "user", "content": []}, starts_request=False)
                    )
                dialogue[-1]["content"].extend(parts)
            yield from dialogue
        elif isinstance(item, RoutedInput):
            yield WorkerData(_message("user", _scoped_context(item.scope) + "\n"), starts_request=False)
        elif isinstance(item, WorkRecords):
            rendered = {**item, "role": "user"}
            if item.snapshot is not None:
                if item.snapshot[1] == "work" and current_views[item.snapshot] != index:
                    continue
                reply = isinstance(item, QuestionReplyRecords)
                state = item.questions if reply else item["content"]
                if (reply and item.snapshot in current_views) or snapshots.get(item.snapshot) == state:
                    if not reply:
                        continue
                    rendered["content"] = [{"type": "input_text", "text": item.references}]
                snapshots[item.snapshot] = state
            yield WorkerData(rendered, starts_request=False)
        else:
            yield item


def is_message(item: dict) -> bool:
    """Return whether an input item is a message (a typed one may leave its ``type`` out)."""
    return item.get("type", "message") == "message"


def is_output_content(output: object) -> bool:
    """Recognize an array of content parts. Other arrays carry JSON data."""
    return (
        isinstance(output, list)
        and bool(output)
        and all(
            isinstance(part, dict) and isinstance(kind := part.get("type"), str) and kind in _OUTPUT_PART_TYPES
            for part in output
        )
    )


def validate_output_content(output: str | list) -> None:
    """Check recognized content parts before accepting a tool result."""
    if not is_output_content(output):
        return
    for part in output:
        kind = part["type"]
        if kind in TEXT_PART_TYPES:
            if not isinstance(part.get("text"), str):
                raise ValueError(f"The {kind} content must have string text")
            continue
        adapter, references = _MEDIA_PARTS[kind]
        try:
            adapter.validate_python(part, strict=True)
        except ValidationError:
            raise ValueError(f"The {kind} content has invalid fields") from None
        if not any(part.get(ref) and part[ref].strip() for ref in references):
            raise ValueError(f"The {kind} content needs a file or URL reference")


def message_text(item: dict) -> str:
    """Return the text of a message item: its ``output_text`` parts joined, or a plain string content whole."""
    content = item.get("content")
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "") for part in content or [] if isinstance(part, dict) and part.get("type") == "output_text"
    )


def input_item(item: dict) -> dict:
    """Return a history item as a Responses input item.

    A message other than an output message (one with a status) drops its ``id``.
    """
    if isinstance(item, (WorkerAnswer, WorkerDraft)):
        return _message("user", item.reference() + "\n")
    if is_message(item) and not (item.get("role") == "assistant" and "status" in item):
        return {key: value for key, value in item.items() if key != "id"}
    return item


def call_arguments(call: dict, *, preserve_invalid: bool = False) -> str | None:
    """Return sorted JSON arguments, optionally distinguishing invalid input for identity binding."""
    raw = call.get("arguments") or "{}"
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return json.dumps(("raw", raw), sort_keys=True) if preserve_invalid else None
    return json.dumps(("json", parsed) if preserve_invalid else parsed, sort_keys=True)
