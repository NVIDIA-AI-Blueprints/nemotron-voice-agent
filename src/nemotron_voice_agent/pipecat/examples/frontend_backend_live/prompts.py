# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reader of the example's ``prompts.yaml``: the talker prompts and every other text a model reads."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from string import Formatter
from typing import Any

from pydantic import StrictStr, ValidationError, ValidationInfo, field_validator

from nemotron_voice_agent.core.catalog import load_yaml_file
from nemotron_voice_agent.pipecat.runtime.utils import resolve_prompt_catalog_path
from nemotron_voice_agent.pipecat.shared.strict_settings import StrictSettings, placed


def _check_format(template: str, name: str, /, **values: str | int) -> str:
    try:
        template.format(**values)
    except (ValueError, KeyError, IndexError, AttributeError) as exc:
        placeholders = " and ".join(f"{{{key}}}" for key in values)
        raise ValueError(f"{name} must format with {placeholders}") from exc
    return template


def _has_plain_field(template: str, name: str, *, allow_string_format: bool = False) -> bool:
    fields = [
        (field, spec, conversion) for _, field, spec, conversion in Formatter().parse(template) if field is not None
    ]
    specs = ("", "s") if allow_string_format else ("",)
    conversions = (None, "s") if allow_string_format else (None,)
    return bool(fields) and all(
        field == name and spec in specs and conversion in conversions for field, spec, conversion in fields
    )


_WRITER_NOTE_FIELDS = {
    "told": "told",
    "newer": "requests",
    "heard_task_label": "task",
    "pending": "work",
    "unfinished": "text",
    "outcome": "text",
}

_WORK_TEXT_VALUES = {
    "item": {"number": 1, "state": "state", "request": "request", "update": "update"},
    "progress_item": {"number": 1, "state": "state", "update": "update"},
    "running": {"seconds": 1},
    "ended": {"steps": "steps"},
    "ended_call": {"name": "name", "status": "status"},
    "steps": {"steps": "steps"},
    "update": {"progress": "progress"},
    "request_group": {"request": "request"},
    "work_item": {"number": 1},
}


class FixedLines(StrictSettings):
    """The voice's fixed lines (``agent_prompts.Lines``), said word for word but ``intro``, which the writer words.

    An empty line says nothing. The UI bot sets ``greeting`` from its channel's ``agent_prompts.Greeting`` entry.
    """

    apology: StrictStr
    unclear: StrictStr
    lost: StrictStr
    refusal: StrictStr
    app_wait_line: StrictStr
    holding: StrictStr
    intro: StrictStr
    greeting: StrictStr = ""


class WriterNotes(StrictSettings):
    """The notes added to an update for the writer, each only when it applies."""

    told: StrictStr
    newer: StrictStr
    heard_task_label: StrictStr | None = None
    pending: StrictStr = "<pending_work>\nStill working:\n{work}\n</pending_work>"
    unfinished: StrictStr
    earlier_results: StrictStr
    outcome: StrictStr = "Outcome of the caller's request:\n{text}"
    amounts: StrictStr | None = None
    ready_cue: StrictStr | None = None
    interrupted_cue: StrictStr | None = None
    interrupted_pending_cue: StrictStr | None = None
    outcome_cue: StrictStr | None = None
    task_cue: StrictStr | None = None

    @field_validator(*_WRITER_NOTE_FIELDS)
    @classmethod
    def check_template(cls, template: str | None, info: ValidationInfo) -> str | None:
        """Check each dynamic note with its frontend placeholder."""
        if template is not None:
            field = _WRITER_NOTE_FIELDS[info.field_name]
            _check_format(template, info.field_name, **{field: field})
        return template

    @field_validator("earlier_results")
    @classmethod
    def check_earlier_results(cls, template: str) -> str:
        """Keep the full earlier result available to the Writer."""
        error = "earlier_results must format with {results} without modifying the result"
        try:
            if _has_plain_field(template, "results", allow_string_format=True):
                return template
        except ValueError as exc:
            raise ValueError(error) from exc
        raise ValueError(error)


class CallHints(StrictSettings):
    """Descriptions of the frontend model calls' JSON output fields."""

    talker: StrictStr
    lead_in: StrictStr


class RoutingTools(StrictSettings):
    """The tool-calling talker's routing tools as YAML texts; ``None`` when the prompt file has no such entry."""

    delegate: StrictStr | None = None
    wait: StrictStr | None = None


class WorkTexts(StrictSettings):
    """Labels and task descriptions in the frontend's work summary."""

    item: StrictStr
    progress_item: StrictStr
    running: StrictStr
    ended: StrictStr
    ended_call: StrictStr
    steps: StrictStr
    waiting: StrictStr
    update: StrictStr
    request_group: StrictStr = "Caller request: {request}"
    task_status: StrictStr = "Task status"
    ready_results: StrictStr = "Ready to tell"
    work_item: StrictStr = "Work item {number}"

    @field_validator(*_WORK_TEXT_VALUES)
    @classmethod
    def check_template(cls, template: str, info: ValidationInfo) -> str:
        """Check the work summary templates with the values supplied at runtime."""
        return _check_format(template, info.field_name, **_WORK_TEXT_VALUES[info.field_name])


class TranscriptText(StrictSettings):
    """The words of a delegation's input: the transcript since the last request, one labeled line per entry."""

    header: StrictStr
    omitted: StrictStr
    caller: StrictStr
    agent: StrictStr
    context: StrictStr
    instruction: StrictStr
    earlier: StrictStr
    unheard: StrictStr


class PromptSet(StrictSettings):
    """The prompt set: each field is the ``agent_prompts.Cascade`` entry of its name; a ``None`` one may be left out.

    A dotted entry name (``work_texts.item``) is a field of a nested group.
    """

    routing: StrictStr
    commentary: StrictStr
    answer: StrictStr
    progress: StrictStr
    speech_hold_note: StrictStr | None = None
    speech_check_in: StrictStr | None = None
    work_in_progress: StrictStr
    no_work_in_progress: StrictStr
    answer_ready_label: StrictStr
    typed_request_label: StrictStr
    work_texts: WorkTexts
    update_label: StrictStr
    progress_label: StrictStr | None = None
    answer_cue: StrictStr | None = None
    routing_question: StrictStr | None = None
    source_outcome: StrictStr | None = None
    notice_update: StrictStr
    attachment_note: StrictStr | None = None
    result_label: StrictStr
    context_label: StrictStr
    cut_mark: StrictStr
    transcript: TranscriptText
    writer_notes: WriterNotes
    call_hints: CallHints
    frame_before: StrictStr
    frame_after: StrictStr
    writer_frame_before: StrictStr
    writer_frame_after: StrictStr
    runtime_label: StrictStr
    decision_cue: StrictStr
    writer_rules: StrictStr
    routing_json_rules: StrictStr
    tool_frame_before: StrictStr | None = None
    tool_routing: StrictStr | None = None
    tool_rules: StrictStr | None = None
    tools: RoutingTools = RoutingTools()
    empty_turn_note: StrictStr

    @field_validator("notice_update")
    @classmethod
    def check_notice_update(cls, template: str) -> str:
        """Check the template with the same fields supplied by the frontend."""
        return _check_format(template, "notice_update", request="request", text="text")

    @field_validator("work_in_progress")
    @classmethod
    def check_work_in_progress(cls, template: str) -> str:
        """Check the heading used to wrap a work summary."""
        return _check_format(template, "work_in_progress", items="items")

    def reconnect_note(self) -> str:
        """Require supplied uncertainty context only when a frontend claims reconnect capability."""
        note = self.attachment_note
        try:
            if not note or not _has_plain_field(note, "text"):
                raise ValueError("reconnect context requires plain {text} placeholders")
        except (ValueError, KeyError, IndexError, AttributeError) as exc:
            raise ValueError("Reconnect requires a usable Cascade.attachment_note containing {text}") from exc
        return note

    def missing(self, entries: Iterable[str]) -> list[str]:
        """Return the entries among ``entries`` (dotted: ``tools.delegate``) that the prompt file lacks."""
        return [entry for entry in entries if reduce(getattr, entry.split("."), self) is None]


@dataclass(frozen=True)
class Prompts:
    """One read of the example's prompt file: the prompt set, the lines and the core's texts, and the named prompts."""

    path: Path
    agent_prompts: Mapping[str, Any]
    cascade: PromptSet
    lines: FixedLines
    core: Mapping[str, str]

    def text(self, group: str, name: str) -> str:
        """Return entry ``name`` of ``agent_prompts.<group>``, stripped; raise ``KeyError`` if missing or blank."""
        entries = self.agent_prompts.get(group)
        entries = entries if isinstance(entries, Mapping) else {}
        entry = entries.get(name)
        content = entry.get("content") if isinstance(entry, Mapping) else None
        if not isinstance(content, str):
            known = ", ".join(map(str, entries)) or "none"
            raise KeyError(f"agent_prompts.{group}.{name} was not found in {self.path}; known: {known}")
        if not content.strip():
            raise KeyError(f"agent_prompts.{group}.{name} in {self.path} has no text")
        return content.strip()

    def channel_lines(self, channel: str) -> FixedLines:
        """Return the lines with the UI bot channel's ``Greeting`` entry as its greeting, when the catalog has one."""
        entries = self.agent_prompts.get("Greeting")
        if not isinstance(entries, Mapping) or channel not in entries:
            return self.lines
        return self.lines.model_copy(update={"greeting": self.text("Greeting", channel)})

    def preset_routing(self, name: str) -> str:
        """Read optional Talker-only instructions for a catalog preset."""
        entries = self.agent_prompts.get("Routing")
        return self.text("Routing", name) if isinstance(entries, Mapping) and name in entries else ""

    def with_overrides(self, overrides: Mapping[str, str], *, editable: set[str]) -> Prompts:
        """Apply the browser's edits to this session's prompt snapshot, retaining catalog separators."""
        groups = dict(self.agent_prompts)
        for key, content in overrides.items():
            if key not in editable:
                raise ValueError(f"Prompt {key!r} is not editable for this session")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"Prompt {key!r} needs non-empty text")
            group, _, name = key.partition(".")
            entries = dict(groups[group])
            entry = entries[name]
            original = entry["content"]
            start = original[: len(original) - len(original.lstrip("\n"))]
            end = original[len(original.rstrip("\n")) :]
            entries[name] = {**entry, "content": start + content.strip("\n") + end}
            groups[group] = entries
        return _loaded(self.path, groups)


def _texts(agent_prompts: Mapping[str, Any], group: str, path: Path) -> dict[str, str]:
    """Return each entry's ``content`` in ``agent_prompts.<group>`` by its name, as written."""
    entries = agent_prompts.get(group)
    if not isinstance(entries, Mapping):
        raise KeyError(f"agent_prompts.{group} was not found in {path}")
    texts = {}
    for name, entry in entries.items():
        content = entry.get("content") if isinstance(entry, Mapping) else None
        if not isinstance(content, str):
            raise ValueError(f"agent_prompts.{group}.{name} in {path} needs a content")
        texts[str(name)] = content
    return texts


def _group[T: StrictSettings](model: type[T], groups: Mapping[str, Any], group: str, path: Path) -> T:
    """Validate ``agent_prompts.<group>`` as ``model``, a dotted entry name (``work_texts.item``) as a nested field."""
    where = f"agent_prompts.{group} in {path}"
    nested = placed(_texts(groups, group, path), f"{where}: the entry")
    try:
        return model.model_validate(nested)
    except ValidationError as error:
        raise ValueError(f"{where}: {error}{catalog_hint(path)}") from None


def catalog_hint(path: Path) -> str:
    """Point custom catalog users to the shipped prompt and tool definitions."""
    shipped = Path(__file__).with_name("prompts.yaml").resolve()
    if path.resolve() == shipped:
        return ""
    return "\nUse the Cascade, Lines, and Core entries and tool schemas from the shipped prompts.yaml."


def load_prompts() -> Prompts:
    """Read the example's prompt file: ``PROMPT_FILE_PATH``, or the ``prompts.yaml`` beside this module."""
    path = resolve_prompt_catalog_path(__file__)
    groups = load_yaml_file(path, required=True).get("agent_prompts")
    groups = groups if isinstance(groups, Mapping) else {}
    cascade = groups.get("Cascade")
    retired = {
        "json_rules",
        "writer_batch_rules",
        "call_hints.answer",
        "call_hints.progress",
        "writer_notes.heard_label",
    }
    if isinstance(cascade, Mapping):
        missing = {"writer_notes.earlier_results"} - cascade.keys()
        if "json_rules" in cascade and "writer_rules" not in cascade:
            missing.add("writer_rules")
        if missing or retired.intersection(cascade):
            active = {key: entry for key, entry in cascade.items() if key not in retired}
            if missing:
                shipped = load_yaml_file(Path(__file__).with_name("prompts.yaml"), required=True)
                active.update({key: shipped["agent_prompts"]["Cascade"][key] for key in missing})
            groups = {**groups, "Cascade": active}
    return _loaded(path, groups)


def _loaded(path: Path, groups: Mapping[str, Any]) -> Prompts:
    cascade, lines = _group(PromptSet, groups, "Cascade", path), _group(FixedLines, groups, "Lines", path)
    return Prompts(path, groups, cascade, lines, _texts(groups, "Core", path))
