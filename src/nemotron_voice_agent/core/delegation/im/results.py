# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How results and backend calls reach the wire: the result formats, chosen by name, and the call reports."""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING

from pydantic import StrictStr, ValidationError

from nemotron_voice_agent.core.delegation.backend.port import (
    Outcome,
    message_phase,
)
from nemotron_voice_agent.core.delegation.items import message_text
from nemotron_voice_agent.core.ids import uid
from nemotron_voice_agent.core.json_parsing import is_utf8_text, terminal_json_object
from nemotron_voice_agent.core.strict_settings import StrictSettings

if TYPE_CHECKING:
    from nemotron_voice_agent.core.delegation.im.run import TaskRun
    from nemotron_voice_agent.core.delegation.im.stream import ResponseWriter


class WorkerUpdate(StrictSettings):
    """A caller-facing result with optional screen detail."""

    speak: StrictStr
    display: StrictStr | None

    @classmethod
    def from_json(
        cls, text: str, *, allow_literal_lines: bool = False, allow_empty_speech: bool = False
    ) -> WorkerUpdate | None:
        """Read the worker result without treating invalid JSON as speech."""
        fields = _result_fields(text, allow_literal_lines=allow_literal_lines)
        if fields is None:
            return None
        try:
            update = cls.model_validate_json(json.dumps(fields) if allow_literal_lines else text)
        except ValidationError:
            return None
        return update if allow_empty_speech or update.speak.strip() else None


_WORKER_RESULT_FORMAT = {
    "type": "json_schema",
    "name": "worker_result",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"speak": {"type": "string"}, "display": {"type": ["string", "null"]}},
        "required": ["speak", "display"],
        "additionalProperties": False,
    },
}


def result_repair_input(instructions: str, text: str) -> dict:
    """Give the optional formatting call just the completed answer."""
    return {
        "instructions": instructions,
        "input": [
            {
                "role": "user",
                "type": "message",
                "content": [{"type": "input_text", "text": json.dumps({"answer": text}, ensure_ascii=False)}],
            }
        ],
        "reasoning": {"effort": "none"},
        "text": {"format": _WORKER_RESULT_FORMAT},
    }


def empty_result(text: str) -> bool:
    """Identify a valid result pair with no speech or display detail."""
    update = _parse_result(text, allow_empty_speech=True)
    return update is not None and not (update.speak.strip() or (update.display or "").strip())


def result_retry_input(request: dict, history: list[dict]) -> dict:
    """Keep the worker context for a final reply, with the paired format and no tools."""
    return {
        **request,
        "input": history,
        "text": {**(request.get("text") or {}), "format": _WORKER_RESULT_FORMAT},
        "tools": [],
        "tool_choice": "none",
        "_restricted_tools": True,
    }


def recovered_result(response: dict, original: str | None) -> tuple[WorkerUpdate | None, str | None]:
    """Validate a recovered answer, preserving the source text when formatting an existing reply."""
    output = response.get("output")
    if not isinstance(output, list) or any(
        not isinstance(item, dict) or item.get("type") not in ("message", "reasoning") for item in output
    ):
        return None, "unexpected_output"
    messages = [item for item in output if item.get("type") == "message"]
    if len(messages) != 1 or (original is None and message_phase(messages[0]) != "final_answer"):
        return None, "unexpected_output"
    try:
        text = message_text(messages[0])
    except TypeError:
        return None, "unexpected_output"
    update = WorkerUpdate.from_json(text, allow_empty_speech=original is not None)
    if update is None:
        return None, "invalid_format"
    if original is None:
        return update, None
    speech_source, display_source = _repair_sources(original)
    display = update.display
    speech_copied = bool(update.speak.strip()) and _copies_lines(update.speak, speech_source)
    if display and display.strip():
        if not _copies_lines(display, display_source):
            return None, "changed_content"
        if speech_copied:
            return update, None
        if (fallback := result_fallback(original)) is not None:
            return WorkerUpdate(speak=fallback.speak, display=display), None
    elif speech_copied:
        fallback = result_fallback(original)
        return WorkerUpdate(speak=update.speak, display=fallback.display if fallback else None), None
    return None, "changed_content" if update.speak.strip() else "invalid_format"


def _repair_sources(answer: str) -> tuple[str, str]:
    candidate = _recovery_envelope(answer)
    if candidate is None:
        return answer, answer
    data = _result_fields(candidate, allow_literal_lines=True)
    if data is None:
        return "", ""
    speak, display = (data.get(key) for key in ("speak", "display"))
    return speak if isinstance(speak, str) else "", display if isinstance(display, str) else ""


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Repeated worker result field")
    return fields


def _result_fields(candidate: str, *, allow_literal_lines: bool) -> dict[str, object] | None:
    """Read an unambiguous object, optionally allowing literal line breaks and tabs in its strings."""
    if allow_literal_lines and any(ord(char) < 32 and char not in "\r\n\t" for char in candidate):
        return None
    try:
        data = json.loads(candidate, strict=not allow_literal_lines, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _copies_lines(text: str, source: str) -> bool:
    remaining = iter(source.splitlines())
    return all(line in remaining for line in text.splitlines() if line.strip())


def _envelope_source(text: str) -> str | None:
    text = text.strip()
    opening, _, body = text.partition("\n")
    if opening.rstrip().lower() in ("```", "```json"):
        text = body.removesuffix("\n```").lstrip()
    return text if text.startswith("{") else None


def _last_paragraph(text: str) -> str:
    """Find the last paragraph outside fences and unfinished result objects."""
    paragraph = []
    fenced = incomplete_result = False
    for line in text.rstrip().splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not line.strip() and not (fenced or incomplete_result):
            incomplete_result = _incomplete_result("".join(paragraph))
            if not incomplete_result:
                paragraph.clear()
                continue
        paragraph.append(line)
    return "".join(paragraph)


def _incomplete_result(text: str) -> bool:
    candidate = _envelope_source(text)
    if candidate is None:
        return False
    fields = candidate[1:].lstrip()
    decoder = json.JSONDecoder(strict=False)
    try:
        key, end = decoder.raw_decode(fields)
    except (ValueError, RecursionError):
        return False
    if not isinstance(key, str) or key not in WorkerUpdate.model_fields or not fields[end:].lstrip().startswith(":"):
        return False
    try:
        decoder.raw_decode(candidate)
    except (ValueError, RecursionError):
        return True
    return False


def _container_end(text: str, start: int, limit: int, decoder: json.JSONDecoder) -> int | None:
    """Find the boundary of a JSON-like container even if some of its values are invalid."""
    closing = {"{": "}", "[": "]"}
    expected = []
    while start < limit:
        char = text[start]
        if char == '"':
            try:
                _, start = decoder.raw_decode(text, start)
            except ValueError:
                return None
            continue
        if char in closing:
            expected.append(closing[char])
        elif char == expected[-1]:
            expected.pop()
            if not expected:
                return start + 1
        start += 1
    return None


def _closed_fences(prefix: str) -> dict[int, int]:
    """Find code blocks that have both fences before the result."""
    blocks = {}
    opening = None
    end = 0
    for line in prefix.splitlines(keepends=True):
        start, end = end, end + len(line)
        if opening is None and line.lstrip().startswith("```"):
            opening = start
        elif opening is not None and line.strip() == "```":
            blocks[opening], opening = end, None
    return blocks


def _nested_result(text: str, start: int) -> bool:
    """Reject a claimed result inside an earlier object or array."""
    decoder = json.JSONDecoder(strict=False)
    prefix = text[:start]
    fences = _closed_fences(prefix)
    consumed = 0
    for index, char in enumerate(prefix):
        if index in fences and index >= consumed:
            consumed = fences[index]
        if index < consumed or char not in "{[":
            continue
        try:
            _, consumed = decoder.raw_decode(text, index)
        except json.JSONDecodeError as error:
            first = index + 1
            while first < len(text) and text[first].isspace():
                first += 1
            if error.pos <= first and not text.startswith('"', first):
                continue
            boundary = _container_end(text, index, start, decoder)
            if boundary is None:
                return True
            consumed = boundary
        except RecursionError:
            return True
        if consumed > start:
            return True
    return False


def _result_envelope(text: str) -> str | None:
    """Find the finished pair or identify a broken pair before considering plain speech."""
    candidate = terminal_json_object(text, allow_prefix=True, strict=False, allow_incomplete=True)
    if candidate is not None:
        try:
            fields = json.loads(candidate, strict=False)
        except (ValueError, RecursionError):
            if _incomplete_result(candidate):
                return candidate
        else:
            return candidate if WorkerUpdate.model_fields.keys() & fields.keys() else None
    return _envelope_source(text) or _envelope_source(_last_paragraph(text))


def _unrelated_suffix(text: str, decoder: json.JSONDecoder) -> bool:
    """Allow trailing prose and metadata while rejecting competing result objects."""
    start = text.find("{")
    while start != -1:
        try:
            _, end = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            literal, close, _ = text[start + 1 :].partition("}")
            if not close or ":" in literal or literal.lstrip().startswith('"'):
                return False
            start = text.find("{", start + 1)
            continue
        fields = _result_fields(text[start:end], allow_literal_lines=True)
        if fields is None or WorkerUpdate.model_fields.keys() & fields.keys():
            return False
        start = text.find("{", end)
    return True


def _standalone_result(text: str, decoder: json.JSONDecoder) -> tuple[str, str] | None:
    """Find a line-leading result and its suffix, skipping complete metadata and fenced examples."""
    offset = consumed = 0
    fenced = blocked = found_nested = False
    for line in text.splitlines(keepends=True):
        start = offset
        offset += len(line)
        if start < consumed:
            continue
        visible = line.strip()
        if not visible and not fenced:
            blocked = False
        json_fence = visible.lower() in ("```", "```json")
        if not (fenced or blocked) and (json_fence or visible.startswith(("{", "["))):
            source = text[offset if json_fence else start :].lstrip()
            if source.startswith(("{", "[")):
                try:
                    fields, end = decoder.raw_decode(source)
                except (ValueError, RecursionError):
                    if _incomplete_result(source):
                        return source, ""
                    blocked = True
                else:
                    if isinstance(fields, dict) and WorkerUpdate.model_fields.keys() & fields.keys():
                        if not _nested_result(text, len(text) - len(source)):
                            return source[:end], source[end:]
                        found_nested = True
                    consumed = len(text) - len(source) + end
        if visible.startswith("```"):
            fenced = not fenced
    return ("", "") if found_nested else None


def _recovery_envelope(text: str) -> str | None:
    """Isolate a standalone result or return an empty string for ambiguous structured output."""
    envelope = _result_envelope(text)
    if envelope is not None and (fields := _result_fields(envelope, allow_literal_lines=True)) is not None:
        if WorkerUpdate.model_fields.keys() & fields.keys() and _nested_result(text, text.rfind(envelope)):
            return ""
        return envelope

    decoder = json.JSONDecoder(strict=False)
    found = _standalone_result(text, decoder)
    if found is None:
        return envelope
    result, suffix = found
    return result if _unrelated_suffix(suffix, decoder) else ""


def _parse_result(text: str, *, allow_empty_speech: bool = False) -> WorkerUpdate | None:
    candidate = _result_envelope(text)
    if candidate is None:
        return None
    update = WorkerUpdate.from_json(candidate, allow_literal_lines=True, allow_empty_speech=allow_empty_speech)
    if update is not None and _nested_result(text, text.rfind(candidate)):
        return None
    return update


def result_fallback(text: str) -> WorkerUpdate | None:
    """Recover plain speech or the usable fields of an existing result."""
    envelope = _recovery_envelope(text)
    if envelope is None:
        return WorkerUpdate(speak=text, display=None) if text.strip() and is_utf8_text(text) else None
    fields = _result_fields(envelope, allow_literal_lines=True)
    if fields is not None and fields.keys() <= WorkerUpdate.model_fields.keys():
        speak, display = (fields.get(key) for key in ("speak", "display"))
        if is_utf8_text(speak) and speak.strip():
            return WorkerUpdate(speak=speak, display=display if is_utf8_text(display) else None)
    return None


class ResultFormat:
    """Plain results, with all content available for speech."""

    def __init__(self, note: str = ""):
        """Carry the format's note (``texts.result_formats[name]``), which the IM adds to every task's instructions."""
        self.note = note

    def tools(self) -> tuple[str, ...]:
        """Return the names of the work tools this format offers every task."""
        return ()

    def pairs_output(self, request: Mapping) -> bool:
        """Whether this task uses Core's paired worker result."""
        return False

    def update(self, text: str, *, paired: bool) -> WorkerUpdate | None:
        """Normalize a worker's output, keeping explicitly requested formats intact."""
        if not paired:
            return WorkerUpdate(speak=text, display=None)
        return _parse_result(text)

    def publish_display(self, writer: ResponseWriter, text: str, label: str) -> None:
        """Publish screen detail when the format supports it."""


class SpeakDisplay(ResultFormat):
    """A speech answer with optional screen detail and an intermediate display tool."""

    def tools(self) -> tuple[str, ...]:
        """Return ``show``, which puts the display on the screen."""
        return ("show",)

    def pairs_output(self, request: Mapping) -> bool:
        """Use the paired output when the caller did not set a text format."""
        return not (request.get("text") or {}).get("format")

    def publish_display(self, writer: ResponseWriter, text: str, label: str) -> None:
        """Publish screen text through the existing display event."""
        call_id = uid("call")
        writer.mcp_started({"call_id": call_id, "name": "show", "arguments": json.dumps({"display": text})}, label)
        writer.mcp_ended(call_id, text, "done")


class CallReports:
    """A call the backend runs, as an official ``mcp_call`` item from its start to its outcome."""

    def __init__(self, *, retain_output: bool = False):
        """Track completed display publications for subsequent conversation history when requested."""
        self.retain_output = retain_output

    def started(self, task: TaskRun, call: dict, label: str) -> None:
        """Write the call's item as it starts, ``in_progress``, labeled with its tool source."""
        task.work.write(lambda writer: writer.mcp_started(call, label))

    def ended(self, task: TaskRun, call_id: str, output: str, outcome: Outcome) -> None:
        """Write the call's end into the response that holds it: its event, then its item with the output or error."""
        on_written = partial(task.published_calls.add, call_id) if self.retain_output and outcome == "done" else None
        if not task.session.book.mcp_ended(call_id, output, outcome, on_written=on_written):
            task.work.write(lambda writer: writer.mcp_ended(call_id, output, outcome, on_written=on_written))


class ControlCalls(CallReports):
    """A control call of the IM's own, such as ``cancel_work``: it changes nothing in the world, so it has no item."""

    def started(self, task: TaskRun, call: dict, label: str) -> None:
        """Write nothing."""

    def ended(self, task: TaskRun, call_id: str, output: str, outcome: Outcome) -> None:
        """Write nothing."""


RESULT_FORMATS: Mapping[str, type[ResultFormat]] = {"plain": ResultFormat, "speak_display": SpeakDisplay}
