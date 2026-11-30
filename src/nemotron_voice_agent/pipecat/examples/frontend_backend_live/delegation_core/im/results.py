# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How results and backend calls reach the wire: the result formats, chosen by name, and the call reports."""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING

from pydantic import StrictStr, ValidationError

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.port import Outcome
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.items import message_text
from nemotron_voice_agent.pipecat.shared.ids import uid
from nemotron_voice_agent.pipecat.shared.strict_settings import StrictSettings

if TYPE_CHECKING:
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.im.run import TaskRun
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.im.stream import ResponseWriter


class WorkerUpdate(StrictSettings):
    """A caller-facing result with optional screen detail."""

    speak: StrictStr
    display: StrictStr | None

    @classmethod
    def from_json(cls, text: str) -> WorkerUpdate | None:
        """Read the worker result without treating invalid JSON as speech."""
        try:
            update = cls.model_validate_json(text)
        except ValidationError:
            return None
        return update if update.speak.strip() else None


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


def repaired_result(response: dict, answer: str) -> WorkerUpdate | None:
    """Accept a result only when both fields copy complete lines from the finished answer."""
    messages = [item for item in response.get("output", ()) if item.get("type") == "message"]
    if len(messages) != 1:
        return None
    update = WorkerUpdate.from_json(message_text(messages[0]))
    if update is None:
        return None
    speech_source, display_source = _repair_sources(answer)
    if not _copies_lines(update.speak, speech_source) or (
        update.display is not None and not _copies_lines(update.display, display_source)
    ):
        return None
    return update


def _repair_sources(answer: str) -> tuple[str, str]:
    candidate = _envelope_source(answer) or _envelope_source(_last_paragraph(answer))
    if candidate is None:
        return answer, answer
    try:
        data = json.loads(candidate)
    except ValueError:
        return "", ""
    if not isinstance(data, dict):
        return "", ""
    speak, display = (data.get(key) for key in ("speak", "display"))
    return speak if isinstance(speak, str) else "", display if isinstance(display, str) else ""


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
    paragraph = []
    fenced = False
    for line in text.rstrip().splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not line.strip() and not fenced:
            paragraph.clear()
        else:
            paragraph.append(line)
    return "".join(paragraph)


def plain_result_fallback(text: str) -> WorkerUpdate | None:
    """Keep an unformatted answer when repair fails, without voicing a broken result envelope."""
    if not text.strip() or _envelope_source(text) is not None or _envelope_source(_last_paragraph(text)) is not None:
        return None
    return WorkerUpdate(speak=text, display=None)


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
        if _envelope_source(text) is not None:
            return WorkerUpdate.from_json(text)
        return WorkerUpdate.from_json(_last_paragraph(text))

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
