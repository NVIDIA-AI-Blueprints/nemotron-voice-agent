# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the agent reads, as text: a conductor's input, a worker's first prompt and a steering batch."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.conductor_context import (
    context,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.items import (
    WorkerAnswer,
    WorkerData,
    WorkerDraft,
    is_output_content,
    model_items,
)

from ..port import ConductorInput, Steering, WorkSummary
from .settings import HarnessPrompts


def content_text(content: object) -> str:
    """Return the text of a message's content: a string, or the text of its parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(part.get("text") or "") for part in content if isinstance(part, dict) and part.get("text"))
    return ""


def output_text(item: Mapping[str, Any] | None) -> str | None:
    """Return the text of a ``function_call_output``: a string as given, the text of content parts, else JSON."""
    if item is None:
        return None
    output = item.get("output")
    return content_text(output) if isinstance(output, str) or is_output_content(output) else json.dumps(output)


class Renderer:
    """The writer of the IM's items as the agent's prompt text, by the ``backend.harness.prompts`` templates."""

    def __init__(self, prompts: HarnessPrompts):
        """Use ``prompts``'s templates."""
        self.prompts = prompts

    def transcript(self, items: Sequence[dict]) -> str:
        """Write ``items`` as a transcript: one paragraph per message, call or output, an output naming its call."""
        names: dict[str, str] = {}
        parts = []
        for item in model_items(items):
            line = self._item(item, names)
            if line:
                parts.append(line)
        return "\n\n".join(parts)

    def _item(self, item: dict, names: dict[str, str]) -> str:
        if isinstance(item, (WorkerAnswer, WorkerDraft)):
            return item.reference()
        kind = item.get("type", "message")
        if kind == "function_call":
            names[item.get("call_id", "")] = item.get("name", "")
            return self.prompts.call.format(name=item.get("name", ""), arguments=item.get("arguments") or "{}")
        if kind == "function_call_output":
            name = names.get(item.get("call_id", ""), self.prompts.unnamed_call)
            return self.prompts.output.format(name=name, output=output_text(item))
        if kind != "message":
            return ""
        text = content_text(item.get("content")).strip()
        role = item.get("role")
        if not text or (isinstance(item, WorkerData) and role != "assistant"):
            return text
        if role == "developer":
            return f"Application context:\n{text}"
        template = self.prompts.assistant if role == "assistant" else self.prompts.user
        return template.format(text=text)

    def worker_input(self, items: Sequence[dict]) -> str:
        """Write a worker's first prompt: the task's view of the conversation."""
        return self.prompts.worker_input.format(transcript=self.transcript(items))

    def steering(self, steering: Steering) -> str:
        """Write a steering batch as text: its requests with the records."""
        return self.transcript(steering.items)

    def conductor_input(self, given: ConductorInput, *, fresh: bool) -> str:
        """Present new requests and current work in separate blocks."""
        data = context(given, fresh=fresh)
        arrivals = "\n\n".join(
            self.prompts.arrival.format(delegation=row["delegation_id"], text=self._dialogue(row["messages"]))
            for row in data["new_requests"]
        )
        works = [self._work(summary, row) for summary, row in zip(given.works, data["works"], strict=True)]
        works.append("Eligible routing targets: " + json.dumps(data["routing_targets"], ensure_ascii=False))
        if "available_worker_slots" in data:
            works.append(f"Available worker slots: {data['available_worker_slots']}")
        if given.previous_refusal:
            works.append("The previous decision was refused: " + given.previous_refusal)
        elif "placement_attempt" in data:
            works.append("The previous turn ended without a complete decision.")
        if questions := data.get("pending_clarifications"):
            works.append("Pending routing questions:\n" + self._rows(questions))
        if outcomes := data.get("control_actions"):
            works.append("Recent routing outcomes:\n" + self._rows(outcomes))
        conversation = [self._dialogue(data.get("conversation", ()))]
        if references := data.get("previous_backend_replies"):
            conversation.append("Earlier backend replies (reference only):\n" + "\n".join(references))
        return self.prompts.conductor_input.format(
            arrivals=arrivals or self.prompts.none,
            works="\n\n".join(works),
            conversation="\n\n".join(part for part in conversation if part) or self.prompts.none,
        )

    @staticmethod
    def _rows(rows: Sequence[dict]) -> str:
        return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)

    @staticmethod
    def _dialogue(messages: Sequence[dict]) -> str:
        parts = []
        for row in messages:
            role = row["role"]
            if source := row.get("source_message_id"):
                parts.append(f"Caller [{source}, sequence {row['sequence']}]: {row['text']}")
            elif role in ("user", "assistant"):
                parts.append(f"{'Caller' if role == 'user' else 'Assistant'}: {row['text']}")
            else:
                parts.append(row["text"])
        return "\n".join(parts)

    def _work(self, summary: WorkSummary, row: dict) -> str:
        tasks = []
        for task, view in zip(summary.tasks, row["tasks"], strict=True):
            state = {
                key: value
                for key, value in view.items()
                if key not in ("task_id", "brief", "answer", "question", "questions")
            }
            question = self._rows(view["questions"]) if "questions" in view else view.get("question")
            tasks.append(
                self.prompts.task.format(
                    task=task.task_id,
                    state=json.dumps(state, ensure_ascii=False),
                    seconds=round(task.seconds),
                    brief=self.prompts.brief.format(brief=task.brief) if task.brief else "",
                    question=self.prompts.question.format(question=question) if question else "",
                    steps=", ".join(task.steps) or self.prompts.none,
                    note=task.progress or self.prompts.none,
                    answer=self.prompts.answer.format(answer=view["answer"]) if "answer" in view else "",
                )
            )
        return self.prompts.work.format(
            work=summary.work_id,
            state=summary.state,
            after_call=self.prompts.after_call if summary.after_call else "",
            carrier=summary.carrier,
            requests=self._rows(row["requests"]) + "\n" if row.get("requests") else "",
            tasks="\n".join(tasks),
        )
