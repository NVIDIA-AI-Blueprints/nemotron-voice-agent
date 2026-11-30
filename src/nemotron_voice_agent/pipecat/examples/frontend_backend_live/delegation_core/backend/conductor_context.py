# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model conductor's view of queued requests, conversation, and work."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

from nemotron_voice_agent.pipecat.shared.delegation_contract import CALLER_EXCERPT_CHARS, CallerContext

from ..items import CallerDialogue, WorkerAnswer, dialogue_items, message_text
from .port import ConductorInput, Request, TaskSummary, WorkSummary
from .providers.translation import item_text


def _message(item: dict) -> dict | None:
    if isinstance(item, WorkerAnswer):
        return {"role": "backend_reference", "text": message_text(item)}
    if item.get("type", "message") != "message":
        return None
    text = item_text(item.get("content")).strip()
    if not text:
        return None
    role = item.get("role", "user")
    if item.get("phase") and role == "assistant":
        role = "backend_reference"
    return {"role": role, "text": text}


def _messages(
    items: Iterable[dict], contexts: Mapping[str, CallerContext], source_lines: Iterable[dict] = ()
) -> list[dict]:
    selectors = defaultdict(list)
    for line in source_lines:
        selectors[line["source_message_id"]].append(line)
    result = []
    for item in items:
        identity = item.get("id")
        context = item.context if isinstance(item, CallerDialogue) else contexts.get(identity)
        lines = selectors.get(identity, ())
        if context is not None:
            turns = iter(sorted(context["caller_turns"]))
            for spoken in dialogue_items(context):
                row = _message(spoken)
                if spoken.get("role") == "user":
                    sequence, _ = next(turns)
                    if lines and row is not None:
                        row.update(source_message_id=identity, sequence=sequence)
                if row is not None:
                    result.append(row)
        elif lines and item.get("role") == "user":
            result.extend({"role": "user", **line} for line in lines)
        else:
            row = _message(item)
            if row is not None:
                result.append(row)
    return result


def request(given: Request, contexts: Mapping[str, CallerContext]) -> dict:
    """Show each queued caller line with the source coordinates used to route it."""
    return {
        "delegation_id": given.delegation_id,
        "messages": _messages(given.input, contexts, given.caller_lines),
    }


def task(summary: TaskSummary) -> dict:
    """Show the task's assignment, state, and useful routing evidence."""
    row = {"task_id": summary.task_id, "state": summary.state}
    for key in ("brief", "progress", "continues", "successor_task_id", "successor_work_id", "steering", "verifies"):
        if value := getattr(summary, key):
            row[key] = value
    if summary.stop != "none":
        row["stop"] = summary.stop
    if summary.questions:
        row["questions"] = [
            {key: question[key] for key in ("text", "dispatch") if key in question} for question in summary.questions
        ]
    elif summary.question:
        row["question"] = summary.question
    if answer := summary.answer or summary.answer_end:
        row["answer"] = answer
    if summary.answer_publication in ("pending", "superseded"):
        row["answer_publication"] = summary.answer_publication
    steps = []
    for result in summary.tool_results:
        step = {key: result[key] for key in ("name", "outcome", "late_evidence") if result.get(key)}
        if not result.get("arguments_truncated") and result.get("arguments") not in (None, "", "{}"):
            step["arguments"] = result["arguments"]
        if step:
            steps.append(step)
    if steps:
        row["tool_outcomes"] = steps
    return row


def work(summary: WorkSummary) -> dict:
    """Show work targets and pending input without repeating the conversation."""
    requests = []
    needs_subject = any(not each.brief for each in summary.tasks)
    for index, given in enumerate(summary.requests):
        latest_update = index > 0 and index == len(summary.requests) - 1
        if given.delivery == "pending" or (index == 0 and needs_subject) or latest_update:
            text = given.caller_excerpt
            if text is None:
                rendered = _messages(given.input, {})
                text = "\n".join(message["text"] for message in rendered if message["role"] == "user")[
                    -CALLER_EXCERPT_CHARS:
                ]
            requests.append({"delegation_id": given.delegation_id, "delivery": given.delivery, "text": text})
    return {
        "work_id": summary.work_id,
        "state": summary.state,
        **({"requests": requests} if requests else {}),
        "tasks": [task(each) for each in summary.tasks],
        **({"continues_after_call": True} if summary.after_call else {}),
    }


def action(record: dict) -> dict:
    """Show the consequence of a decision without its internal publication receipt."""
    receipt = record.get("receipt") or {}
    row = {key: record[key] for key in ("kind", "sources", "state") if record.get(key)} | {
        key: receipt[key]
        for key in (
            "outcome",
            "work_id",
            "task_ids",
            "targets",
            "continuations",
            "cancelled_delegation_ids",
            "already_ended",
            "clarification_id",
            "executed",
            "input_delivery",
            "task_states",
            "error",
        )
        if receipt.get(key) is not None
    }
    if delivery := record.get("delivery"):
        row["delivery"] = delivery
    return row


def _clarification(entry: dict, given: ConductorInput, actions_by_id: Mapping[str, dict]) -> dict:
    row = {key: entry[key] for key in ("id", "question", "source_delegation_ids") if key in entry}
    if source := entry.get("source_lines"):
        row["caller_lines"] = list(source)
    else:
        row["caller_lines"] = [
            message for message in _messages(entry.get("input", ()), given.caller_context) if message["role"] == "user"
        ]
    if prior := [actions_by_id[key] for key in entry.get("accepted_action_ids", ()) if key in actions_by_id]:
        row["earlier_actions"] = prior
    return row


def context(given: ConductorInput, *, fresh: bool = False) -> dict:
    """Build the same decision data for the direct LLM and native harness adapters."""
    arrivals = [request(each, given.caller_context) for each in given.arrivals]
    pending_items = [item for each in given.arrivals for item in each.input]
    pending_ids = {item["id"] for item in pending_items if item.get("id")}
    pending_objects = {id(item) for item in pending_items}
    history = given.conversation if fresh else given.conversation[given.new_from :]
    messages = _messages(
        (item for item in history if item.get("id") not in pending_ids and id(item) not in pending_objects),
        given.caller_context,
    )
    actions_by_id = {record["id"]: action(record) for record in given.control_actions if "id" in record}
    data = {}
    if dialogue := [row for row in messages if row["role"] != "backend_reference"]:
        data["conversation"] = dialogue
    if references := [row["text"] for row in messages if row["role"] == "backend_reference"]:
        data["previous_backend_replies"] = references
    data["works"] = [work(each) for each in given.works]
    data["routing_targets"] = given.routing_targets()
    if given.available_worker_slots is not None:
        data["available_worker_slots"] = given.available_worker_slots
    if given.clarifications:
        data["pending_clarifications"] = [_clarification(each, given, actions_by_id) for each in given.clarifications]
    if actions_by_id:
        data["control_actions"] = list(actions_by_id.values())
    if given.attempt > 1:
        data["placement_attempt"] = given.attempt
    data["new_requests"] = arrivals
    return data
