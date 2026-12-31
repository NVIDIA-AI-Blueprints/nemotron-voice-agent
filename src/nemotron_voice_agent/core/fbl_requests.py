# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model request layout and context limits for Frontend/Backend Live."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from nemotron_voice_agent.core.delegation_contract import MAX_TRANSCRIPT_CHARS
from nemotron_voice_agent.core.ids import approx_tokens

if TYPE_CHECKING:
    from nemotron_voice_agent.core.fbl_prompts import PromptSet

JSON_ROUTING_ENTRIES = ("frame_before", "routing", "routing_json_rules")


def message_tokens(message: dict) -> int:
    """Estimate one model message's tokens, including its role and framing."""
    return approx_tokens(json.dumps(message, ensure_ascii=False))


def retain_handoff_entries(
    costs: Mapping[int, int],
    *,
    required: set[int],
    preferred: int | None,
    optional: Mapping[int, int],
) -> set[int]:
    """Keep whole recent transcript entries under the handoff limit after required evidence."""
    kept = set(required)
    remaining = MAX_TRANSCRIPT_CHARS - sum(costs[sequence] for sequence in kept)
    if preferred is not None and preferred not in kept and costs[preferred] <= remaining:
        kept.add(preferred)
        remaining -= costs[preferred]
    for sequence in reversed(sorted(costs)):
        if sequence not in kept:
            cost = costs[sequence]
            if cost > remaining:
                break
            kept.add(sequence)
            remaining -= cost
    for sequence in reversed(sorted(optional)):
        if (cost := optional[sequence]) <= remaining:
            kept.add(sequence)
            remaining -= cost
    return kept


def fit_answer_prefix[T](
    batch: tuple[T, ...],
    boundaries: Sequence[int],
    fits: Callable[[tuple[T, ...]], bool],
    *,
    earlier_results: Callable[[tuple[T, ...]], set[T]],
) -> tuple[T, ...]:
    """Choose the longest fitting prefix below the full batch, or keep its first indivisible section."""
    if earlier := earlier_results(batch):

        def keeps_corrections(end: int) -> bool:
            prefix = batch[:end]
            exposed = earlier.intersection(prefix)
            return not exposed or exposed.issubset(earlier_results(prefix))

        boundaries = [end for end in boundaries[:-1] if keeps_corrections(end)] + [len(batch)]
    for end in reversed(boundaries[1:-1]):
        prefix = batch[:end]
        if fits(prefix):
            return prefix
    return batch[: boundaries[0]]


def routing_question_context(
    caller: Sequence[tuple[str | None, int | None, str]],
    sources: Sequence[str],
    request: Callable[[str], str],
    first_sequence: Callable[[str], int | None],
) -> str:
    """Keep a routing question's input and later turns, including locally handled turns."""
    visible = {source for source, _, _ in caller}
    missing = [source for source in sources if source not in visible]
    missing_sequences = [first_sequence(source) for source in missing]
    first_missing = min((sequence for sequence in missing_sequences if sequence is not None), default=None)
    rows = [
        f"- Request for this update: {json.dumps(wording, ensure_ascii=False)}"
        for source in missing
        if (wording := request(source))
    ]
    later = False
    for source, sequence, words in caller:
        if source in sources:
            label = "Request for this update"
            later = True
        elif later or (first_missing is not None and sequence is not None and sequence > first_missing):
            label = "Later caller turn"
        elif missing and (sequence is None or None in missing_sequences):
            label = "Retained caller turn"
        else:
            continue
        rows.append(f"- {label}: {json.dumps(words, ensure_ascii=False)}")
    return "\n".join(rows)


def missing_caller_request(
    part: tuple[int, str] | None,
    request_turns: Mapping[int, tuple[str, tuple[tuple[int, str], ...]]],
    *,
    shown_requests: set[int],
    shown_turns: set[int | None],
    shared_sources: Collection[str],
    shown_sources: Collection[str] = (),
) -> str:
    """Recover only caller words absent from this Writer request."""
    if part is None or part[0] in shown_requests:
        return ""
    order, fallback = part
    source, turns = request_turns.get(order, (None, ()))
    if source in shared_sources:
        return ""
    shown_requests.add(order)
    if not turns:
        return "" if source in shown_sources else fallback
    missing = [words for sequence, words in turns if sequence not in shown_turns]
    shown_turns.update(sequence for sequence, _ in turns)
    return "\n".join(missing)


def projected_caller_requests(turns: Iterable[tuple[str, str]], latest_source: str | None) -> dict[str, str]:
    """Quote caller turns removed from the history under their pending work source."""
    requests: dict[str, list[str]] = {}
    for source, words in turns:
        requests.setdefault(source, []).append(words)
    return {
        source: f"{'Latest' if source == latest_source else 'Pending'} caller request "
        f"{json.dumps(' '.join(words), ensure_ascii=False)}"
        for source, words in requests.items()
    }


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
        )
    return ""


CALL_FIELDS = ("tool_calls", "tool_call_id")


@dataclass(frozen=True)
class Request:
    """Frame the conversation messages with system instructions and optional application data before the latest turn."""

    system: str
    tail: str
    calls: bool = False
    include_history: bool = True
    history: tuple[dict, ...] | None = None
    cut_mark: str = ""
    latest_turn_start: dict | None = None
    background: str = ""
    unfinished: str = ""
    keep_user_turns: bool = False

    def messages(self, messages: Sequence[dict]) -> list[dict]:
        """Return model messages without editing the conversation history."""
        if not self.include_history:
            messages = ()
        elif self.history is not None:
            messages = self.history
        if messages and messages[0].get("role") == "system":
            messages = messages[1:]
        joined: list[dict] = []
        previous = None
        tail = self.tail
        for index, message in enumerate(messages):
            if message is self.latest_turn_start:
                if joined and all(
                    old.get("role") in ("user", "assistant") and not _is_call(old) for old in messages[:index]
                ):
                    dialogue = "\n".join(
                        f"{old['role']}: " + "\n  ".join(old["content"].splitlines()) for old in joined
                    )
                    joined = [{"role": "user", "content": f"Earlier dialogue, for context only:\n{dialogue}"}]
                    previous = None
                if tail:
                    joined.append({"role": "user", "content": tail})
                    tail, previous = "", "developer"
            role, content = message.get("role"), _text(message)
            if role == "assistant":
                content = content.removesuffix(self.cut_mark)
            if role == "tool" or message.get("tool_calls"):
                previous = role
                if self.calls:
                    _add_call(joined, message)
                continue
            merge = previous == role and role != "developer" and (role != "user" or not self.keep_user_turns)
            previous, role = role, "user" if role == "developer" else role
            if merge and joined and joined[-1]["role"] == role and not _is_call(joined[-1]):
                joined[-1]["content"] += "\n" + content
            else:
                joined.append({"role": role, "content": content})
        if self.background:
            joined.append({"role": "user", "content": self.background})
        if self.unfinished:
            joined.append({"role": "user", "content": self.unfinished})
        if tail:
            joined.append({"role": "user", "content": tail})
        return [{"role": "system", "content": self.system}, *joined]


def _is_call(message: dict) -> bool:
    """Return whether ``message`` is a tool call or its result, in the chat format."""
    return any(field in message for field in CALL_FIELDS)


def _add_call(joined: list[dict], message: dict) -> None:
    """Add ``message``, a tool call or its result, from the chat; a call joins the line right before it."""
    if message.get("tool_calls") and joined and joined[-1]["role"] == "assistant" and not _is_call(joined[-1]):
        joined[-1]["tool_calls"] = message["tool_calls"]
    else:
        joined.append({key: message[key] for key in ("role", "content", *CALL_FIELDS) if key in message})


@dataclass(frozen=True)
class PromptPart:
    """One part of a call's instructions: where it comes from, its text, and what joins it to the part before it."""

    source: str
    text: str
    sep: str = ""


@dataclass(frozen=True)
class RoutingTexts:
    """The prompt set's texts that frame a routing call's instructions, each with its source: its format's own."""

    frame_before: PromptPart
    routing: PromptPart
    rules: PromptPart

    @classmethod
    def named(cls, prompts: PromptSet, frame_before: str, routing: str, rules: str) -> RoutingTexts:
        """Return the texts of ``prompts`` that these ``agent_prompts.Cascade`` entries name."""

        def part(name: str, sep: str = "") -> PromptPart:
            return PromptPart(f"agent_prompts.Cascade.{name}", getattr(prompts, name), sep)

        return cls(part(frame_before), part(routing, "\n"), part(rules))


class Layout:
    """The request each call of the talker sends (:class:`Request`)."""

    def __init__(self, prompts: PromptSet, *, preset_routing: str = ""):
        """Lay requests out using the configured prompt text."""
        self.prompts = prompts
        self.preset_routing = preset_routing
        self.routing_texts = RoutingTexts.named(prompts, *JSON_ROUTING_ENTRIES)

    def routing_parts(self, instructions: Sequence[PromptPart]) -> list[PromptPart]:
        """Return the routing call's instructions part by part, in the order they are sent, each with its source."""
        texts = self.routing_texts
        frame_after = PromptPart("agent_prompts.Cascade.frame_after", self.prompts.frame_after)
        preset = [PromptPart("preset routing", self.preset_routing, "\n\n")] if self.preset_routing else []
        return [
            texts.frame_before,
            *instructions,
            *preset,
            frame_after,
            texts.routing,
        ]

    def runtime_data(self, work_line: str = "", note: str = "", *, routing: bool = True) -> str:
        """Put work status and any needed routing guidance before the caller's words."""
        prompts = self.prompts
        body = "\n\n".join(value for value in (work_line, note) if value)
        status = f"{prompts.runtime_label}\n{body}" if body else ""
        guidance = (
            f"Routing policy for the following caller turn:\n{prompts.decision_cue}"
            if routing and prompts.decision_cue
            else ""
        )
        return "\n\n".join(part for part in (status, guidance) if part)

    def routing(self, instructions: str, work_line: str, note: str = "", *, wording: str = "") -> Request:
        """Frame ordinary routing or word an action that has already been selected."""
        if wording:
            text = f"{wording}\n\n<application_instructions>\n{instructions}\n</application_instructions>"
            return Request(text, self.runtime_data(work_line, note, routing=False), calls=True)
        parts = self.routing_parts([PromptPart("instructions", instructions)])
        text = "".join(part.sep + part.text for part in parts)
        runtime = self.runtime_data(work_line, note)
        rules = self.routing_texts.rules.text
        return Request(text + "\n" + rules, runtime, calls=True)

    def note(self, told: str | None, related: str = "", *, pending: str = "", earlier: str | None = None) -> str:
        """Return playback, caller requests, pending work, and earlier results as background."""
        notes = self.prompts.writer_notes
        text = notes.told.format(told=told) if told else ""
        if related:
            text += notes.newer.format(requests=related)
        if pending:
            text += "\n\n" + notes.pending.format(work=pending)
        if earlier is not None:
            text += "\n\n" + notes.earlier_results.format(results=earlier)
        return text

    def result(
        self, text: str, *, task: str | None = None, requests: Sequence[str] = (), source_outcome: bool = False
    ) -> str:
        """Label one ready result with its confirmed task and any missing caller words."""
        caller = "".join(f"Caller request: {json.dumps(request, ensure_ascii=False)}\n" for request in requests)
        detail = f"Result for task: {task}\n" if task else ""
        speak = self.prompts.writer_notes.outcome.format(text=text) if source_outcome else text
        return caller + detail + speak

    def relay(
        self,
        instructions: str,
        content: str,
        note: str,
        *,
        interrupted: str = "",
        has_pending: bool = False,
        routing_question: bool = False,
        source_outcome: bool = False,
        single_task: bool = False,
        single_answer: bool = False,
    ) -> Request:
        """Return the Writer's instructions and a distinct final message for the current update."""
        parts = self.answer_parts(
            [PromptPart("instructions", instructions)],
            routing_question=routing_question,
            source_outcome=source_outcome,
            with_context=bool(note) or single_task,
        )
        notes = self.prompts.writer_notes
        cue = None
        if source_outcome:
            cue = notes.outcome_cue
        elif not routing_question:
            if single_task:
                cue = notes.task_cue
            elif single_answer:
                cue = notes.ready_cue
            elif interrupted:
                cue = notes.interrupted_pending_cue if has_pending and not content else None
                cue = cue or notes.interrupted_cue
            if notes.amounts:
                cue = f"{notes.amounts} {cue}" if cue else notes.amounts
        ready = self.prompts.update_label + content if content else ""
        resume = notes.unfinished.format(text=interrupted) if interrupted else ""
        return self._writer(parts, ready, note, cue=cue, resume=resume)

    def progress(self, instructions: str, update: str, note: str) -> Request:
        """Return progress instructions with a distinct final message for the work's update."""
        label = self.prompts.progress_label
        if label is None:
            update = self.prompts.work_in_progress.format(items=update)
            label = self.prompts.update_label
        return self._writer(self.progress_parts([PromptPart("instructions", instructions)]), label + update, note)

    def speech_check_in(self, instructions: str, elapsed_seconds: int) -> Request:
        """Ask only for a check-in while the queue still holds the caller's results."""
        parts = self._writer_parts([PromptPart("instructions", instructions)], ("speech_check_in",))
        note = f"The caller asked to wait {elapsed_seconds} seconds ago."
        return self._writer(parts, note, "")

    def answer_parts(
        self,
        instructions: Sequence[PromptPart],
        *,
        routing_question: bool = False,
        source_outcome: bool = False,
        with_context: bool = False,
    ) -> list[PromptPart]:
        """Return the system instructions of an answer or a routing question in their request order."""
        if routing_question and self.prompts.routing_question:
            rules = ("routing_question",)
        elif source_outcome and self.prompts.source_outcome:
            rules = ("commentary", "source_outcome")
        else:
            rules = ("commentary", "answer")
            if with_context and self.prompts.answer_cue:
                rules += ("answer_cue",)
        return self._writer_parts(instructions, rules)

    def progress_parts(self, instructions: Sequence[PromptPart]) -> list[PromptPart]:
        """Return the progress system instructions in their request order."""
        return self._writer_parts(instructions, ("progress",))

    def _writer_parts(self, instructions: Sequence[PromptPart], rules: Sequence[str]) -> list[PromptPart]:
        return [
            self._part("writer_frame_before"),
            *instructions,
            self._part("writer_frame_after"),
            *(self._part(name, "\n" if index == 0 or name == "answer_cue" else "") for index, name in enumerate(rules)),
            self._part("writer_rules", "\n"),
        ]

    def _part(self, name: str, sep: str = "") -> PromptPart:
        return PromptPart(f"agent_prompts.Cascade.{name}", getattr(self.prompts, name), sep)

    def _writer(
        self, parts: Sequence[PromptPart], update: str, note: str, *, cue: str | None = None, resume: str = ""
    ) -> Request:
        system = "".join(part.sep + part.text for part in parts)
        if cue:
            system = f"{system.rstrip()}\n\n{cue}"
        current = f"<current_update>\n{update}\n</current_update>" if update else ""
        return Request(
            system,
            current,
            cut_mark=self.prompts.cut_mark,
            background=note.strip(),
            unfinished=resume,
            keep_user_turns=True,
        )
