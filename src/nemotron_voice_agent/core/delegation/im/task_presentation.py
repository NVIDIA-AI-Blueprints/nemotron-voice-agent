# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task questions, input receipts and caller-facing publications."""

from __future__ import annotations

import json
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from nemotron_voice_agent.core.delegation.backend.port import (
    PlayedResult,
    QuestionReissueRefused,
    RepeatedPublication,
    ToolCallContext,
    ToolNotExecuted,
)
from nemotron_voice_agent.core.delegation.im.results import WorkerUpdate
from nemotron_voice_agent.core.delegation.im.stream import ResponseWriter
from nemotron_voice_agent.core.delegation.im.tools import (
    CallerMessage,
    Invocation,
    QuestionResolutions,
)
from nemotron_voice_agent.core.delegation.ledger.records import (
    InputReceipt,
    Question,
    Task,
)
from nemotron_voice_agent.core.ids import approx_tokens

if TYPE_CHECKING:
    from nemotron_voice_agent.core.delegation.im.run import TaskRun


@dataclass(frozen=True)
class ToolAnswer:
    """The caller-facing result staged by a trusted tool for its own execution."""

    call_id: str
    revision: int
    call_generation: int
    update: WorkerUpdate
    committed: bool


class TaskPresentation:
    """Keep questions and their publication and input evidence under one owner."""

    def __init__(self, task: TaskRun):
        """Bind question and publication evidence to the task record."""
        self.task = task
        self.receipts = task.record.publications
        self.input_receipts = task.record.input_receipts
        self.written_calls: set[str] = set()
        self._latest_status: dict | None = None
        self.individual_playback_revision: int | None = None
        self.blocking_question: Question | None = None
        self.tool_answer: ToolAnswer | None = None
        self.tool_receipts: dict[str, ToolAnswer] = {}

    @property
    def input_revision(self) -> int:
        """Return the current applied input revision."""
        return self.task.record.input_revision

    @staticmethod
    def _publication_ids(record: Task) -> frozenset[str]:
        return frozenset(
            item_id
            for item_id in (
                record.published_answer_item_id,
                *record.committed_receipt_item_ids,
                *(row.get("item_id") for row in record.publications.values() if row["kind"] == "question"),
            )
            if item_id is not None
        )

    def tool_context(self, call_id: str) -> ToolCallContext:
        """Use the latest applied caller turn and its complete, identifiable playback receipts."""
        task, session = self.task, self.task.session
        latest = max(
            (
                (order, item_id)
                for receipt in self.input_receipts.values()
                for item_id, order in receipt.caller_order
                if order is not None
            ),
            default=None,
        )
        evidence = session.caller_evidence(latest[1]) if latest else None
        caller_sequence = (
            max((seq for seq, text in evidence["caller_turns"] if text.strip()), default=None) if evidence else None
        )
        played = []
        if evidence is not None and caller_sequence is not None:
            for receipt in evidence["playback"]:
                text = receipt.get("recorded_sentence_prefix")
                if (
                    receipt.get("kind") != "result"
                    or receipt.get("complete_conveyance") is not True
                    or not isinstance(text, str)
                    or not text.strip()
                ):
                    continue
                if not isinstance(sequence := receipt.get("sequence"), int) or sequence >= caller_sequence:
                    continue
                for result in receipt.get("results", ()):
                    record = session.ledger.tasks.get(result.get("task_ref"))
                    item_id = result.get("item_id")
                    if record is not None and item_id in self._publication_ids(record):
                        played.append(PlayedResult(record.id, item_id, sequence, text))
        revision, call_generation = self.input_revision, session.call_generation

        def require_individual_playback() -> None:
            if revision == self.input_revision:
                self.individual_playback_revision = revision

        def final_answer(speak: str, display: str | None, *, committed: bool = False, terminal: bool = True) -> None:
            if not speak.strip() or (not committed and revision != self.input_revision):
                return
            answer = ToolAnswer(
                call_id, revision, call_generation, WorkerUpdate(speak=speak, display=display), committed
            )
            if committed and not terminal:
                self.tool_receipts.setdefault(call_id, answer)
            elif self.tool_answer is None:
                self.tool_answer = answer

        requested_format = (task.request_settings.options.get("text") or {}).get("format")
        return ToolCallContext(
            task.task_id,
            caller_sequence,
            tuple(played),
            self._publication_ids(task.record),
            require_individual_playback=require_individual_playback,
            final_answer=final_answer if not requested_format or requested_format.get("type") == "text" else None,
        )

    def inherit(self, predecessor: Task, *, preview: bool = False) -> None:
        """Carry applied receipts and unresolved questions into an exact continuation."""
        task = self.task
        self.task.record.input_revision = predecessor.input_revision
        self.input_receipts.update(predecessor.input_receipts)
        self.receipts.update(deepcopy(predecessor.publications))
        for original in predecessor.questions:
            if not original.open or original.owner_task_id != predecessor.id:
                continue
            question = deepcopy(original) if preview else original
            if question.dispatch == "pending":
                question.dispatch = "dropped"
            question.previous_owners = (*question.previous_owners, question.owner_task_id)
            question.owner_task_id = task.task_id
            task.record.questions.append(question)
            if not preview:
                predecessor.question = None
                task.trace(
                    "im.question.transferred",
                    question_id=question.id,
                    origin_task_id=predecessor.id,
                    owner_task_id=task.task_id,
                    dispatch=question.dispatch,
                )
        self.refresh_question_summary()

    def is_pending(self, call_id: str) -> bool:
        """Check whether the named caller message still awaits publication."""
        return self.receipts.get(call_id, {}).get("state") == "pending"

    def caller_message(self, invocation: Invocation) -> str:
        """Publish a typed status or question through the same current-input gate."""
        task = self.task
        given = CallerMessage.model_validate(invocation.arguments)
        if task.ended or task.lifecycle.stop_reason is not None or task.lifecycle.own_cancel:
            raise ToolNotExecuted("caller_message: task has ended or is stopping")
        return self.publish(given, invocation.call_id)

    def owned_questions(self) -> list[Question]:
        """Return canonical questions this task currently owns, including after its ordinary answer."""
        task = self.task
        return [q for q in task.record.questions if q.owner_task_id == task.task_id]

    def refresh_question_summary(self) -> None:
        """Refresh the display summary without replacing canonical question records."""
        task = self.task
        texts = [q.text for q in self.owned_questions() if q.open]
        task.record.question = "\n".join(texts) or None

    def prune(self) -> None:
        """Retain publications for open questions, pending writes, and recent settled receipts."""
        owned = {question.publication_call_id for question in self.owned_questions() if question.open}
        closed = [key for key, row in self.receipts.items() if row["state"] != "pending" and key not in owned]
        for key in closed[:-32]:
            del self.receipts[key]

    def drop(self, call_id: str, reason: str, *, preview: bool = False) -> None:
        """Settle a never-written caller message and its exact question publication together."""
        task = self.task
        row = self.receipts.get(call_id)
        if row is None or row["state"] != "pending":
            return
        row.update(state="dropped", reason=reason)
        if row["kind"] == "question":
            question = next(
                (q for q in self.owned_questions() if q.id == row["question_id"] and q.publication_call_id == call_id),
                None,
            )
            if question is not None and question.dispatch == "pending":
                question.dispatch = "dropped"
            if not preview:
                task.trace(
                    "im.question.publication_dropped", question_id=row["question_id"], call_id=call_id, reason=reason
                )
        elif not preview:
            task.trace("im.status.publication_dropped", call_id=call_id, reason=reason)

    def drop_all(self, reason: str, *, preview: bool = False, preserve: str | None = None) -> None:
        """Drop outstanding publications and remove their held writes."""
        task = self.task
        for call_id in self.receipts:
            if call_id != preserve:
                self.drop(call_id, reason, preview=preview)
        task.work.prune_discarded_publications()

    def close_questions(self, disposition: str) -> None:
        """Cancel owned questions or retire questions that failed before they were written."""
        task = self.task
        for question in task.record.close_questions(disposition):
            task.trace(
                "im.question.closed",
                question_id=question.id,
                disposition=disposition,
                dispatch=question.dispatch,
                input_ref=question.input_ref,
            )

    def landed_input(self, items: Sequence[dict], *, preview: bool = False) -> None:
        """Record caller input evidence, with preview limited to a detached task draft."""
        task = self.task
        if not any(item.get("role") == "user" for item in items):
            return
        task.record.input_revision += 1
        identity = f"{task.task_id}.I{self.input_revision}"
        self.input_receipts[identity] = InputReceipt(
            identity,
            self.input_revision,
            tuple(item["id"] for item in items if item.get("role") == "user" and item.get("id")),
            tuple(
                (item["id"], task.session.caller_order(item["id"]))
                for item in items
                if item.get("role") == "user" and item.get("id")
            ),
        )
        if task.record.unresolved_input_order and any(
            order is not None and order >= task.record.unresolved_input_order
            for _, order in self.input_receipts[identity].caller_order
        ):
            task.record.unresolved_input_order = 0
        if not preview:
            task.trace(
                "im.input.landed",
                input_ref=identity,
                input_revision=self.input_revision,
                source_message_ids=list(self.input_receipts[identity].source_message_ids),
            )
        # Preserve evidence referenced by retained questions; expired unreferenced receipts fail explicitly.
        required = {q.input_ref for q in self.owned_questions() if q.input_ref}
        for key in list(self.input_receipts)[:-64]:
            if key not in required:
                del self.input_receipts[key]
        self.drop_all("newer_input", preview=preview)

    @staticmethod
    def reply_sources(question: Question, receipt: InputReceipt) -> tuple[str, ...]:
        """Find applied sources newer than the question in both task and caller order."""
        if receipt.revision <= question.input_revision:
            return ()
        return tuple(
            message_id
            for message_id, order in receipt.caller_order
            if order is not None and order > question.input_caller_order
        )

    def resolve_questions(self, invocation: Invocation) -> str:
        """Validate every selected disposition before changing any canonical question."""
        task = self.task
        if task.ended or task.lifecycle.stop_reason is not None or task.lifecycle.own_cancel:
            raise ToolNotExecuted("resolve_questions: task has ended or is stopping")
        given = QuestionResolutions.model_validate(invocation.arguments)
        prepared = []
        for resolution in given.resolutions:
            question = next((q for q in self.owned_questions() if q.id == resolution.question_id), None)
            if question is None or not question.open:
                raise ToolNotExecuted(
                    f"resolve_questions: unknown, closed or transferred question {resolution.question_id}"
                )
            receipt = None
            if resolution.disposition == "answered":
                reference = resolution.input_ref
                exact = self.input_receipts.get(reference)
                candidates = (exact,) if exact is not None else reversed(self.input_receipts.values())
                receipt = next(
                    (
                        row
                        for row in candidates
                        if (sources := self.reply_sources(question, row))
                        and (exact is not None or reference in sources)
                    ),
                    None,
                )
                if receipt is None:
                    raise ToolNotExecuted(
                        f"resolve_questions: {question.id} requires a newer applied caller input reference"
                    )
            prepared.append((question, resolution, receipt))
        for question, resolution, receipt in prepared:
            question.resolution = resolution.disposition
            question.input_ref = receipt.id if receipt is not None else None
            self.drop(question.publication_call_id, "question_resolved")
            task.trace(
                "im.question.resolved",
                question_id=question.id,
                call_id=invocation.call_id,
                disposition=resolution.disposition,
                input_ref=question.input_ref,
            )
        self.refresh_question_summary()
        task.work.prune_discarded_publications()
        return json.dumps(
            {
                "resolutions": [
                    {"question_id": q.id, "disposition": q.resolution, "input_ref": q.input_ref} for q, _, _ in prepared
                ]
            }
        )

    def publish(
        self, given: CallerMessage, call_id: str, *, source_id: str | None = None, control_reply: bool = False
    ) -> str:
        """Share publication eligibility while preserving distinct question/status responsibility."""
        task = self.task
        revision = self.input_revision
        if given.wait_for_reply and (
            source_id is not None
            or control_reply
            or task.has_unsettled_app_calls()
            or not task.can_dispatch()
            or task.newer_input_waits()
            or task.work.unheard()
        ):
            raise ToolNotExecuted("caller_message: cannot end the current worker turn with a question")
        progress = given.kind == "status" and source_id is None and not control_reply
        latest_status = self._latest_status
        if (
            progress
            and latest_status is not None
            and latest_status["input_revision"] == revision
            and (latest_status["message"], latest_status["display"]) == (given.message, given.display)
        ):
            state = latest_status["state"]
            if state == "pending" or (state == "written" and task.record.progress == given.message):
                return RepeatedPublication(self._message_receipt(given, state, None))

        record = None
        previous_publication = None
        if given.kind == "question":
            if given.question_id is not None:
                record = next((q for q in self.owned_questions() if q.id == given.question_id), None)
                if record is None or not record.open or record.dispatch != "dropped" or record.text != given.message:
                    raise QuestionReissueRefused(
                        "Only an open question you own whose publication was dropped can reuse its ID, "
                        "with the same wording. Omit question_id for a new question. If you need the caller's "
                        "answer before continuing, ask in your final reply."
                    )
                previous_publication = record.dispatch, record.publication_revision, record.publication_call_id
                record.dispatch = "pending"
                record.publication_revision = revision
                record.publication_call_id = call_id
            elif (
                source_id is None
                and not control_reply
                and (existing := self._duplicate_question(given.message, revision)) is not None
            ):
                if given.wait_for_reply:
                    self._stage_question(existing, given.display, call_id=call_id)
                    return self._message_receipt(given, existing.dispatch, existing)
                changed = self._update_question_display(given.display, existing)
                receipt = self._message_receipt(given, existing.dispatch, existing)
                return receipt if changed else RepeatedPublication(receipt)
            else:
                identity = f"{task.task_id}.Q{task.record.question_sequence + 1}"
                record = Question(
                    identity,
                    given.message,
                    call_id,
                    revision,
                    creator_task_id=task.task_id,
                    owner_task_id=task.task_id,
                    publication_revision=revision,
                    publication_call_id=call_id,
                    input_caller_order=max(
                        (
                            order
                            for input_receipt in self.input_receipts.values()
                            for _, order in input_receipt.caller_order
                            if order is not None
                        ),
                        default=0,
                    ),
                )
                # Active identities must fit; closed history may be compacted, never silently evict active ones.
                active = {q.id: q for owner in task.session.ledger.tasks.values() for q in owner.questions if q.open}
                active[record.id] = record
                evidence = [
                    {"id": q.id, "text": q.text, "owner": q.owner_task_id, "previous_owners": q.previous_owners}
                    for q in active.values()
                ]
                if approx_tokens(json.dumps(evidence)) > task.session.settings.context_tokens:
                    raise ToolNotExecuted("caller_message: active question state exceeds context budget")
                task.record.questions.append(record)

        publication = {
            "call_id": call_id,
            "task_id": task.task_id,
            "kind": given.kind,
            "question_id": record.id if record else None,
            "state": "pending",
            "input_revision": revision,
            "source_id": source_id,
            "display": given.display,
        }
        self.receipts[call_id] = publication
        if progress:
            publication["message"] = given.message
            self._latest_status = publication
        if record is not None:
            try:
                if task.conversation.started:
                    task.backend_state()
            except RuntimeError:
                del self.receipts[call_id]
                if previous_publication is None:
                    task.record.questions.remove(record)
                else:
                    record.dispatch, record.publication_revision, record.publication_call_id = previous_publication
                raise ToolNotExecuted("caller_message: required question evidence exceeds context budget") from None
            if previous_publication is None:
                task.record.question_sequence += 1
                self.refresh_question_summary()
        self.prune()
        if given.wait_for_reply:
            self.blocking_question = record
            return self._message_receipt(given, "pending", record)

        def written(writer: ResponseWriter) -> None:
            eligible = (
                publication["state"] == "pending"
                and task.permits_output(allow_suspended=True, revision=revision)
                and not task.newer_input_waits()
                and not task.work.unheard()
            )
            if record is not None:
                eligible = (
                    eligible
                    and record.open
                    and record.owner_task_id == task.task_id
                    and record.dispatch == "pending"
                    and record.publication_call_id == call_id
                )
            if not eligible:
                self.drop(call_id, "publication_ineligible")
                return
            if (display := publication.get("display")) is not None:
                task.session.result_format.publish_display(writer, display, task.session.settings.display_label)
            phase = "commentary" if given.kind == "status" and not control_reply else "final_answer"
            item = writer.message(
                given.message,
                phase,
                source_item=source_id is not None,
                individual_playback=record is not None and self.individual_playback_revision == revision,
            )
            if record is not None:
                self.question_written(record, writer, item)
            else:
                self.written_calls.add(call_id)
                publication.update(state="written", response_id=writer.id, item_id=item["id"])
                task.record.progress = given.message
                task.trace("im.status.written", call_id=call_id, item_id=item["id"], response_id=writer.id)

        if source_id is None:
            task.work.write(written, task=task, kind="caller_message", publication_call_id=call_id)
        else:
            task.session.book.start(source_id)
            writer = task.session.book.running(source_id)
            if writer is not None:
                written(writer)
            else:
                self.drop(call_id, "no_listener")
        return self._message_receipt(given, publication["state"], record)

    def reuse_final_question(self, message: str, display: str | None, revision: int) -> bool:
        """Keep the open question when the completed answer repeats only that question."""
        question = self._duplicate_question(message, revision)
        if question is None:
            return False
        self._stage_question(question, display, call_id=question.publication_call_id)
        return True

    def _duplicate_question(self, message: str, revision: int) -> Question | None:
        task_id = self.task.task_id
        for question in self.owned_questions():
            publication = self.receipts.get(question.publication_call_id)
            if (
                question.open
                and question.dispatch in ("pending", "written")
                and question.publication_revision == revision
                and question.text == message
                and publication is not None
                and publication["task_id"] == task_id
                and publication.get("source_id") is None
            ):
                return question
        return None

    def current_written_question(self) -> Question | None:
        """Find a still-open question this task published for the current input on this call."""
        for question in reversed(self.owned_questions()):
            call_id = question.publication_call_id
            if (
                question.open
                and question.dispatch == "written"
                and question.publication_revision == self.input_revision
                and call_id in self.written_calls
                and (publication := self.receipts.get(call_id)) is not None
                and publication.get("source_id") is None
                and publication.get("call_generation") == self.task.session.call_generation
            ):
                return question
        return None

    def _stage_question(self, question: Question, display: str | None, *, call_id: str) -> None:
        """Use the normal final publication for a question with a pending interim write."""
        if question.dispatch == "pending":
            previous_call_id = question.publication_call_id
            previous = self.receipts[previous_call_id].copy()
            self.drop(previous_call_id, "blocking_question")
            self.task.work.prune_discarded_publications()
            question.dispatch = "pending"
            question.publication_call_id = call_id
            self.receipts[call_id] = {
                **previous,
                "call_id": call_id,
                "display": display if display is not None else previous.get("display"),
            }
        else:
            self._update_question_display(display, question)
        self.blocking_question = question

    def _update_question_display(self, display: str | None, question: Question) -> bool:
        if display is None:
            return False
        call_id = question.publication_call_id
        publication = self.receipts[call_id]
        previous = publication.get("display")
        if question.dispatch == "pending":
            publication["display"] = display
            return display != previous
        requested = publication.get("requested_display", previous)
        publication["requested_display"] = display
        if display == previous:
            return display != requested
        task = self.task
        eligible = task.publication_guard()

        def written(writer: ResponseWriter) -> None:
            if (
                eligible()
                and question.open
                and question.owner_task_id == task.task_id
                and question.dispatch == "written"
                and question.publication_call_id == call_id
                and display == publication.get("requested_display")
                and display != publication.get("display")
            ):
                task.session.result_format.publish_display(writer, display, task.session.settings.display_label)
                publication["display"] = display

        task.work.write(written, task=task)
        return display != requested or publication.get("display") == display

    def question_written(self, record: Question, writer: ResponseWriter, item: dict) -> None:
        """Settle a question against the same item the response published."""
        call_id = record.publication_call_id
        self.written_calls.add(call_id)
        publication = self.receipts[call_id]
        publication.update(
            state="written",
            response_id=writer.id,
            item_id=item["id"],
            call_generation=self.task.session.call_generation,
        )
        record.dispatch, record.response_id, record.item_id = "written", writer.id, item["id"]
        self.task.trace(
            "im.question.written",
            question_id=record.id,
            call_id=call_id,
            input_revision=record.publication_revision,
            item_id=item["id"],
            response_id=writer.id,
        )

    def _message_receipt(self, given: CallerMessage, state: str, record: Question | None) -> str:
        """Describe a publication without changing its question or tool-call identity."""
        receipt = {"kind": given.kind, "question_id": record.id if record else None, "publication": state}
        if given.wait_for_reply:
            receipt["wait_for_reply"] = True
        elif record is not None:
            texts = self.task.texts
            note = {"pending": texts.question_pending_note, "written": texts.question_publication_note}.get(state)
            if note:
                receipt["guidance"] = note
        return json.dumps(receipt)
