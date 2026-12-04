# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""History, scoped input and execution evidence for a task's model requests."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Sequence
from copy import deepcopy
from typing import TYPE_CHECKING

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.port import (
    ContextBudgetExceeded,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.im.conversation import (
    Conversation,
    OptionalContext,
    TaskHistory,
    cut_output,
    items_size,
    owed_outputs,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.im.input import (
    caller_lines,
    scoped_items,
    user_message,
    with_parts,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.items import (
    CallerDialogue,
    RoutedInput,
    WorkerData,
    WorkerDraft,
    WorkRecords,
)

if TYPE_CHECKING:
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.im.run import TaskRun
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.ledger.records import Action


def _share_execution_outputs(facts: Sequence[dict]) -> list[dict]:
    """Project identical complete outputs once without merging the calls that produced them."""
    full_outputs: dict[tuple[str, str | None, str, str], dict[str, str]] = {}
    receipts = []
    for fact in facts:
        output = fact["output"]
        if output is not None and not fact.get("output_truncated"):
            signature = (fact["name"], fact["arguments"], fact["outcome"], json.dumps(output))
            identity = {"task_id": fact["task_id"], "call_id": fact["call_id"]}
            reference = full_outputs.setdefault(signature, identity)
            if reference != identity:
                shared = {**fact, "output_same_as": reference}
                shared.pop("output")
                shared.pop("output_truncated", None)
                if len(json.dumps(shared, ensure_ascii=False)) < len(json.dumps(fact, ensure_ascii=False)):
                    fact = shared
        receipts.append(fact)
    return receipts


class TaskConversation:
    """Build a task's context and retain only that task's accepted history."""

    def __init__(self, task: TaskRun):
        """Bind history to the task and its mapped execution predecessors."""
        self.task, self.session = task, task.session
        self.execution_owners = {task.task_id}
        references = list(task.record.execution_predecessors)
        if task.continues is not None:
            references.append(task.continues)
        while references:
            reference = references.pop()
            if reference in self.execution_owners:
                continue
            predecessor = self.session.ledger.tasks.get(reference)
            if predecessor is None:
                continue
            self.execution_owners.add(reference)
            references.extend(predecessor.execution_predecessors)
        self._uncertain_inputs: list[tuple[dict, WorkerData]] = []
        self._metadata_text = ""
        self._metadata_revision = 0
        self._assignment_items: set[str] = set()
        self._thread_items: list[dict] = []
        self._ancestor_size = 0
        self._execution_fact_ids: set[str] = set()
        self._view: TaskHistory | None = None

    @property
    def started(self) -> bool:
        """Whether this task has built its model view."""
        return self._view is not None

    def own(self) -> list[dict]:
        """Return items this task added to its initial model view."""
        return self._view.own() if self._view is not None else []

    def provider_history(self) -> list[dict]:
        """Return the provider's history without an additional host state item."""
        return self._view.history()

    def join(self, items: list[dict], *, thread_items: list[dict] | None = None) -> None:
        """Apply items to the model view and retain the task's scoped portion."""
        self._view.join(items)
        self._thread_items.extend(deepcopy(items if thread_items is None else thread_items))

    def record_output(self, item: dict) -> None:
        """Keep one retained output for an already recorded tool call."""
        call_id = item["call_id"]
        for index, old in enumerate(self._thread_items):
            if old.get("type") == "function_call_output" and old.get("call_id") == call_id:
                self._thread_items[index] = deepcopy(item)
                break
        else:
            if any(old.get("type") == "function_call" and old.get("call_id") == call_id for old in self._thread_items):
                self._thread_items.append(deepcopy(item))

    def retained(self) -> list[dict]:
        """Return the budgeted thread for exact task continuations."""
        task, settings, texts = self.task, self.session.settings, self.session.texts
        history = Conversation(settings.context_tokens, settings.tool_output_chars, texts.cut_output)
        history.join(
            [
                *self._thread_items,
                *owed_outputs(self._thread_items, texts.owed_output, task.outputs),
                *task.control_items,
            ]
        )
        return history.window()[1]

    def close(self) -> list[dict]:
        """Retain only the task's share of the completed conversation."""
        if self._view is None:
            return []
        task = self.task
        self._view.join(self._view.owed(task.texts.owed_output, task.outputs))
        return self.public_items()

    def public_items(self) -> list[dict]:
        """Return the task's share of the shared conversation without private worker context."""
        return [
            item
            for item in self.task.record.without_superseded_answer(self.own())
            if not isinstance(item, (WorkerData, WorkerDraft, WorkRecords))
        ]

    def start_stateless(self, input_items: list[dict]) -> None:
        """Use the full request as supplied by a stateless caller."""
        self._view = TaskHistory(input_items, None, None, self.session.texts.cut_output)
        self.refresh_history()

    def start_stateful(self, work_input: list[dict]) -> None:
        """Fit a task's assignment and evidence, including other work when space allows."""
        task, session = self.task, self.session
        ancestor = session.retained_thread(task.continues or task.record.verifies) or []
        initial = scoped_items(task.initial_requested, task.initial_scopes)
        body, pending = self._initial_input(work_input, initial)
        earlier = ancestor if task.history_mode == "focused" else session.conversation.window()[1]
        thread = [*ancestor, *initial, *pending]
        self._ancestor_size = len(ancestor)
        records = session.records_parts(exclude=task.work) if task.history_mode == "shared" else ()
        optional = [OptionalContext(item) for item in with_parts([], *records, snapshot=(task.task_id, "work"))]
        self._view = TaskHistory(
            [*earlier, *body, *optional],
            session.settings.context_tokens,
            session.settings.tool_output_chars,
            session.texts.cut_output,
        )
        self._view.join(pending)
        self._thread_items = deepcopy(thread)
        self.refresh_history()
        self.check_input_fit([*body, *pending], first_request=True)

    def _initial_input(self, work_input: list[dict], initial: list[dict]) -> tuple[list[dict], list[dict]]:
        task = self.task
        body = work_input
        if task.history_mode == "focused":
            records = json.dumps(task.work.record_line(task=task), ensure_ascii=False)
            body = with_parts(
                initial, self.session.texts.records_block.format(records=records), snapshot=(task.task_id, "work")
            )
        pending = scoped_items(task.pending, task.pending_scopes)
        self._assignment_items = {scope.item["id"] for scope in task.initial_scopes}
        if task.brief and not self._assignment_items:
            assignment = task.assignment_message()
            self._assignment_items.add(assignment["id"])
            pending = [assignment, *pending]
        return body, pending

    def check_input_fit(self, items: Sequence[dict], *, first_request: bool = False) -> None:
        """Fit required new input and task evidence independently of discardable earlier turns."""
        settings, texts = self.session.settings, self.session.texts
        required = [cut_output(item, settings.tool_output_chars, texts.cut_output) for item in items]
        if first_request:
            self._budgeted_request(self._view, (), self._execution_fact_ids, required_input=required)
        else:
            self.check_backend_state_fit(self._context_fit(required))

    def _context_fit(self, required: Sequence[dict] = ()) -> Callable[[Sequence[dict]], bool]:
        return lambda state: items_size((*required, *state)) <= self.task.context_budget

    def check_history_fit(
        self, extra: Sequence[dict], *, pending_calls: Sequence[dict] = (), unconfirmed_calls: Sequence[str] = ()
    ) -> None:
        """Fit required extras alongside the current request without advancing rendered state."""
        view = self._view
        facts = self._execution_fact_ids
        if pending_calls or unconfirmed_calls:
            view = TaskHistory(
                self._reconcile_items([*view.items, *pending_calls]), view.budget, view.output_chars, view.marker
            )
            view.apply_outputs(self._ready_outputs(view))
            facts = self._fact_ids(view.items, unconfirmed_calls)
        self._budgeted_request(view, extra, facts)

    def check_backend_state_fit(self, fits: Callable[[Sequence[dict]], bool]) -> None:
        """Validate remaining room for canonical task evidence."""
        self._render_backend_state(fits, history=() if self._view is None else self._view.items)

    def remember_uncertain_input(self, receipt: dict, details: dict) -> None:
        """Keep the delivery receipt separate from the message and tool content it describes."""
        data = WorkerData(
            user_message(json.dumps({"uncertain_input_evidence": details}, ensure_ascii=False)),
            id=f"{self.task.task_id}.uncertain.{len(self._uncertain_inputs) + 1}",
        )
        self._uncertain_inputs.append((receipt, data))

    def _ready_outputs(self, view: TaskHistory) -> list[dict]:
        task = self.task
        order = {call_id: index for index, call_id in enumerate(task.call_order)}
        represented = {item.get("call_id") for item in view.items if item.get("type") == "function_call"}
        return sorted(
            (item for identity, item in task.outputs.items() if identity in represented),
            key=lambda item: order.get(item.get("call_id"), len(order)),
        )

    def take_outputs(self) -> list[dict]:
        """Apply tool receipts only after their calls enter provider history."""
        task = self.task
        outputs = self._ready_outputs(self._view)
        for item in outputs:
            del task.outputs[item["call_id"]]
        # A native tool can finish before its containing model round commits. Keep its real receipt as host
        # evidence until the matching call is actually in this provider history; never insert an orphan output.
        self._execution_fact_ids.update(task.outputs)
        if outputs:
            self._view.apply_outputs(outputs)
            for item in outputs:
                self.record_output(item)
        represented_outputs = {
            item.get("call_id") for item in self._view.items if item.get("type") == "function_call_output"
        }
        represented_calls = {item.get("call_id") for item in self._view.items if item.get("type") == "function_call"}
        if task.control.items and represented_calls.issubset(represented_outputs) and task.control.run is None:
            self.join(task.control.items)
            task.control.items.clear()
        return outputs

    def history(
        self, extra: Sequence[dict] = (), *, draft: TaskRun | None = None, input_items: Sequence[dict] = ()
    ) -> list[dict]:
        """Return task history, private state and required extras within the same budget, without applying input."""
        view, required_from = self._view, None
        if draft is not None:
            view = deepcopy(view)
            required_from = len(view.items)
            view.join(list(input_items))
        history, state = self._budgeted_request(
            view, extra, self._execution_fact_ids, required_from=required_from, task=draft
        )
        if state:
            self._identify_state(history[len(history) - len(state) - len(extra)])
        return history

    def _budgeted_request(
        self,
        view: TaskHistory,
        extra: Sequence[dict],
        facts: set[str],
        *,
        required_input: Sequence[dict] = (),
        required_from: int | None = None,
        task: TaskRun | None = None,
    ) -> tuple[list[dict], tuple[dict, ...]]:
        """Reserve execution receipts each time the budget omits their tool-call pairs."""
        fits_window = view.state_fits(extra, required_from=required_from)
        fits_input = self._context_fit(required_input)

        def fits(state: Sequence[dict]) -> bool:
            return fits_window(state) and (not required_input or fits_input(state))

        archived = {
            action: self._execution_fact(action)
            for action in self.session.ledger.retired_executions(self.execution_owners)
        }
        promoted: set[Action] = set()
        omitted_own_calls: set[str] = set()
        include_assignment = not self._assignment_items
        while True:
            state = self._render_backend_state(
                fits,
                execution_fact_ids=facts,
                retired=tuple(fact for action, fact in archived.items() if action in promoted),
                history=view.items,
                include_assignment=include_assignment,
                require_retired=True,
                compact_outputs=omitted_own_calls,
                task=task,
            )
            history = view.history((*state, *extra), required_from=required_from)
            visible = history[: len(history) - len(state) - len(extra)]
            if not include_assignment and not any(item.get("id") in self._assignment_items for item in visible):
                include_assignment = True
                continue
            missing = {
                identity
                for identity in self._fact_ids(visible, ()) - facts
                if self.session.ledger.actions[identity].ended
            }
            unrepresented = {
                action
                for action, fact in archived.items()
                if action not in promoted and not self._represented_receipt(fact, visible)
            }
            if not missing and not unrepresented:
                break
            facts = facts | missing
            omitted_own_calls.update(
                identity for identity in missing if self.session.ledger.actions[identity].task == self.task.task_id
            )
            promoted.update(unrepresented)
        return history, state

    def refresh_history(self, *, unconfirmed_calls: Sequence[str] = ()) -> None:
        """Refresh exact inherited facts without replacing this task's own history or admitting new caller input."""
        if self._view is None:
            return
        prefix = self._view.items[: self._view.base]
        own = self._view.own()
        ancestor = self.session.retained_thread(self.task.continues)
        if ancestor is not None:
            if self.task.history_mode == "focused":
                prefix = [*ancestor, *prefix[self._ancestor_size :]]
            self._thread_items[: self._ancestor_size] = deepcopy(ancestor)
            self._ancestor_size = len(ancestor)

        view = TaskHistory(self._reconcile_items(prefix), self._view.budget, self._view.output_chars, self._view.marker)
        view.join(self._reconcile_items(own))
        facts = self._fact_ids(view.items, unconfirmed_calls)
        self._view = view
        self._thread_items = self._reconcile_items(self._thread_items)
        self._execution_fact_ids = facts
        self.history()

    def _reconcile_items(self, items: Sequence[dict]) -> list[dict]:
        refreshed = []
        for item in items:
            if item.get("type") == "function_call_output":
                action = self.session.ledger.actions.get(item.get("call_id"))
                if action is not None and (output := action.output_for_worker) is not None:
                    item = {**item, "output": output}
            refreshed.append(item)
        return refreshed

    def _fact_ids(self, items: Sequence[dict], unconfirmed_calls: Sequence[str]) -> set[str]:
        unconfirmed = set(unconfirmed_calls) & self.session.ledger.actions.keys()
        if any(self.session.ledger.actions[call_id].task not in self.execution_owners for call_id in unconfirmed):
            raise ValueError("Execution facts must name only recorded calls of this exact task thread")
        represented = self._represented_calls(items)
        return unconfirmed | {
            action.id
            for action in self.session.ledger.actions.values()
            if action.task in self.execution_owners
            and action.runner != "im"
            and (action.id not in represented or not action.ended)
        }

    @staticmethod
    def _represented_calls(items: Sequence[dict]) -> set[str]:
        calls = {item.get("call_id") for item in items if item.get("type") == "function_call"}
        outputs = {item.get("call_id") for item in items if item.get("type") == "function_call_output"}
        return calls & outputs

    @staticmethod
    def _represented_receipt(fact: dict, items: Sequence[dict]) -> bool:
        """A reused provider ID alone cannot establish that a retired receipt is visible."""
        matching_call = False
        for item in items:
            if item.get("call_id") != fact["call_id"]:
                continue
            if item.get("type") == "function_call":
                matching_call = item.get("name") == fact["name"] and item.get("arguments") == fact["arguments"]
            elif item.get("type") == "function_call_output" and matching_call and item.get("output") == fact["output"]:
                return True
        return False

    def _execution_facts(self, identities: set[str]) -> list[dict]:
        facts = []
        for action in self.session.ledger.actions.values():
            if action.task not in self.execution_owners or action.runner == "im":
                continue
            if action.id not in identities and action.late_outcome is None:
                continue
            facts.append(self._execution_fact(action))
        return facts

    def _execution_fact(self, action: Action) -> dict:
        recorded = action.execution_fact()
        output = action.output_for_worker
        fact = {key: recorded[key] for key in ("call_id", "task_id", "name", "arguments", "outcome", "has_result")}
        fact["output"] = None
        if action.late_outcome is not None:
            fact["late_evidence"] = True
        if fact["has_result"] and output is not None:
            trimmed = cut_output(
                {"type": "function_call_output", "output": output},
                self.session.settings.tool_output_chars,
                self.task.texts.cut_output,
            )["output"]
            fact.update(output=trimmed, output_truncated=trimmed != output)
        return fact

    def backend_state(self, extra: Sequence[dict] = ()) -> tuple[dict, ...]:
        """Fresh host state for adapters; it grants no input application or business authority."""
        if self._view is None:
            return self.backend_state_fitting(self._context_fit(extra))
        _, state = self._budgeted_request(self._view, extra, self._execution_fact_ids)
        if state:
            self._identify_state(state[0])
        return state

    def backend_state_fitting(
        self, fits: Callable[[Sequence[dict]], bool], *, draft: TaskRun | None = None, input_items: Sequence[dict] = ()
    ) -> tuple[dict, ...]:
        """Render canonical task evidence for a backend request with this budget."""
        retired = self.session.ledger.retired_executions(self.execution_owners)
        history = () if self._view is None else self._view.items
        rendered = self._render_backend_state(
            fits,
            retired=tuple(self._execution_fact(action) for action in retired),
            history=(*history, *input_items),
            task=draft,
        )
        if rendered:
            self._identify_state(rendered[0])
        return rendered

    def _identify_state(self, item: dict) -> None:
        encoded = item["content"][0]["text"]
        if encoded != self._metadata_text:
            self._metadata_text = encoded
            self._metadata_revision += 1
        item["id"] = f"{self.task.task_id}.state.{self._metadata_revision}"

    @staticmethod
    def _reply_evidence(history: Sequence[dict], sources: set[str]) -> dict[str, list[dict]]:
        scoped: dict[str, dict[str, None]] = {}
        original: dict[str, list[dict]] = {}
        for item in history:
            if isinstance(item, RoutedInput):
                for source in sources.intersection(item.scope.get("source_message_ids", ())):
                    excerpts = scoped.setdefault(source, {})
                    for row in item.scope.get("source_excerpts", ()):
                        if row["source_message_id"] == source:
                            excerpts[row["text"]] = None
            elif not isinstance(item, WorkerData) and (source_id := item.get("id")) in sources:
                contexts = {source_id: item.context} if isinstance(item, CallerDialogue) else {}
                original[source_id] = [{"caller_words": row["text"]} for row in caller_lines((item,), contexts)]
        return original | {
            source: [{"selected_excerpt": text} for text in excerpts] for source, excerpts in scoped.items()
        }

    def _render_backend_state(
        self,
        fits: Callable[[Sequence[dict]], bool],
        *,
        execution_fact_ids: set[str] | None = None,
        retired: Sequence[dict] = (),
        history: Sequence[dict] = (),
        include_assignment: bool = True,
        require_retired: bool = False,
        compact_outputs: Collection[str] = (),
        task: TaskRun | None = None,
    ) -> tuple[dict, ...]:
        task = self.task if task is None else task
        presentation = task.presentation
        questions = presentation.owned_questions()
        inputs = presentation.input_receipts.values()
        open_questions = []
        reply_sources: dict[str, set[str]] = {}
        for question in questions:
            if not question.open:
                continue
            refs = []
            for row in inputs:
                if newer := presentation.reply_sources(question, row):
                    refs.append(row.id)
                    reply_sources.setdefault(row.id, set()).update(newer)
            open_questions.append(
                {
                    "question_id": question.id,
                    "text": question.text,
                    "dispatch": question.dispatch,
                    "reply_input_refs": refs,
                }
            )
        resolutions = [
            {"question_id": q.id, "disposition": q.resolution, "input_ref": q.input_ref}
            for q in questions
            if not q.open
        ][-16:]
        if execution_fact_ids is None:
            execution_fact_ids = self._execution_fact_ids
        executions = self._execution_facts(execution_fact_ids)
        if require_retired:
            executions.extend(retired)
            retired = ()
        status_pending = any(
            row["kind"] == "status" and row["state"] == "pending" for row in presentation.receipts.values()
        )
        required = executions or (
            self.session.work_tools
            and (
                task.brief
                or open_questions
                or resolutions
                or self._uncertain_inputs
                or status_pending
                or task.lifecycle.suspension_active
                or task.business_access != "full"
            )
        )
        if not (required or retired):
            if not fits(()):
                raise ContextBudgetExceeded("Backend context budget exceeded")
            return ()
        details = tuple(data for _, data in self._uncertain_inputs)
        sources = {source for newer in reply_sources.values() for source in newer}
        words = self._reply_evidence(history, sources) if sources else {}
        applied = []
        for row in inputs:
            if row.id not in reply_sources:
                continue
            source_ids = [source for source in row.source_message_ids if source in reply_sources[row.id]]
            fields = {"input_ref": row.id}
            evidence = [part for source in source_ids for part in words.get(source, ())]
            if evidence:
                fields["caller_evidence"] = evidence
            applied.append(fields)
        state = {
            "initial_assignment": task.brief if include_assignment else None,
            "business_access": task.business_access if task.business_access != "full" else None,
            "verification_of": task.record.verifies,
            "execution_state": task.record.state,
            "pause_requested": task.lifecycle.want_paused or None,
            "pause_confirmation": task.lifecycle.pause_outcome,
            "questions": open_questions,
            "applied_inputs": applied,
            "recent_resolutions": resolutions,
            "status_publication_pending": status_pending or None,
            "uncertain_inputs": [receipt for receipt, _ in self._uncertain_inputs],
            "execution_facts": [*executions, *retired],
        }
        try:
            item = self._fit_backend_state(
                task.task_id, state, lambda item: fits((item, *details)), len(retired), compact_outputs=compact_outputs
            )
        except ContextBudgetExceeded:
            if required or not fits(()):
                raise
            return ()
        return (item, *details)

    @staticmethod
    def _fit_backend_state(
        task_id: str,
        state: dict,
        fits_item: Callable[[dict], bool],
        historical: int,
        *,
        compact_outputs: Collection[str],
    ) -> dict:
        """Fit model-facing state while retaining open questions and the newest eligible input for each."""
        content = {"type": "input_text"}
        item = WorkRecords(type="message", role="developer", content=[content], snapshot=(task_id, "questions"))

        def fits() -> bool:
            compact = {key: value for key, value in state.items() if value is not None and value != []}
            if questions := state["questions"]:
                input_order = [row["input_ref"] for row in state["applied_inputs"]]
                projected = []
                for question in questions:
                    row = question.copy()
                    refs = row.pop("reply_input_refs")
                    # Share the ordered inputs when every entry from this reference is eligible.
                    if refs and refs == input_order[-len(refs) :]:
                        row["possible_answers_from"] = refs[0]
                    else:
                        row["possible_answer_refs"] = refs
                    projected.append(row)
                compact["questions"] = projected
            if facts := state.get("execution_facts"):
                compact["execution_facts"] = _share_execution_outputs(facts)
            content["text"] = json.dumps({"private_backend_state": compact}, ensure_ascii=False)
            return fits_item(item)

        if fits():
            return item
        questions, inputs = state["questions"], state["applied_inputs"]
        newest = {refs[-1] for question in questions if (refs := question["reply_input_refs"])}
        for row in inputs.copy():
            reference = row["input_ref"]
            if reference in newest:
                continue
            inputs.remove(row)
            for question in questions:
                refs = question["reply_input_refs"]
                if reference in refs:
                    refs.remove(reference)
            if fits():
                return item
        for row in inputs:
            if row.pop("caller_evidence", None) is not None and fits():
                return item
        resolutions = state["recent_resolutions"]
        while resolutions:
            resolutions.pop(0)
            if fits():
                return item
        facts = state["execution_facts"]
        while historical:
            del facts[-historical]
            historical -= 1
            if fits():
                return item
        for fact in facts:
            if fact["call_id"] in compact_outputs and fact["output"] is not None:
                fact.update(output=None, output_truncated=True)
                if fits():
                    return item
        raise ContextBudgetExceeded("Backend context budget exceeded")
