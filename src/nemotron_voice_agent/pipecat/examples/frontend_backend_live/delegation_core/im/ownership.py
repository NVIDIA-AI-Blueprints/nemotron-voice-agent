# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-source response obligations, separate from a Work's computation and input delivery."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.im.decisions import (
    RoutingTargetUnavailable,
    WorkerCapacityUnavailable,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.work_provenance import (
    Attribution,
    Binding,
    BranchSources,
    OwnerSettlement,
    OwnerState,
    Provenance,
    TaskFact,
)
from nemotron_voice_agent.pipecat.shared.ids import uid

if TYPE_CHECKING:
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.im.run import (
        Batch,
        TaskRun,
        WorkRun,
    )
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.im.session import IMSession
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.ledger.records import Task


@dataclass
class Edge:
    """One canonical source's selected target and its actual per-task delivery state."""

    ref: str
    source: str
    branch: str
    pending: set[str]
    state: str = "pending"
    outcome: str | None = None
    to_owner: str | None = None
    transferred_revision: int | None = None
    continuation_of: str | None = None


@dataclass(frozen=True)
class _OwnerFacts:
    state: OwnerState
    bindings: tuple[Binding, ...]
    settlements: tuple[OwnerSettlement, ...]
    request_sources: tuple[BranchSources, ...]
    disposition: str | None
    tasks: tuple[TaskFact, ...]


@dataclass
class Owner:
    """The one lifecycle owner of a real Delegation's current response frame."""

    ref: str
    order: int
    edges: dict[str, Edge] = field(default_factory=dict)
    composed: bool = False
    disposition: str | None = None
    settlements: dict[str, tuple[OwnerSettlement, tuple[Binding, ...]]] = field(default_factory=dict)
    flushing: bool = False
    controls: set[str] = field(default_factory=set)
    _published: _OwnerFacts | None = field(default=None, init=False, repr=False)
    _revision: int = field(default=-1, init=False, repr=False)

    def revision_for(self, facts: _OwnerFacts) -> int:
        """Version the resolved facts at publication so revisions stay consistent on replay."""
        if facts != self._published:
            self._published = facts
            self._revision += 1
        return self._revision

    @property
    def pending(self) -> bool:
        """Whether a placement or publication still needs this response."""
        return any(edge.pending or edge.state not in ("settled", "transferred") for edge in self.edges.values())

    def state(self) -> OwnerState:
        """Resolve the facts downstream consumers use to present work."""
        edges = self.edges.values()
        branches = tuple(dict.fromkeys(edge.branch for edge in edges))
        unsettled = {edge.branch for edge in edges if edge.state != "settled"}
        pending = self.pending
        return OwnerState(
            branches=branches,
            pending=pending,
            transferred=bool(edges) and not pending and all(edge.state == "transferred" for edge in edges),
            answered=bool(edges)
            and not pending
            and all(edge.state == "settled" and edge.outcome == "answered" for edge in edges),
            settled=tuple(branch for branch in branches if branch not in unsettled),
            failed=tuple(dict.fromkeys(edge.branch for edge in edges if edge.outcome == "failed")),
            successors=tuple(dict.fromkeys(edge.to_owner for edge in edges if edge.to_owner is not None)),
        )


class ResponseOwnership:
    """Track owned output obligations without duplicating callers, writers, actions or native runtimes."""

    def __init__(self, session: IMSession):
        """Use the session's existing response book, limits and lifecycle."""
        self.session = session
        self.owners: dict[str, Owner] = {}
        self.branches: dict[str, WorkRun] = {}
        self._placement_waits: dict[str, asyncio.Task] = {}
        self._owner_order = 0

    def owner(self, source: str) -> Owner:
        """Return the bookkeeping owner of one real source."""
        if source not in self.owners:
            self._owner_order += 1
            self.owners[source] = Owner(source, self._owner_order)
        return self.owners[source]

    def register(self, work: WorkRun, predecessors: Sequence[Task | None]) -> None:
        """Give a genuinely new Work its own output branch; retain unfinished input-edge identity."""
        ref = work.branch_ref
        predecessor_tasks = {task.id for task in predecessors if task is not None}
        if predecessor_tasks and len(predecessor_tasks) == len(predecessors):
            # A branch link carries all of its playback, including any sibling task's answer.
            complete = {
                branch.id: branch_ref
                for branch_ref, branch in self.branches.items()
                if all(task.task_id in predecessor_tasks for task in branch.tasks)
            }
            work.predecessor_refs.update(complete.values())
            work.predecessor_items = tuple(
                task.published_answer_item_id
                for task in predecessors
                if task is not None and task.work not in complete and task.published_answer_item_id is not None
            )
        self.branches[ref] = work
        task_ids = tuple(task.task_id for task in work.tasks)
        for _, edge in self._obligations():
            if edge.continuation_of is None or edge.continuation_of != work.record.continues:
                continue
            work.shared_response = True
            work.record.carrier = edge.source
            self._inherit_branch(work, edge.branch)
            edge.branch, edge.continuation_of = ref, None
        for source in work.requests:
            previous = next(
                (
                    edge
                    for edge in self.owner(source).edges.values()
                    if edge.pending
                    and edge.state != "settled"
                    and (old := self.branches.get(edge.branch)) is not None
                    and (old.ended or any(task.task_id == work.record.continues and task.ended for task in old.tasks))
                    and work.record.continues in (old.id, *(task.task_id for task in old.tasks))
                ),
                None,
            )
            if previous is None:
                self._edge(source, ref, task_ids)
            else:
                old_branch = self.branches[previous.branch]
                if self.owner(old_branch.carrier).order > self.owner(work.carrier).order:
                    work.record.carrier = old_branch.carrier
                    work.shared_response = True
                    self.owner(work.carrier).composed = True
                predecessor = work.record.continues
                if predecessor in previous.pending and len(previous.pending) > 1:
                    previous.pending.remove(predecessor)
                    self._edge(source, ref, task_ids)
                    continue
                self._inherit_branch(work, previous.branch)
                previous.branch, previous.pending = ref, set(task_ids)
                if previous.state == "transferred":
                    previous.to_owner, previous.transferred_revision = work.carrier, work.binding_revision
                else:
                    previous.state = "pending"
                work.shared_response = self.owner(source).composed
        if work.carrier not in work.requests and not any(
            edge.branch == ref for edge in self.owner(work.carrier).edges.values()
        ):
            self._edge(work.carrier, ref, ()).state = "active"

    def _inherit_branch(self, work: WorkRun, ref: str) -> None:
        if ref != work.branch_ref:
            work.predecessor_refs.add(ref)

    def _edge(self, source: str, branch: str, tasks: Sequence[str]) -> Edge:
        edge = Edge(uid("placement"), source, branch, set(tasks))
        self.owner(source).edges[edge.ref] = edge
        return edge

    def _obligations(self) -> Iterable[tuple[Owner, Edge]]:
        return ((owner, edge) for owner in self.owners.values() for edge in owner.edges.values())

    def _batch_obligations(self, batch: Batch) -> Iterable[tuple[Owner, Edge]]:
        if batch.placement_refs:
            for source, ref in zip(batch.delegations, batch.placement_refs, strict=True):
                owner = self.owners[source]
                yield owner, owner.edges[ref]

    def reserve(self, sources: Sequence[str], task: TaskRun) -> tuple[Edge, ...]:
        """Reserve one admitted task's pending deliveries in caller order."""
        work = task.work
        composed = self.managed(work) or any(self.owner(source).composed for source in sources)
        work.shared_response = work.shared_response or composed
        carrier = self.owner(work.carrier)
        carrier.composed = carrier.composed or composed
        edges = []
        for source in sources:
            owner = self.owner(source)
            owner.composed = owner.composed or composed
            writer = self.session.book.writer(source)
            if writer is not None and composed:
                writer.usage = None
            edges.append(self._edge(source, work.branch_ref, (task.task_id,)))
        return tuple(edges)

    def release_unqueued(self, edges: Sequence[Edge]) -> None:
        """Release the exact reservations whose staged input was never queued."""
        for edge in edges:
            self.owner(edge.source).edges.pop(edge.ref, None)

    def initial_applied(self, task: TaskRun) -> None:
        """Record actual initial application independently for each task."""
        self.session.executor.delivered(task.task_id, tuple(task.request_ids), "applied")
        for owner, edge in self._obligations():
            if edge.branch == task.work.branch_ref and task.task_id in edge.pending:
                edge.pending.remove(task.task_id)
                if edge.state != "transferred":
                    edge.state = "active"
                self.finish_owner(owner)

    def delivered(self, task: TaskRun, batch: Batch) -> None:
        """Settle only this batch's actual task receipt, not another branch's reservation."""
        self.session.executor.delivered(task.task_id, tuple(batch.delegations), "applied")
        for owner, edge in self._batch_obligations(batch):
            edge.pending.discard(task.task_id)
            if edge.state != "transferred":
                edge.state = "active"
            self.finish_owner(owner)

    def delivery_unknown(self, task: TaskRun, batch: Batch) -> None:
        """An uncertain handoff is retained as evidence and never automatically resent."""
        for _, edge in self._batch_obligations(batch):
            edge.pending.discard(task.task_id)
            edge.outcome = "failed"
            if edge.state == "pending" and not edge.pending:
                edge.state = "settled"
        self.session.executor.delivered(task.task_id, tuple(batch.delegations), "unknown")

    def pending_sources(self) -> set[str]:
        """Admission budget only: these sources are never put back behind the GLOBAL placement gate."""
        return {
            owner.ref
            for owner, edge in self._obligations()
            if owner.composed and edge.pending and edge.state != "settled"
        }

    def output_held(self, work: WorkRun) -> None:
        """Keep this owner's response alive until the queued output can settle."""
        work.shared_response = self.owner(work.carrier).composed = True

    def older_input(self, work: WorkRun, source: str) -> bool:
        """Applying an older queued input never takes output back from a newer admitted source."""
        return self.owner(source).order < self.owner(work.carrier).order

    def managed(self, work: WorkRun, taker: str | None = None) -> bool:
        """Whether a Work participates in scoped ownership, permanently after its first composition."""
        return work.shared_response or self.owner(work.carrier).composed or bool(taker and self.owner(taker).composed)

    def attribution(self, work: WorkRun, *, task_ref: str | None = None) -> Attribution:
        """Capture a publication binding; later ownership moves never alter this object."""
        focused = any(task.record.history_mode == "focused" for task in work.tasks)
        return Attribution(work.branch_ref, work.carrier, work.binding_revision, focused=focused, task_ref=task_ref)

    def hand_over(self, work: WorkRun, taker: str) -> None:
        """Move future output and settle the previous writer's response."""
        old = work.carrier
        managed = self.managed(work, taker)
        if old == taker:
            return
        previous, current = self.owner(old), self.owner(taker)
        if not any(edge.branch == work.branch_ref for edge in current.edges.values()):
            edge = self._edge(
                taker, work.branch_ref, [task.task_id for task in work.tasks] if work.started_at is None else ()
            )
            if not edge.pending:
                edge.state = "active"
        transferred_owners = set()
        for owner in self.owners.values():
            if owner is not previous and owner.order >= current.order:
                continue
            for edge in owner.edges.values():
                if edge.branch != work.branch_ref or edge.state in ("settled", "transferred"):
                    continue
                edge.state, edge.to_owner = "transferred", taker
                edge.transferred_revision = work.binding_revision + 1
                transferred_owners.add(owner.ref)
        work.record.carrier = taker
        work.binding_revision += 1
        book = self.session.book
        if not managed:
            book.start(taker, previous=old)
            if book.writer(old) is not None:
                book.start(old)
                self.session.notes.drop(old)
                line = self.session.texts.handover_line.format(delegation=taker)
                book.end_after_calls(
                    old, "response.completed", last=lambda writer: writer.message(line, "commentary", source_item=True)
                )
            self.session.ledger.delegations[old].move("handed_over")
            if work.started_at is not None:
                self.session.ledger.delegations[taker].move("running")
            self.session.observe("backend.handed_over", delegation_id=old, taker=taker, work_id=work.id)
            return
        previous.composed = current.composed = work.shared_response = True
        self.session.notes.drop(old, branch_ref=work.branch_ref)
        book.start(taker)
        record = self.session.ledger.delegations[taker]
        if record.state == "queued":
            record.move("running")
        for source in transferred_owners | {old}:
            owner = self.owner(source)
            self.finish_owner(owner)
            if owner.disposition is not None:
                self._remember_settlement(current, self._settlement(owner))
        self.session.observe("backend.branch_handed_over", delegation_id=old, taker=taker, work_id=work.id)

    def provenance(self, source: str, response: str, attribution: Attribution | None) -> Provenance:
        """Produce private facts on an event envelope, never model-visible item fields."""
        owner = self.owner(source)
        return self._provenance(owner, response, attribution, self._facts(owner, attribution))

    def publish_task_state(self, task: TaskRun) -> None:
        """Report changes between ordinary response events on the current owner's stream."""
        writer = self.session.book.writer(task.work.carrier)
        if writer is None or writer.ended or writer.provenance is None:
            return
        owner = self.owner(task.work.carrier)
        facts = self._facts(owner)
        if facts.tasks and (owner._published is None or facts.tasks != owner._published.tasks):
            writer.work_status(self._provenance(owner, writer.id, None, facts))

    def _provenance(
        self, owner: Owner, response: str, attribution: Attribution | None, facts: _OwnerFacts
    ) -> Provenance:
        return Provenance(
            self.session.conversation_ref,
            response,
            owner.ref,
            owner.revision_for(facts),
            facts.bindings,
            facts.state,
            attribution,
            facts.settlements,
            request_sources=facts.request_sources,
            tasks=facts.tasks or None,
        )

    def _facts(self, owner: Owner, attribution: Attribution | None = None) -> _OwnerFacts:
        refs = {edge.branch for edge in owner.edges.values()}
        if attribution is not None:
            refs.add(attribution.branch_ref)
        bindings = {}
        for _, values in owner.settlements.values():
            for binding in values:
                previous = bindings.get(binding.branch_ref)
                if previous is None or binding.revision > previous.revision:
                    bindings[binding.branch_ref] = binding
        for ref in sorted(refs):
            if (binding := self._binding(owner, ref)) is None:
                continue
            previous = bindings.get(ref)
            if previous is None or binding.revision >= previous.revision:
                bindings[ref] = binding
        ordered_bindings = tuple(bindings[ref] for ref in sorted(bindings))
        return _OwnerFacts(
            state=owner.state(),
            bindings=ordered_bindings,
            settlements=tuple(settlement for settlement, _ in owner.settlements.values()),
            request_sources=self._request_sources(ordered_bindings, owner.ref),
            disposition=owner.disposition,
            tasks=tuple(
                TaskFact(task.task_id, branch.branch_ref, task.brief, task.execution_state)
                for binding in ordered_bindings
                if binding.owner_ref == owner.ref and (branch := self.branches.get(binding.branch_ref)) is not None
                for task in branch.tasks
            ),
        )

    def _request_sources(self, bindings: Sequence[Binding], owner_ref: str) -> tuple[BranchSources, ...]:
        """Read original input identity from the Work, where publication-only edges never add a request."""
        return tuple(
            BranchSources(binding.branch_ref, tuple(dict.fromkeys(branch.requests)))
            for binding in bindings
            if (branch := self.branches.get(binding.branch_ref)) is not None
            and branch.carrier == owner_ref
            and branch.requests
        )

    def _binding(self, owner: Owner, ref: str) -> Binding | None:
        branch = self.branches.get(ref)
        if branch is None:
            return None
        transferred = next(
            (edge for edge in owner.edges.values() if edge.branch == ref and edge.state == "transferred"), None
        )
        carrier, revision = (
            (transferred.to_owner, transferred.transferred_revision)
            if transferred is not None
            else (branch.carrier, branch.binding_revision)
        )
        return Binding(ref, carrier, revision, tuple(sorted(branch.predecessor_refs)), branch.predecessor_items)

    def handover_message_source(
        self, source: str, taker: str, carrier: str, control_id: str, previous: str | None
    ) -> bool:
        """Hand over a message-only source that has no separate branch or control obligation."""
        owner = self.owner(source)
        if owner.edges or owner.controls != {control_id}:
            return False
        session = self.session
        session.book.start(source, previous=previous)
        writer = session.book.running(source)
        if writer is not None:
            writer.message(session.texts.handover_line.format(delegation=taker), "commentary", source_item=True)
        owner.disposition = "handed_over"
        record = session.ledger.delegations[source]
        if not record.ended:
            record.move("handed_over")
        session.book.end(source, "response.completed")
        self._remember_settlement(self.owner(carrier), self._settlement(owner))
        return True

    def _settlement(self, owner: Owner) -> OwnerSettlement:
        facts = self._facts(owner)
        return OwnerSettlement(owner.ref, owner.revision_for(facts), owner.disposition, facts.state)

    def _remember_settlement(self, owner: Owner, settlement: OwnerSettlement) -> None:
        previous = owner.settlements.get(settlement.owner_ref)
        if previous is None or previous[0] != settlement:
            source = self.owner(settlement.owner_ref)
            bindings = tuple(
                binding
                for ref in sorted(settlement.state.branches)
                if (binding := self._binding(source, ref)) is not None
            )
            owner.settlements[settlement.owner_ref] = (settlement, bindings)

    def work_finished(self, work: WorkRun, state: str) -> bool:
        """Retain sibling and held-output obligations when one Work ends."""
        continuing = (
            not self.session.closed
            and not self.session.detached
            and not (work.stop_reason is not None and work.stop_reason.discard_pending_requests)
            and any(
                edge.branch == work.branch_ref
                and edge.pending
                and edge.state == "transferred"
                and edge.source not in work.requests
                for _owner, edge in self._obligations()
            )
        )
        changed_owners = {}
        for owner, edge in self._obligations():
            if edge.branch != work.branch_ref or edge.state == "settled":
                continue
            if edge.pending and edge.source not in work.requests:
                continue  # An unlanded canonical request still needs its existing follow-up.
            if edge.state == "transferred":
                if edge.pending:
                    edge.pending.clear()
                    changed_owners[owner.ref] = owner
                continue
            edge.pending.clear()
            edge.outcome = "failed" if "failed" in (state, edge.outcome) else state
            if not work.held:
                edge.state = "settled"
            changed_owners[owner.ref] = owner
        if continuing:
            owner = self.owner(work.carrier)
            for edge in owner.edges.values():
                if edge.branch == work.branch_ref and edge.state != "transferred":
                    edge.state, edge.continuation_of = "active", work.id
        if not self.managed(work):
            return False
        for source, owner in changed_owners.items():
            if source != work.carrier:
                self.finish_owner(owner)
        self.finish_owner(self.owner(work.carrier))
        return True

    def discard_pending(self, work: WorkRun, sources: Sequence[str], *, tasks: Sequence[str] | None = None) -> None:
        """An explicit stop retires only this Work's unapplied edges, not its source's sibling branch."""
        owners = set()
        selected = set(tasks) if tasks is not None else None
        for _, edge in self._obligations():
            if edge.branch != work.branch_ref or edge.source not in sources or not edge.pending:
                continue
            removed = set(edge.pending) if selected is None else edge.pending & selected
            if not removed:
                continue
            edge.pending.difference_update(removed)
            if edge.state != "transferred" and not edge.pending:
                edge.state, edge.outcome = "settled", "cancelled"
                edge.continuation_of = None
            owners.add(edge.source)
        for source in owners:
            self.finish_owner(self.owner(source))

    def finish_owner(self, owner: Owner) -> None:
        """Write one logical terminal only after actual branch obligations and held publications settle."""
        if owner.disposition is not None or not (owner.edges or owner.controls):
            return
        controls = [self.session.ledger.controls[key] for key in owner.controls]
        if any(control.state == "pending" for control in controls):
            return
        if owner.pending:
            return
        book = self.session.book
        outcomes = [edge.outcome for edge in owner.edges.values() if edge.state == "settled"]
        failures = [control for control in controls if control.state in ("refused", "failed", "unknown")]
        capacity_refused = sum(
            control.state == "refused" and control.receipt.get("outcome") == WorkerCapacityUnavailable.outcome
            for control in failures
        )
        target_refused = sum(
            control.state == "refused" and control.receipt.get("outcome") == RoutingTargetUnavailable.outcome
            for control in failures
        )
        routing_refused = capacity_refused + target_refused
        disposition = (
            "failed"
            if "failed" in outcomes or len(failures) > routing_refused
            else "handed_over"
            if not routing_refused and owner.edges and all(edge.state == "transferred" for edge in owner.edges.values())
            else "answered"
            if routing_refused or "answered" in outcomes or (controls and not owner.edges)
            else "cancelled"
        )
        record = self.session.ledger.delegations.get(owner.ref)
        if record is not None and record.ended:
            disposition = record.state
        owner.disposition = disposition
        settlement = self._settlement(owner)
        for source in {
            branch.carrier
            for edge in owner.edges.values()
            if edge.state == "transferred" and (branch := self.branches.get(edge.branch)) is not None
        } - {owner.ref}:
            self._remember_settlement(self.owner(source), settlement)
        if record is not None and not record.ended:
            record.move(disposition)
        writer = book.writer(owner.ref)
        if writer is None:
            return  # An app frame already ended; never manufacture a second response stream.
        book.start(owner.ref)
        if disposition == "cancelled":
            book.cancelled(owner.ref)
        elif disposition == "failed":
            failure = next(
                (
                    task.failure
                    for edge in owner.edges.values()
                    if edge.state == "settled" and (branch := self.branches.get(edge.branch)) is not None
                    for task in branch.tasks
                    if task.failure is not None
                ),
                None,
            )
            if failure is not None:
                book.end_after_calls(owner.ref, failure.kind, fields=failure.fields)
            else:
                book.end_after_calls(
                    owner.ref, "response.failed", fields={"error": {"code": "server_error", "message": "Work failed."}}
                )
        else:
            if routing_refused:
                texts = self.session.texts
                self.session.routing_notice(
                    owner.ref,
                    texts.capacity_unavailable_output if capacity_refused else texts.routing_failed_output,
                    remember_input=not owner.edges and len(controls) == routing_refused,
                )
            book.end_after_calls(owner.ref, "response.completed")

    def members(self, source: str) -> list[WorkRun]:
        """Include ended members whose genuine output is still held, not only scheduler-live Works."""
        return [branch for branch in self.branches.values() if branch.carrier == source]

    def has_unsettled_sibling(self, source: str, work_id: str) -> bool:
        """Include selected siblings whose input has yet to land."""
        return any(
            edge.state not in ("settled", "transferred") and self.branches[edge.branch].id != work_id
            for edge in self.owner(source).edges.values()
        )

    def flush(self, source: str) -> None:
        """Drain every current member until another app batch closes the owner's frame."""
        owner = self.owner(source)
        if owner.flushing:
            return
        owner.flushing = True
        try:
            for work in self.members(source):
                work.flush_held_output()
                if self.session.book.running(source) is None:
                    return
                if work.ended and not work.held:
                    for edge in owner.edges.values():
                        if edge.branch == work.branch_ref and edge.outcome is not None and edge.state != "transferred":
                            edge.state = "settled"
                            edge.pending.clear()
            if owner.composed:
                self.finish_owner(owner)
            self.session.notes.resume(source)
        finally:
            owner.flushing = False

    def wait_to_flush(self, source: str) -> None:
        """Retain a GLOBAL-only commit wait without blocking the response reader or adding a timer."""
        if source in self._placement_waits:
            return

        async def waiting() -> None:
            try:
                await self.session.dispatch_placement()
            finally:
                self._placement_waits.pop(source, None)
            if not self.session.closed:
                self.flush(source)

        self._placement_waits[source] = self.session.spawn(waiting())

    def protected_works(self) -> set[str]:
        """Keep only actual outstanding owners reachable through normal ledger pruning."""
        calls = self.session.book.pending_calls()
        protected = {action.work for call_id, action in self.session.ledger.actions.items() if call_id in calls}
        protected_branches = set()
        for owner in self.owners.values():
            outstanding = owner.composed and owner.disposition is None
            protected_branches.update(
                edge.branch
                for edge in owner.edges.values()
                if outstanding or edge.pending or edge.state not in ("settled", "transferred")
            )
            if outstanding:
                protected_branches.update(
                    binding.branch_ref for _, bindings in owner.settlements.values() for binding in bindings
                )
        protected.update(branch.id for ref, branch in self.branches.items() if branch.held or ref in protected_branches)
        return protected

    def owed_output(self, source: str) -> bool:
        """Whether publication or independent computation remains for this response owner."""
        owner = self.owners.get(source)
        return any(work.held or not work.ended for work in self.members(source)) or (
            owner is not None and any(self.session.ledger.controls[key].state == "pending" for key in owner.controls)
        )

    def listening(self, source: str) -> bool:
        """A completed app frame does not end a still-attached composite source's ownership."""
        owner, record = self.owner(source), self.session.ledger.delegations.get(source)
        return bool(
            owner.composed
            and owner.disposition is None
            and record is not None
            and not record.ended
            and self.session.caller_attached
            and not self.session.detached
        )

    def end_call(self, kept: set[str]) -> None:
        """Discard unheard publication for stopped call-owned branches, never a kept branch's computation."""
        for branch in self.branches.values():
            if branch.id in kept:
                continue
            branch.drop_held("call_ended")
            for _, edge in self._obligations():
                if edge.branch != branch.branch_ref or edge.state == "settled":
                    continue
                edge.pending.clear()
                if edge.state != "transferred":
                    edge.state = "settled"
                    edge.continuation_of = None
                    edge.outcome = branch.record.state if branch.record.ended else "cancelled"
        # The call has already closed its streams. Retire only logical owners whose genuine obligations settled;
        # kept branches remain active, and no replacement response is created for discarded speech.
        for owner in tuple(self.owners.values()):
            if owner.composed:
                self.finish_owner(owner)

    def prune(self) -> None:
        """Release closed owner graphs under the ledger's existing reachability and retention policy."""
        needed = self.protected_works()
        for ref, branch in tuple(self.branches.items()):
            if branch.id not in self.session.ledger.works and branch.id not in needed:
                del self.branches[ref]
        for source, owner in tuple(self.owners.items()):
            for ref, edge in tuple(owner.edges.items()):
                if source not in self.session.ledger.delegations or edge.branch not in self.branches:
                    del owner.edges[ref]
            if owner.disposition is not None:
                owner.settlements = {
                    ref: settlement
                    for ref, settlement in owner.settlements.items()
                    if ref in self.session.ledger.delegations
                }
            if source not in self.session.ledger.delegations and not owner.edges:
                del self.owners[source]
