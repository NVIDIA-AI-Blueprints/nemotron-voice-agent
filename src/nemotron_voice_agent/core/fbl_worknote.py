# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The work note: the frontend's record of its open delegations, and the line the talker reads about them."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from enum import StrEnum
from hashlib import sha256
from typing import TYPE_CHECKING

from nemotron_voice_agent.core.fbl_prompts import PromptSet
from nemotron_voice_agent.core.work_provenance import Attribution, TaskFact

if TYPE_CHECKING:
    from nemotron_voice_agent.core.fbl_ownership import WorkOwnership

REQUEST_CHARS = 140
TASK_STATUS_TEXT = {"answered": "finished", "waiting_client": "waiting for application input"}
PROGRESS_STATES = frozenset(("queued", "running", "waiting_client"))


class WorkState(StrEnum):
    """Where an open delegation stands."""

    WAITING = "waiting"
    RUNNING = "running"


@dataclass
class ToolCall:
    """One tool call of a delegation's latest response that had some."""

    name: str
    status: str | None = None


@dataclass
class OpenWork:
    """One open delegation, as the note knows it."""

    id: str
    request: str
    created_at: float
    state: WorkState = WorkState.WAITING
    started_at: float | None = None
    calls: dict[str, ToolCall] = field(default_factory=dict)
    calls_response: str | None = None
    parts: tuple[tuple[int, str], ...] = ()
    carries: tuple[str, ...] = ()
    progress: str | None = None
    news: bool = False
    revision: int = 0
    progress_offers: int = 0
    ready: int = 0
    ended: bool = False
    waits_for_app: bool = False
    reserved: bool = False
    retired: bool = False
    placeholders: dict[str, int] = field(default_factory=dict)
    task_names: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ProgressKey:
    """A real transport delegation and one opaque Work branch, never a synthetic delegation ID."""

    delegation_id: str
    branch_ref: str


@dataclass
class TaskProgress:
    """Latest verified wording for one task on its branch's current binding."""

    text: str
    news: bool


@dataclass(kw_only=True)
class BranchWork(OpenWork):
    """One Work's progress state, whose inherited ID is always its actual current transport delegation."""

    branch_ref: str
    owner_revision: int = 0
    request_known: bool = False
    inherited_progress: set[str] = field(default_factory=set, repr=False)
    task_progress: dict[str, TaskProgress] = field(default_factory=dict)

    @property
    def progress_key(self) -> ProgressKey:
        """The scoped selector for this branch's current progress."""
        return ProgressKey(self.id, self.branch_ref)


@dataclass
class PendingResult:
    """A published result awaiting frontend presentation."""

    parent: OpenWork
    branch: BranchWork | None
    task_ref: str | None
    request_refs: tuple[str, ...]
    request_parts: tuple[tuple[int, str], ...]
    task_label: str | None

    @property
    def request(self) -> str:
        """Return the wording captured for this publication."""
        return " / ".join(words for _, words in self.request_parts)


@dataclass(frozen=True)
class ProgressSource:
    """The identity and evidence revision offered to one progress wording call."""

    entry: OpenWork
    revision: int
    delegation_id: str = field(kw_only=True)
    branch_ref: str | None = field(default=None, kw_only=True)
    owner_revision: int = field(default=0, kw_only=True)
    task_refs: tuple[str, ...] = field(default=(), kw_only=True)
    includes_branch: bool = field(default=True, kw_only=True)

    @property
    def id(self) -> str:
        """The delegation whose evidence was offered."""
        return self.delegation_id


def humanize(tool_name: str) -> str:
    """Return a tool name as words: underscores and hyphens become spaces."""
    return re.sub(r"[_\-]+", " ", tool_name).strip()


def shorten(request: str) -> str:
    """Return a request as the note quotes it: at most ``REQUEST_CHARS`` characters."""
    return request if len(request) <= REQUEST_CHARS else request[:REQUEST_CHARS] + "..."


class WorkNote:
    """The frontend's one record of its open work, and the line the talker reads from it."""

    def __init__(self, prompts: PromptSet, *, tracks: bool, clock: Callable[[], float], observe: Callable[..., None]):
        """Start empty; only a part that reports events (``tracks``) gets entries, since nothing else ends one."""
        self.prompts, self.tracks, self.clock, self.observe = prompts, tracks, clock, observe
        self.entries: dict[str, OpenWork] = {}
        self.branches: dict[str, BranchWork] = {}
        self._confirmed_requests: dict[str, tuple[int, str]] = {}
        self._request_turns: dict[str, tuple[tuple[int, str], ...]] = {}
        self._scoped: set[str] = set()
        self._ready_items: dict[tuple[str, str], PendingResult] = {}
        self._settled_items: set[tuple[str, str]] = set()
        self._ownership: WorkOwnership | None = None
        self._made = 0
        self.on_answer: Callable[[], None] = lambda: None
        self.on_settled: Callable[[], None] = lambda: None
        self.on_confirm: Callable[[str], None] = lambda delegation_id: None

    def sync_ownership(self, ownership: WorkOwnership) -> None:
        """Apply host branch bindings without moving already published ready items between delegations."""
        self._ownership = ownership
        for branch_ref, binding in ownership.bindings.items():
            entry = self.branches.get(branch_ref)
            if entry is not None and entry.owner_revision != binding.revision:
                entry.owner_revision = binding.revision
                entry.progress, entry.news, entry.calls, entry.calls_response = None, False, {}, None
                entry.task_progress.clear()
                entry.retired = False
                entry.revision += 1
            delegation_id = ownership.current_transport(branch_ref)
            if delegation_id is None:
                continue
            parent = self.entries.get(delegation_id)
            if parent is None:
                continue
            self._scoped.add(delegation_id)
            if entry is None:
                values = {item.name: getattr(parent, item.name) for item in fields(OpenWork)}
                values.update(
                    calls=dict(parent.calls),
                    placeholders=dict(parent.placeholders),
                    task_names={},
                    ready=0,
                    ended=False,
                    retired=False,
                )
                entry = BranchWork(
                    **values,
                    branch_ref=branch_ref,
                    owner_revision=binding.revision,
                    request_known=branch_ref not in ownership.request_sources
                    and not ownership.is_composite(delegation_id),
                )
                self.branches[branch_ref] = entry
            elif entry.id != delegation_id or entry.owner_revision != binding.revision:
                entry.created_at = min(entry.created_at, parent.created_at)
                starts = [start for start in (entry.started_at, parent.started_at) if start is not None]
                entry.started_at = min(starts) if starts else None
                entry.id, entry.owner_revision = delegation_id, binding.revision
                entry.progress, entry.news, entry.calls, entry.calls_response = None, False, {}, None
                entry.task_progress.clear()
                entry.retired = False
                entry.revision += 1
            for task in ownership.tasks_for(branch_ref):
                parent.task_names[task.task_ref] = self._brief(task.brief)
                if task.state in ("answered", "cancelled", "failed", "stop_unconfirmed"):
                    entry.task_progress.pop(task.task_ref, None)
        self._sync_request_sources(ownership)
        for binding in ownership.continuations():
            entry = self.branches.get(binding.branch_ref)
            if entry is None:
                continue
            for predecessor in binding.predecessors:
                if predecessor in entry.inherited_progress:
                    continue
                previous = self.branches.get(predecessor)
                if previous is not None:
                    self._inherit_progress(
                        entry, previous, inherit_request=binding.branch_ref not in ownership.request_sources
                    )
                    entry.inherited_progress.add(predecessor)
        for branch_ref, entry in tuple(self.branches.items()):
            if branch_ref not in ownership.bindings and entry.ready == 0:
                self.branches.pop(branch_ref)
        transports = {ownership.transport(owner) for owner in ownership.owners} | set(self.entries)
        private_transports = set(self._scoped)
        retained_items = {
            (ownership.frames[response_id][1], item_id)
            for response_id, item_id in ownership.items
            if response_id in ownership.frames
        }
        self._scoped.intersection_update(transports)
        self._settled_items = {
            key
            for key in self._settled_items
            if key in retained_items or (key[0] in transports and key[0] not in private_transports)
        }

    def _sync_request_sources(self, ownership: WorkOwnership) -> None:
        """Join only confirmed frontend wording for sources Core actually assigned to the Work."""
        retained = self.entries.keys() | ownership.transports.values()
        for branch_ref, sources in ownership.request_sources.items():
            entry = self.branches.get(branch_ref)
            if entry is None:
                continue
            retained.update(sources)
            parts = tuple(
                sorted(self._confirmed_requests[source] for source in sources if source in self._confirmed_requests)
            )
            if entry.request_known != bool(parts) or parts != entry.parts:
                entry.parts, entry.request_known = parts, bool(parts)
                entry.request = " / ".join(words for _, words in parts)
                entry.revision += 1
        self._confirmed_requests = {
            source: part for source, part in self._confirmed_requests.items() if source in retained
        }
        self._request_turns = {source: turns for source, turns in self._request_turns.items() if source in retained}

    @staticmethod
    def _inherit_progress(entry: BranchWork, previous: BranchWork, *, inherit_request: bool) -> None:
        """Carry progress timing and allowance across a host-confirmed continuation."""
        entry.progress_offers = max(entry.progress_offers, previous.progress_offers)
        entry.created_at = min(entry.created_at, previous.created_at)
        starts = [start for start in (entry.started_at, previous.started_at) if start is not None]
        started_at = min(starts, default=None)
        if entry.started_at != started_at:
            entry.started_at = started_at
            entry.revision += 1
        if inherit_request and previous.request_known:
            entry.request, entry.parts, entry.request_known = previous.request, previous.parts, True

    def _branch(self, delegation_id: str, attribution: Attribution | None = None) -> BranchWork | None:
        if attribution is not None:
            return self.branches.get(attribution.branch_ref)
        matching = [entry for entry in self.branches.values() if entry.id == delegation_id]
        return matching[0] if len(matching) == 1 else None

    def _fact_entry(self, delegation_id: str, attribution: Attribution | None = None) -> OpenWork | None:
        entry = self._branch(delegation_id, attribution)
        if attribution is not None:
            if entry is None or entry.id != delegation_id or entry.owner_revision != attribution.binding_revision:
                return None
            return entry
        return entry or (self.entries.get(delegation_id) if delegation_id not in self._scoped else None)

    def publication_current(self, delegation_id: str, attribution: Attribution | None = None) -> bool:
        """Whether the publication's exact source/binding is still known; not a relevance judgment."""
        return self._fact_entry(delegation_id, attribution) is not None

    def progress_key(self, entry: OpenWork) -> str | ProgressKey:
        """Select a branch with a typed scope while retaining the legacy string API."""
        return entry.progress_key if isinstance(entry, BranchWork) else entry.id

    def attachment_progress(self) -> list[dict]:
        """Keep the allowance of each retained branch, including its observed zero."""
        entries = {id(entry): (entry, True) for entry in self.open()}
        for entry in self.branches.values():
            entries.setdefault(id(entry), (entry, False))
        rows = []
        for entry, opened in entries.values():
            row = {
                "delegation_id": entry.id,
                "branch_ref": None,
                "progress_offers": entry.progress_offers,
            }
            if isinstance(entry, BranchWork):
                row.update(branch_ref=entry.branch_ref, binding_revision=entry.owner_revision)
            if opened:
                row.update(progress=entry.progress, news=entry.news)
                if isinstance(entry, BranchWork) and entry.task_progress:
                    row["task_progress"] = {ref: note.text for ref, note in entry.task_progress.items() if note.news}
            rows.append(row)
        return rows

    def restore_attachment_progress(self, rows: list[dict], ownership: WorkOwnership) -> None:
        """Restore counts through exact replayed ownership while leaving wording with its original binding."""
        received: dict[str, int] = {}
        for row in rows:
            branch, delegation_id = row["branch_ref"], row["delegation_id"]
            spent = row["progress_offers"]
            if branch is None:
                entry = self.entries.get(delegation_id)
                if entry is not None:
                    entry.progress_offers = max(entry.progress_offers, spent)
            else:
                entry = self.branches.get(branch)
                received[branch] = max(received.get(branch, 0), spent)
                if entry is not None and row.get("binding_revision", entry.owner_revision) != entry.owner_revision:
                    continue
            if (
                entry is not None
                and entry.id == delegation_id
                and "progress" in row
                and entry.progress == row["progress"]
            ):
                entry.news = entry.news or row["news"]
            if isinstance(entry, BranchWork) and entry.id == delegation_id:
                for ref, progress in row.get("task_progress", {}).items():
                    note = entry.task_progress.get(ref)
                    if note is not None and note.text == progress:
                        note.news = True
        for binding in ownership.continuations():
            if binding.predecessors:
                received.setdefault(binding.branch_ref, max(received.get(ref, 0) for ref in binding.predecessors))
        for branch, entry in self.branches.items():
            entry.progress_offers = max(entry.progress_offers, received.get(branch, 0))

    def restore_request_wording(
        self, confirmed: dict[str, tuple[tuple[int | None, str], ...]], ownership: WorkOwnership
    ) -> None:
        """Restore exact accepted wording after replay establishes its Core scope."""
        for source, turns in confirmed.items():
            if source not in self._confirmed_requests:
                self._made += 1
                self._confirmed_requests[source] = (self._made, " ".join(words for _, words in turns))
            identified = tuple((sequence, words) for sequence, words in turns if sequence is not None)
            if len(identified) == len(turns):
                self.remember_request_turns(source, identified)
        self._sync_request_sources(ownership)

    def branch_ended(self, branch_ref: str) -> None:
        """End only one branch's progress; original published results retain their ready counts."""
        entry = self.branches.get(branch_ref)
        if entry is not None:
            entry.ended, entry.news = True, False
            entry.task_progress.clear()
            entry.revision += 1

    def __contains__(self, delegation_id: str) -> bool:
        """Return whether the delegation is open in the note."""
        return delegation_id in self.entries

    def request_confirmed(self, delegation_id: str) -> bool:
        """Return whether the delegation was accepted for the retained work."""
        return delegation_id in self._confirmed_requests

    def reserve(self, request: str) -> str | None:
        """Reserve an entry for a request about to be delegated, so no turn decided meanwhile reads "none"."""
        if not self.tracks:
            return None
        self._made += 1
        reservation = f"reserved-{self._made}"
        self.entries[reservation] = OpenWork(
            reservation, request, self.clock(), parts=((self._made, request),), reserved=True
        )
        return reservation

    def confirm(self, reservation: str | None, delegation_id: str) -> None:
        """Give the reserved entry the accepted ``delegation_id``, in its place."""
        entry = self.entries.get(reservation) if reservation else None
        if entry is None:
            return
        confirmed = self._confirmed_requests[delegation_id] = entry.parts[0]
        existing = self.carrier(delegation_id)
        if existing is not None and existing is not entry:
            # The transport may have already bound results or transferred work before acceptance.
            placeholder = existing.placeholders.get(delegation_id)
            matched = [existing]
            if placeholder is not None:
                for result in self._ready_items.values():
                    if any(order == placeholder for order, _ in result.request_parts):
                        result.request_parts = tuple(
                            sorted(
                                confirmed if order == placeholder else (order, words)
                                for order, words in result.request_parts
                            )
                        )
                matched.extend(
                    branch
                    for branch in self.branches.values()
                    if branch.request_known and any(order == placeholder for order, _ in branch.parts)
                )
            for target in matched:
                target.placeholders.pop(delegation_id, None)
                parts = (part for part in target.parts if part[0] != placeholder)
                target.parts = tuple(sorted(set((*parts, *entry.parts))))
                target.request = " / ".join(words for _, words in target.parts)
                target.created_at = min(target.created_at, entry.created_at)
                target.reserved = False
                target.revision += 1
            self.entries.pop(reservation, None)
            self.on_confirm(delegation_id)
            return
        entry.id, entry.reserved = delegation_id, False
        self.entries = {(delegation_id if key == reservation else key): value for key, value in self.entries.items()}
        self.on_confirm(delegation_id)

    def release(self, reservation: str | None) -> None:
        """Remove the reserved entry of a refused request."""
        if reservation:
            self.entries.pop(reservation, None)

    def typed(self, delegation_id: str) -> None:
        """Add an entry for a delegation the frontend did not start: the application's typed run."""
        if self.tracks and delegation_id not in self.entries:
            self._made += 1
            label = self.prompts.typed_request_label
            self.entries[delegation_id] = OpenWork(
                delegation_id,
                label,
                self.clock(),
                parts=((self._made, label),),
                placeholders={delegation_id: self._made},
            )

    def reopen(self, delegation_id: str) -> None:
        """Start a new trusted logical request on the same transport ID without losing old published results."""
        if not self.tracks:
            return
        self.typed(delegation_id)
        entry = self.entries[delegation_id]
        self._made += 1
        entry.request = self.prompts.typed_request_label
        entry.parts = ((self._made, entry.request),)
        entry.placeholders = {delegation_id: self._made}
        entry.created_at, entry.started_at, entry.state = self.clock(), None, WorkState.WAITING
        entry.progress, entry.news, entry.calls, entry.calls_response = None, False, {}, None
        entry.task_names.clear()
        entry.ended, entry.retired, entry.waits_for_app, entry.progress_offers = False, False, False, 0
        entry.revision += 1
        indexed = 0
        for key, result in self._ready_items.items():
            if key[0] == delegation_id:
                result.parent = entry
                indexed += 1
        entry.ready = max(entry.ready, indexed)

    def running(self, delegation_id: str) -> None:
        """Mark work as running and invalidate progress wording based on its waiting state."""
        entries = (
            self.entries.get(delegation_id),
            *(branch for branch in self.branches.values() if branch.id == delegation_id),
        )
        for entry in entries:
            if entry is not None and entry.state != WorkState.RUNNING:
                entry.state = WorkState.RUNNING
                if entry.started_at is None:
                    entry.started_at = self.clock()
                entry.revision += 1

    def call_started(
        self,
        delegation_id: str,
        response_id: str | None,
        item_id: str,
        name: str,
        *,
        attribution: Attribution | None = None,
    ) -> None:
        """Note a tool call of response ``response_id`` that runs now; a new response starts the calls anew."""
        calls = self._calls(delegation_id, response_id, attribution=attribution)
        if calls is not None and calls.get(item_id) != ToolCall(name):
            calls[item_id] = ToolCall(name)
            self._fact_entry(delegation_id, attribution).revision += 1

    def call_ended(
        self,
        delegation_id: str,
        response_id: str | None,
        item_id: str,
        name: str,
        status: str,
        *,
        attribution: Attribution | None = None,
    ) -> None:
        """Note a tool call of response ``response_id`` that ended with the official ``status``."""
        calls = self._calls(delegation_id, response_id, attribution=attribution)
        if calls is not None:
            calls[item_id] = ToolCall(name, status)
            self._fact_entry(delegation_id, attribution).revision += 1

    def _calls(
        self,
        delegation_id: str,
        response_id: str | None,
        *,
        attribution: Attribution | None = None,
    ) -> dict[str, ToolCall] | None:
        """Return the delegation's calls, started anew for a response other than theirs."""
        entry = self._fact_entry(delegation_id, attribution)
        if entry is None:
            return None
        if entry.calls_response != response_id:
            entry.calls, entry.calls_response = {}, response_id
            entry.revision += 1
        return entry.calls

    def progress(self, delegation_id: str, line: str, *, attribution: Attribution | None = None) -> None:
        """Note the delegation's newest progress line."""
        self._set_progress(delegation_id, line, attribution, news=True)

    def restore_progress(self, delegation_id: str, line: str, *, attribution: Attribution | None = None) -> None:
        """Restore retained factual context without new evidence, a budget charge, or replacing fresher news."""
        self._set_progress(delegation_id, line, attribution, news=False)

    def _set_progress(self, delegation_id: str, line: str, attribution: Attribution | None, *, news: bool) -> None:
        entry = self._fact_entry(delegation_id, attribution)
        if entry is None or entry.ended or entry.retired or not (text := line.strip()):
            return
        task_ref = attribution.task_ref if attribution is not None else None
        if task_ref is not None and isinstance(entry, BranchWork):
            tasks = self._tasks(entry)
            if tasks and not any(task.task_ref == task_ref and task.state in PROGRESS_STATES for task in tasks):
                return
            existing = entry.task_progress.get(task_ref)
            if news or existing is None or not existing.news:
                entry.task_progress[task_ref] = TaskProgress(text, news)
        elif news or not entry.news:
            entry.progress, entry.news = text, news
        if news:
            entry.revision += 1

    def waits_for_app(self, delegation_id: str, waiting: bool, *, branch_refs: tuple[str, ...] = ()) -> None:
        """Note whether the delegation waits for the application's outputs; once they came, its calls are done."""
        entries = (
            [self.branches[ref] for ref in branch_refs if ref in self.branches]
            if branch_refs
            else [
                self.entries.get(delegation_id),
                *(entry for entry in self.branches.values() if entry.id == delegation_id),
            ]
        )
        for entry in entries:
            if entry is None:
                continue
            changed = entry.waits_for_app != waiting or (not waiting and bool(entry.calls or entry.calls_response))
            entry.waits_for_app = waiting
            if not waiting:
                entry.calls, entry.calls_response = {}, None
            if changed:
                entry.revision += 1

    def answered(
        self,
        delegation_id: str,
        *,
        attribution: Attribution | None = None,
        item_id: str | None = None,
    ) -> None:
        """Count a result of the delegation that waits to be said."""
        entry = self._entry(delegation_id)
        if item_id is not None and (
            (delegation_id, item_id) in self._ready_items or (delegation_id, item_id) in self._settled_items
        ):
            return
        branch = self._branch(delegation_id, attribution)
        if entry is not None:
            entry.ready += 1
            if branch is None:
                entry.news = False
                entry.revision += 1
            if item_id is not None:
                task_ref = attribution.task_ref if attribution is not None else None
                source = self._fact_entry(delegation_id, attribution) or entry
                refs = (
                    self._request_refs(source) if isinstance(source, BranchWork) and source.id == delegation_id else ()
                )
                confirmed = self._confirmed_requests.get(delegation_id)
                if not refs and (confirmed is None or confirmed in entry.parts):
                    refs = (delegation_id,)
                if entry.id == delegation_id:
                    parts = entry.parts
                elif (placeholder := entry.placeholders.get(delegation_id)) is not None:
                    parts = tuple(part for part in entry.parts if part[0] == placeholder)
                elif confirmed is not None:
                    parts = (confirmed,)
                else:
                    parts = ()
                self._ready_items[delegation_id, item_id] = PendingResult(
                    entry,
                    branch,
                    task_ref,
                    refs,
                    parts,
                    self._task_labels(delegation_id).get(task_ref) if task_ref is not None else None,
                )
        if branch is not None:
            branch.ready += 1
            if attribution is None or branch.owner_revision == attribution.binding_revision:
                if attribution is not None and attribution.task_ref is not None:
                    branch.task_progress.pop(attribution.task_ref, None)
                else:
                    branch.news = False
                branch.revision += 1
        self.on_answer()

    def said(
        self,
        delegation_id: str,
        *,
        attribution: Attribution | None = None,
        item_id: str | None = None,
    ) -> None:
        """Count a result as heard or dropped; an ended delegation leaves once none waits."""
        settled = False
        if item_id is not None:
            counted = self._ready_items.pop((delegation_id, item_id), None)
            if counted is None:
                if (delegation_id, item_id) in self._settled_items or attribution is not None:
                    return
                entry, branch = self._entry(delegation_id), self._branch(delegation_id)
            else:
                entry, branch = counted.parent, counted.branch
                settled = True
            self._settled_items.add((delegation_id, item_id))
        else:
            entry, branch = self._entry(delegation_id), self._branch(delegation_id, attribution)
        if entry is not None:
            settled = settled or entry.ready > 0
            entry.ready = max(0, entry.ready - 1)
            self._leave_if_done(entry)
        if branch is not None:
            settled = settled or branch.ready > 0
            branch.ready = max(0, branch.ready - 1)
        if settled:
            self.on_settled()

    def _entry(self, delegation_id: str) -> OpenWork | None:
        """Return the delegation's entry, or the entry of the delegation that carries its work."""
        entry = self.entries.get(delegation_id)
        if entry is None:
            entry = next((each for each in self.entries.values() if delegation_id in each.carries), None)
        return entry

    def carrier(self, delegation_id: str) -> OpenWork | None:
        """Resolve one exact current carrier; ambiguous ancestry never selects an arbitrary job."""
        matching = [
            entry for entry in self.entries.values() if entry.id == delegation_id or delegation_id in entry.carries
        ]
        return matching[0] if len(matching) == 1 else None

    def ended(self, delegation_id: str) -> None:
        """Mark the delegation ended: it leaves once nothing of it waits to be heard."""
        entry = self.entries.get(delegation_id)
        if entry is not None:
            entry.ended = True
            self._leave_if_done(entry)
        for branch in self.branches.values():
            if branch.id == delegation_id:
                self.branch_ended(branch.branch_ref)

    def retire(self, delegation_id: str) -> None:
        """Retire logical ownership while retaining the parent for its still-draining published frame."""
        entry = self.entries.get(delegation_id)
        retired = [entry, *(branch for branch in self.branches.values() if branch.id == delegation_id)]
        for entry in retired:
            if entry is not None and not entry.retired:
                entry.retired, entry.news = True, False
                if isinstance(entry, BranchWork):
                    entry.task_progress.clear()
                entry.revision += 1

    def hand_over(self, delegation_id: str, taker: str) -> str | None:
        """Move the delegation's words, clocks, line count and waiting results to ``taker``, which carries its work."""
        entry, carrier = self.entries.get(delegation_id), self.carrier(taker)
        if carrier is None:
            return None
        if entry is None:
            return carrier.id if self.carrier(delegation_id) is carrier else None
        if entry is carrier or {entry.id, *entry.carries}.intersection((carrier.id, *carrier.carries)):
            return None
        self.entries.pop(delegation_id)
        carrier.parts = tuple(sorted(entry.parts + carrier.parts))
        carrier.request = " / ".join(words for _, words in carrier.parts)
        carrier.created_at = min(carrier.created_at, entry.created_at)
        starts = [start for start in (carrier.started_at, entry.started_at) if start is not None]
        carrier.started_at = min(starts) if starts else None
        carrier.progress_offers += entry.progress_offers
        scoped_ready = sum(
            1 for result in self._ready_items.values() if result.parent is entry and result.branch is not None
        )
        carrier.ready += max(0, entry.ready - scoped_ready)
        for result in self._ready_items.values():
            if result.parent is entry and result.branch is None:
                result.parent = carrier
        carrier.carries += (entry.id, *entry.carries)
        carrier.placeholders.update(entry.placeholders)
        carrier.revision += 1
        for branch in self.branches.values():
            if branch.id == carrier.id:
                branch.request, branch.parts, branch.request_known = carrier.request, carrier.parts, True
        self.observe("worknote.joined", delegation_id=delegation_id, taker=carrier.id)
        return carrier.id

    def _leave_if_done(self, entry: OpenWork) -> None:
        if entry.ended and entry.ready == 0 and self.entries.get(entry.id) is entry:
            self.entries.pop(entry.id, None)
            if entry.id not in self._scoped:
                closed = {entry.id, *entry.carries}
                self._settled_items = {key for key in self._settled_items if key[0] not in closed}

    def open(self) -> list[OpenWork]:
        """Return the delegations still open, oldest first."""
        opened = []
        for parent in self.entries.values():
            if parent.retired and not parent.ready:
                continue
            branches = [entry for entry in self.branches.values() if entry.id == parent.id]
            if branches:
                if any(
                    delegation_id == parent.id and all(result.branch is not current for current in branches)
                    for (delegation_id, _), result in self._ready_items.items()
                ):
                    opened.append(parent)
                opened.extend(
                    entry for entry in branches if not (entry.ended or entry.retired) or self._published_ready(entry)
                )
            elif parent.id not in self._scoped or parent.ready:
                opened.append(parent)
        return opened

    def answer_ready(self) -> bool:
        """Return whether an answer of an open delegation waits to be heard."""
        return any(entry.ready for entry in self.entries.values()) or any(
            entry.ready for entry in self.branches.values()
        )

    def routing_revision(self) -> tuple[tuple[str, str | None, int, tuple[TaskFact, ...]], ...]:
        """Capture work changes relevant to routing without using elapsed wall time."""
        return tuple(
            (entry.id, entry.branch_ref if isinstance(entry, BranchWork) else None, entry.revision, self._tasks(entry))
            for entry in self.open()
        )

    def pending_publications(self) -> frozenset[tuple[str, str]]:
        """Return only the original transport/item identities of results that still await settlement."""
        return frozenset(self._ready_items)

    def pending_request_refs(self) -> set[str]:
        """Identify confirmed requests assigned to a branch with no result ready to speak."""
        waiting, mixed = set(), set()
        for entry in self.branches.values():
            sources = self._request_refs(entry)
            tasks = self._tasks(entry)
            if (
                entry.request_known
                and not (entry.ready or entry.ended or entry.retired)
                and tasks
                and all(task.state not in {"answered", "failed", "cancelled", "stop_unconfirmed"} for task in tasks)
            ):
                waiting.update(sources)
            else:
                mixed.update(sources)
        return waiting - mixed

    def _request_refs(self, entry: OpenWork) -> tuple[str, ...]:
        sources = None
        if isinstance(entry, BranchWork) and self._ownership is not None:
            sources = self._ownership.request_sources.get(entry.branch_ref)
        return tuple(
            sorted(
                self._confirmed_requests.keys() & (sources if sources is not None else {entry.id}),
                key=self._confirmed_requests.__getitem__,
            )
        )

    def sources_with_other_tasks(self, results: tuple[Attribution | None, ...]) -> set[str]:
        """Identify caller requests that also cover a task outside the Writer's batch."""
        ownership = self._ownership
        if ownership is None or any(not self.result_task_label(result) for result in results):
            return set()
        selected = {(result.branch_ref, result.task_ref) for result in results if result is not None}
        shared = {
            source
            for branch, sources in ownership.request_sources.items()
            if any((branch, task.task_ref) not in selected for task in ownership.tasks_for(branch))
            for source in sources
        }
        direct = set()
        for branch, _ in selected:
            sources = ownership.request_sources.get(branch, ())
            if len(sources) == 1 and not ownership.bindings[branch].predecessors:
                direct.update(sources)
        return direct & shared & self._confirmed_requests.keys()

    def pending_for_reply(
        self,
        selected: frozenset[tuple[str, str]],
        *,
        recorded_requests: Mapping[str, str] | None = None,
        projected_requests: Mapping[str, str] | None = None,
    ) -> str:
        """Describe work outside this reply using current execution and publication facts."""
        recorded_requests = recorded_requests or {}
        projected_requests = projected_requests or {}

        def deferred_row(result: PendingResult, current_task: str = "") -> str:
            source_labels = dict.fromkeys(
                label
                for ref in result.request_refs
                if (label := projected_requests.get(ref) or recorded_requests.get(ref))
            )
            request = " / ".join(source_labels)
            if not request and not current_task:
                request = shorten(result.request) or self.prompts.typed_request_label
            label = " — ".join(filter(None, (request, result.task_label or current_task)))
            return f"- {label} — result for a later reply"

        published = set()
        deferred: dict[tuple[int, str, str | None], list[PendingResult]] = defaultdict(list)
        for identity, result in self._ready_items.items():
            scope = (id(result.branch or result.parent), identity[0], result.task_ref)
            published.add(scope)
            if identity not in selected:
                deferred[scope].append(result)
        rows = []
        for entry in self.open():
            request_ref = sha256(entry.request.encode()).hexdigest() if entry.reserved else entry.id
            projected = " / ".join(
                projected_requests[source]
                for source in self._request_refs(entry) or (request_ref,)
                if source in projected_requests
            )
            tasks = self._tasks(entry)
            if tasks:
                labels = self._task_labels(entry.id)
                for task in tasks:
                    scope = (id(entry), entry.id, task.task_ref)
                    label = labels.get(task.task_ref) or self._work_label(task.brief, len(rows) + 1)
                    if scope in deferred:
                        rows.extend(deferred_row(result, label) for result in deferred.pop(scope))
                        continue
                    elif scope in published or task.state in {"answered", "failed", "cancelled"}:
                        continue
                    else:
                        state = self._task_state(task)
                    if projected:
                        label = f"{projected} — {label}"
                    rows.append(f"- {label} — {state}")
            scope = (id(entry), entry.id, None)
            recorded = projected or recorded_requests.get(request_ref)
            if scope in deferred:
                rows.extend(deferred_row(result) for result in deferred.pop(scope))
                continue
            elif (
                tasks
                or scope in published
                or entry.ready
                or entry.ended
                or entry.retired
                or (entry.reserved and not recorded)
            ):
                continue
            else:
                state = "waiting for application input" if entry.waits_for_app else "awaiting its own result"
            label = recorded or shorten(entry.request) or self.prompts.typed_request_label
            rows.append(f"- {label} — {state}")
        rows.extend(deferred_row(result) for results in deferred.values() for result in results)
        return "\n".join(dict.fromkeys(rows))

    def newer_requests(self, delegation_ids: tuple[str, ...], work_refs: tuple[str, ...] = ()) -> tuple[dict, ...]:
        """Supply exact known relationships; later chronology never asserts semantic supersession."""
        rows = []
        for entry in self.open():
            branch = entry.branch_ref if isinstance(entry, BranchWork) else None
            if branch in work_refs:
                relation = "same_branch"
            elif branch is None and entry.id in delegation_ids:
                relation = "same_source"
            else:
                relation = "other_open_source_relevance_unknown"
            if entry.request and (not isinstance(entry, BranchWork) or entry.request_known):
                rows.append(
                    {
                        "delegation_id": entry.id,
                        "branch_ref": branch,
                        "relationship": relation,
                        "caller_requests": [words for _, words in entry.parts] or [entry.request],
                    }
                )
        return tuple(rows)

    def quiet_candidates(self, max_lines: int) -> tuple[OpenWork, ...]:
        """Return every quiet job with fresh backend evidence and room under its own cap."""
        return tuple(
            entry
            for entry in self.open()
            if self._quiet(entry)
            and entry.progress_offers < max_lines
            and (self._branch_news(entry) or any(note.news for note in self._active_task_progress(entry).values()))
        )

    def prepare_progress(
        self, delegation_ids: tuple[str | ProgressKey, ...], max_offers: int
    ) -> tuple[tuple[ProgressSource, ...], str]:
        """Freeze evidence for a batch, without presenting caller requests as progress facts."""
        sources, groups = [], []
        texts = self.prompts.work_texts
        for delegation_id in dict.fromkeys(delegation_ids):
            entry = (
                self.branches.get(delegation_id.branch_ref)
                if isinstance(delegation_id, ProgressKey)
                else self._fact_entry(delegation_id)
            )
            if isinstance(delegation_id, ProgressKey) and entry is not None and entry.id != delegation_id.delegation_id:
                continue
            if entry is None or not self._quiet(entry) or entry.progress_offers >= max_offers:
                continue
            facts = {task.task_ref: task for task in self._tasks(entry)}
            scoped = {ref: note for ref, note in self._active_task_progress(entry, facts).items() if note.news}
            include_branch = self._branch_news(entry)
            if not include_branch and not scoped:
                continue
            source = ProgressSource(
                entry,
                entry.revision,
                delegation_id=entry.id,
                branch_ref=entry.branch_ref if isinstance(entry, BranchWork) else None,
                owner_revision=entry.owner_revision if isinstance(entry, BranchWork) else 0,
                task_refs=tuple(scoped),
                includes_branch=include_branch,
            )
            sources.append(source)
            rendered = []
            if include_branch:
                rendered.append((self._state(entry), entry.progress))
            labels = self._task_labels(entry.id)
            for ref, note in scoped.items():
                state = self._task_state(facts[ref]) if ref in facts else self._state(entry)
                label = labels.get(ref)
                rendered.append((f"{label}: {state}" if label else state, note.text))
            rows = []
            for number, (state, progress) in enumerate(rendered, 1):
                update = texts.update.format(progress=progress) if progress else ""
                rows.append(texts.progress_item.format(number=number, state=state, update=update))
            groups.append("\n".join(rows))
        items = (
            "\n\n".join(f"{texts.work_item.format(number=number)}\n{group}" for number, group in enumerate(groups, 1))
            if len(groups) > 1
            else "".join(groups)
        )
        return tuple(sources), items

    @staticmethod
    def progress_offered(sources: tuple[ProgressSource, ...]) -> None:
        """Charge only the jobs in a progress request admitted for wording."""
        for source in sources:
            source.entry.progress_offers += 1

    def progress_current(self, sources: tuple[ProgressSource, ...]) -> bool:
        """Whether all offered jobs still have exactly the evidence and ownership the writer read."""
        for source in sources:
            entry = source.entry
            current = (
                self.branches.get(source.branch_ref) if source.branch_ref is not None else self.entries.get(source.id)
            )
            if current is not entry or entry.id != source.id or entry.revision != source.revision:
                return False
            if isinstance(entry, BranchWork) and entry.owner_revision != source.owner_revision:
                return False
            if not self._quiet(entry) or source.includes_branch and not self._branch_news(entry):
                return False
            active = self._active_task_progress(entry)
            if any(ref not in active or not active[ref].news for ref in source.task_refs):
                return False
        return True

    def progress_worded(self, sources: tuple[ProgressSource, ...]) -> None:
        """Consume only the revisions actually worded, preserving any newer backend note."""
        for source in sources:
            if self.progress_current((source,)):
                if source.includes_branch:
                    source.entry.news = False
                if isinstance(source.entry, BranchWork):
                    for ref in source.task_refs:
                        source.entry.task_progress[ref].news = False

    @staticmethod
    def _quiet(entry: OpenWork) -> bool:
        return not (entry.reserved or entry.ready or entry.ended or entry.retired or entry.waits_for_app)

    def _tasks(self, entry: OpenWork) -> tuple[TaskFact, ...]:
        return self._ownership.tasks_for(entry.branch_ref) if isinstance(entry, BranchWork) and self._ownership else ()

    def _active_task_progress(
        self, entry: OpenWork, facts: dict[str, TaskFact] | None = None
    ) -> dict[str, TaskProgress]:
        if not isinstance(entry, BranchWork) or entry.ended or entry.retired:
            return {}
        if facts is None:
            facts = {task.task_ref: task for task in self._tasks(entry)}
        return {
            ref: note
            for ref, note in entry.task_progress.items()
            if not facts or ref in facts and facts[ref].state in PROGRESS_STATES
        }

    def _branch_news(self, entry: OpenWork) -> bool:
        tasks = self._tasks(entry)
        return entry.news and (not tasks or any(task.state in PROGRESS_STATES for task in tasks))

    def _state(self, entry: OpenWork) -> str:
        texts = self.prompts.work_texts
        if entry.state != WorkState.RUNNING:
            return texts.waiting
        seconds = round(self.clock() - (entry.started_at or self.clock()))
        return texts.running.format(seconds=seconds) + self._calls_text(entry)

    @staticmethod
    def _task_state(task: TaskFact) -> str:
        return TASK_STATUS_TEXT.get(task.state, humanize(task.state))

    def line(self) -> str:
        """Group current task states and results awaiting presentation under the related request."""
        groups: dict[str, list[OpenWork]] = {}
        for entry in self.open():
            groups.setdefault(entry.id, []).append(entry)
        if groups:
            items = "\n\n".join(self._request_group(self.entries[key], entries) for key, entries in groups.items())
            return self.prompts.work_in_progress.format(items=items)
        return self.prompts.no_work_in_progress if self.tracks else ""

    def _request_group(self, parent: OpenWork, entries: list[OpenWork]) -> str:
        texts = self.prompts.work_texts
        request = " / ".join(shorten(words) for _, words in parent.parts) or shorten(parent.request)
        statuses, ready, branch_updates = [], [], []
        labels = self._task_labels(parent.id)
        number = 0
        for entry in entries:
            branch = entry if isinstance(entry, BranchWork) else None
            tasks = self._tasks(entry)
            scoped = self._active_task_progress(entry, {task.task_ref: task for task in tasks})
            pending = self._published_ready(entry)
            task_refs = [
                result.task_ref
                for (delegation_id, _), result in self._ready_items.items()
                if branch is not None and result.branch is branch and delegation_id == entry.id
            ]
            named_results = 0
            for task in tasks:
                number += 1
                label = labels.get(task.task_ref) or self._work_label(task.brief, number)
                state = self._task_state(task)
                note = scoped.get(task.task_ref)
                extra = note.text if note is not None else None
                if len(tasks) == 1 and task.state in PROGRESS_STATES and not extra and self._quiet(entry):
                    extra = entry.progress
                progress = texts.update.format(progress=extra) if extra else ""
                statuses.append(self._work_row(label, state, number, progress))
                if task.task_ref in task_refs:
                    named_results += task_refs.count(task.task_ref)
                    ready.append(self._work_row(label, self.prompts.answer_ready_label, number))
            if not tasks or pending > named_results:
                number += 1
                source = (
                    branch.request
                    if branch is not None and branch.request_known and branch.request != parent.request
                    else ""
                )
                label = self._work_label(source, number)
                if not tasks and not (entry.ended or entry.retired):
                    progress = texts.update.format(progress=entry.progress) if entry.progress and not pending else ""
                    progress += "".join(texts.update.format(progress=note.text) for note in scoped.values())
                    statuses.append(self._work_row(label, self._state(entry), number, progress))
                if pending > named_results:
                    ready.append(self._work_row(label, self.prompts.answer_ready_label, number))
            if len(tasks) > 1 and entry.progress and any(task.state in PROGRESS_STATES for task in tasks):
                branch_updates.append(entry.progress)
        sections = [texts.request_group.format(request=request or self.prompts.typed_request_label)]
        for label, rows in (
            (texts.task_status, statuses),
            ("Request progress", branch_updates),
            (texts.ready_results, ready),
        ):
            if rows:
                sections.extend((label, *rows))
        return "\n".join(sections)

    def _work_label(self, brief: str | None, number: int) -> str:
        return self._brief(brief) or self.prompts.work_texts.work_item.format(number=number)

    @staticmethod
    def _brief(brief: str | None) -> str:
        return shorten(" ".join((brief or "").split()))

    def _task_labels(self, delegation_id: str) -> dict[str, str]:
        """Use one label for a task's status, progress and ready result within a request."""
        parent = self.entries.get(delegation_id)
        if parent is None:
            return {}
        counts = Counter(parent.task_names.values())
        return {
            ref: f"Task {number} · {brief}" if counts[brief] > 1 else brief
            for number, (ref, brief) in enumerate(parent.task_names.items(), 1)
            if brief
        }

    def _work_row(self, label: str, state: str, number: int, update: str = "") -> str:
        return self.prompts.work_texts.item.format(number=number, state=state, request=label, update=update)

    def result_task_label(self, attribution: Attribution | None) -> str | None:
        """Return a known task's label for a current Writer result."""
        if attribution is None or attribution.task_ref is None:
            return None
        branch = self.branches.get(attribution.branch_ref)
        if (
            branch is None
            or branch.owner_revision != attribution.binding_revision
            or not any(task.task_ref == attribution.task_ref for task in self._tasks(branch))
        ):
            return None
        return self._task_labels(branch.id).get(attribution.task_ref)

    def result_request(self, delegation_id: str, attribution: Attribution | None) -> str:
        """Return caller words with a confirmed connection to the current result."""
        if attribution is not None:
            branch = self._branch(delegation_id, attribution)
            if branch is None or not branch.request_known or branch.owner_revision != attribution.binding_revision:
                return ""
            return branch.request
        if part := self._confirmed_requests.get(delegation_id):
            return part[1]
        return ""

    def remember_request_turns(self, source: str, turns: tuple[tuple[int, str], ...]) -> None:
        """Keep the caller turn boundaries of an accepted handoff with its request identity."""
        if turns:
            self._request_turns[source] = turns

    def first_request_sequence(self, source: str) -> int | None:
        """Return the earliest retained caller turn of a request, even after transcript compaction."""
        return min((sequence for sequence, _ in self._request_turns.get(source, ())), default=None)

    def request_turns(self) -> dict[int, tuple[str, tuple[tuple[int, str], ...]]]:
        """Link each confirmed request part to its original caller turns, if retained."""
        return {
            order: (source, self._request_turns.get(source, ()))
            for source, (order, _) in self._confirmed_requests.items()
        }

    def result_request_part(self, delegation_id: str, attribution: Attribution | None) -> tuple[int, str] | None:
        """Return one confirmed input for the ready result, without restoring a work's whole chain."""
        direct = self._confirmed_requests.get(delegation_id)
        if attribution is None:
            return direct
        branch = self._branch(delegation_id, attribution)
        if branch is None or not branch.request_known or branch.owner_revision != attribution.binding_revision:
            return None
        if direct is not None and direct in branch.parts:
            return direct
        return branch.parts[0] if len(branch.parts) == 1 else None

    def completed_result_source(self, attribution: Attribution) -> str | None:
        """Identify the source of one fully assigned and answered branch."""
        ownership = self._ownership
        if ownership is None:
            return None
        branch = attribution.branch_ref
        binding = ownership.bindings.get(branch)
        if binding is None or binding.revision != attribution.binding_revision:
            return None
        tasks = ownership.tasks_for(branch)
        if len(tasks) != 1 or tasks[0].state != "answered" or tasks[0].task_ref != attribution.task_ref:
            return None
        sources = ownership.request_sources.get(branch, ())
        if len(sources) != 1:
            return None
        source = next(iter(sources))
        if source not in self._confirmed_requests or any(
            ref != branch and source in shared for ref, shared in ownership.request_sources.items()
        ):
            return None
        return source

    def _published_ready(self, entry: OpenWork) -> int:
        """Count pending results in their original request group, with one row for each scope."""
        if not isinstance(entry, BranchWork):
            grouped_by_branch = sum(
                1
                for result in self._ready_items.values()
                if result.parent is entry and result.branch is not None and result.branch.id == entry.id
            )
            return max(0, entry.ready - grouped_by_branch)
        foreign = sum(
            1
            for (delegation_id, _), result in self._ready_items.items()
            if result.branch is entry and delegation_id != entry.id
        )
        return max(0, entry.ready - foreign)

    def _calls_text(self, entry: OpenWork) -> str:
        """Return the entry's calls in the set's words: the ended ones with their status, then the running ones."""
        texts = self.prompts.work_texts
        named = [(humanize(call.name), call.status) for call in entry.calls.values() if humanize(call.name)]
        ended = [texts.ended_call.format(name=name, status=status) for name, status in named if status is not None]
        running = [name for name, status in named if status is None]
        text = texts.ended.format(steps=", ".join(ended)) if ended else ""
        return text + (texts.steps.format(steps=", ".join(running)) if running else "")
