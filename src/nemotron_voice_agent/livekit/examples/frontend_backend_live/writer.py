# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writer context for LiveKit result delivery."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from nemotron_voice_agent.core.fbl_delegations import ReadyResult
from nemotron_voice_agent.core.fbl_ownership import WorkOwnership
from nemotron_voice_agent.core.fbl_requests import (
    Layout,
    missing_caller_request,
    projected_caller_requests,
    routing_question_context,
)
from nemotron_voice_agent.core.fbl_schedule import (
    RelayScope,
    continuation_predecessors,
    earlier_results,
    relay_scope,
    writer_related_sources,
)
from nemotron_voice_agent.core.fbl_worknote import WorkNote
from nemotron_voice_agent.core.work_provenance import Attribution


@dataclass(frozen=True, eq=False)
class UnfinishedWording:
    """The unplayed part of a draft shared by its original results."""

    text: str
    result_count: int


@dataclass(frozen=True)
class Result:
    """One speech publication, with its original identity and any interrupted wording."""

    delegation: str
    item: str
    text: str
    attribution: Attribution | None = None
    unfinished: bool = False
    answer: bool = True
    resume_after: str | None = None
    routing_question: bool = False
    source_outcome: bool = False
    unfinished_group: UnfinishedWording | None = None

    @property
    def worded(self) -> bool:
        """Whether the Writer supplies the speech for this result."""
        return self.answer and not (self.attribution is not None and self.attribution.verbatim)

    @property
    def ready_result(self) -> ReadyResult:
        """Return this publication in the shared delegation representation."""
        return ReadyResult(
            self.delegation,
            self.item,
            self.text,
            attribution=self.attribution,
            routing_question=self.routing_question,
            source_outcome=self.source_outcome,
        )

    def evidence(self) -> dict:
        """Identify the backend publication without exposing it as spoken text."""
        result = {"delegation_id": self.delegation, "item_id": self.item}
        if self.attribution is not None:
            result["branch_ref"] = self.attribution.branch_ref
            if self.attribution.task_ref is not None:
                result["task_ref"] = self.attribution.task_ref
        return result


def unfinished_wording(items: Sequence[Result]) -> dict[Result, str]:
    """Use a blended draft only while all its results are included together."""
    counts = Counter(item.unfinished_group for item in items if item.unfinished_group is not None)
    groups = {group for group, count in counts.items() if count == group.result_count}
    shown = set()
    wording = {}
    for item in items:
        if (group := item.unfinished_group) is not None:
            if group in groups:
                wording[item] = group.text if group not in shown else ""
                shown.add(group)
        elif item.unfinished:
            wording[item] = item.text
    return wording


class WriterContext:
    """Render Writer requests with the session's caller and work records."""

    def __init__(self, layout: Layout, worknote: WorkNote, ownership: WorkOwnership):
        """Use the same prompt layout and work records as the frontend."""
        self._layout = layout
        self._worknote = worknote
        self._ownership = ownership

    def messages(
        self,
        batch: Sequence[Result],
        earlier: Sequence[Result],
        history: list[dict],
        notes: Sequence[str] = (),
        *,
        application: str,
    ) -> list[dict]:
        """Supply the shared Writer layout with native history and scoped backend results."""
        prompts = self._layout.prompts
        first = batch[0]
        scope = relay_scope(first.ready_result, prompts)
        question = scope is RelayScope.ROUTING_QUESTION
        outcome = scope is RelayScope.SOURCE_OUTCOME
        focused = scope is RelayScope.WORK
        parts = self._worknote.request_turns()
        sources = {sequence: source for source, turns in parts.values() for sequence, _ in turns}
        caller = [
            (sources.get(row["sequence"]), row["sequence"], row["content"]) for row in history if row["role"] == "user"
        ]
        related = ""
        pending = ""
        if question:
            related = routing_question_context(
                caller,
                tuple(dict.fromkeys(item.delegation for item in batch if item.delegation)),
                lambda source: self._worknote.result_request(source, None),
                self._worknote.first_request_sequence,
            )
            history = []

        shared = (
            self._worknote.sources_with_other_tasks(tuple(item.attribution for item in batch)) if focused else set()
        )
        if not (question or outcome):
            ready_sources = writer_related_sources((item.ready_result for item in (*batch, *earlier)), self._ownership)
            waiting = self._worknote.pending_request_refs() - ready_sources if ready_sources else set()
            projected: list[tuple[str, str]] = []
            recorded = {}
            newest = caller[-1][0] if caller else None
            for source, _, words in caller:
                if source is not None and source in waiting:
                    projected.append((source, words))
                elif source:
                    recorded[source] = "Latest caller request" if source == newest else "Earlier caller request"
            pending = self._worknote.pending_for_reply(
                frozenset((item.delegation, item.item) for item in (*batch, *earlier)),
                recorded_requests=recorded,
                projected_requests=projected_caller_requests(projected, newest),
            )
            excluded = waiting | {source for source, turns in parts.values() if source in shared and len(turns) == 1}
            history = [row for row in history if sources.get(row["sequence"]) not in excluded]

        shown_turns = {row["sequence"] for row in history}
        shown_requests = set()

        def result_text(item: Result) -> str:
            wording = missing_caller_request(
                self._worknote.result_request_part(item.delegation, item.attribution) if not question else None,
                parts,
                shown_requests=shown_requests,
                shown_turns=shown_turns,
                shared_sources=shared,
            )
            return self._layout.result(
                item.text,
                task=self._worknote.result_task_label(item.attribution),
                requests=(wording,) if wording else (),
                source_outcome=item.source_outcome,
            )

        replaced = self.earlier_ready((*batch, *earlier), current=batch)
        wording = unfinished_wording(
            [item for item in (*batch, *earlier) if item not in replaced or item.unfinished_group is None]
        )
        ready = "\n\n".join(result_text(item) for item in batch if item not in replaced and item not in wording)
        old = "\n\n".join(
            result_text(item)
            for item in (*batch, *earlier)
            if (item in batch and item in replaced) or (item in earlier and item not in wording)
        )
        unfinished = "\n\n".join(filter(None, wording.values()))
        note = self._layout.note(None, related, pending=pending, earlier=old or None)
        if notes:
            application_notes = "\n".join((prompts.runtime_label, *notes))
            note = "\n\n".join(part for part in (application_notes, note) if part)
        single = len(batch) == 1 and not unfinished
        request = self._layout.relay(
            application,
            ready,
            note,
            interrupted=unfinished,
            has_pending=bool(pending),
            routing_question=question,
            source_outcome=outcome,
            single_task=single and focused and bool(self._worknote.result_task_label(first.attribution)),
            single_answer=single and first.answer,
        )
        return request.messages(history)

    def earlier_ready(self, batch: Sequence[Result], *, current: Sequence[Result] | None = None) -> set[Result]:
        """Identify ready answers superseded by results from related work."""
        ownership = self._ownership
        candidates = {item.ready_result: item for item in batch if item.answer}
        newer = (item for item in (batch if current is None else current) if item.answer and not item.unfinished)
        earlier = earlier_results(
            candidates,
            ownership=ownership,
            worknote=self._worknote,
            predecessors=continuation_predecessors(ownership),
            current={item.ready_result for item in newer},
        )
        return {candidates[result] for result in earlier}

    def earlier_for(self, batch: Sequence[Result], earlier: Sequence[Result]) -> list[Result]:
        """Keep earlier results that provide context for the current batch."""
        if not earlier:
            return []
        sources = {item.delegation for item in batch if item.answer and not item.unfinished}
        replaced = self.earlier_ready((*batch, *earlier), current=batch)
        can_blend = (
            bool(batch)
            and relay_scope(batch[0].ready_result, self._layout.prompts) in (RelayScope.CONVERSATION, RelayScope.WORK)
            and all(item.worded and not (item.attribution and item.attribution.individual_playback) for item in batch)
        )
        context = [
            item
            for item in earlier
            if item in replaced or (item.resume_after in sources and (item.unfinished_group is None or can_blend))
        ]
        wording = unfinished_wording([item for item in (*batch, *context) if item not in replaced])
        return [item for item in context if item in replaced or item.unfinished_group is None or item in wording]
