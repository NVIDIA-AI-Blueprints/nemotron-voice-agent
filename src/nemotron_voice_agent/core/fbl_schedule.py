# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select ready FBL results independently of the voice framework's turn and playback events."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from enum import Enum, auto
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nemotron_voice_agent.core.fbl_delegations import ReadyResult
    from nemotron_voice_agent.core.fbl_ownership import WorkOwnership
    from nemotron_voice_agent.core.fbl_prompts import PromptSet
    from nemotron_voice_agent.core.fbl_worknote import WorkNote


class RelayScope(Enum):
    """Which caller context a result needs for wording."""

    CONVERSATION = auto()
    WORK = auto()
    ROUTING_QUESTION = auto()
    SOURCE_OUTCOME = auto()


def relay_scope(result: ReadyResult, prompts: PromptSet) -> RelayScope:
    """Use the result's declared scope, with its configured wording policy."""
    if result.routing_question and prompts.routing_question:
        return RelayScope.ROUTING_QUESTION
    if result.source_outcome and prompts.source_outcome:
        return RelayScope.SOURCE_OUTCOME
    if result.attribution is not None and result.attribution.focused:
        return RelayScope.WORK
    return RelayScope.CONVERSATION


def ready_batch[T](
    items: Iterable[T],
    *,
    blocked: Callable[[T], bool],
    individual: Callable[[T], bool],
    scope: Callable[[T], RelayScope | None],
) -> tuple[T, ...]:
    """Take the first eligible group without crossing held or individually played results."""
    batch = []
    group_scope = None
    for item in items:
        if blocked(item):
            if batch:
                break
            continue
        if individual(item):
            return tuple(batch) or (item,)
        if (item_scope := scope(item)) is not None:
            if group_scope is not None and group_scope != item_scope:
                break
            group_scope = item_scope
        batch.append(item)
    return tuple(batch)


def ready_source_outcome[T](
    items: Iterable[T],
    latest_request: str | None,
    *,
    result_of: Callable[[T], ReadyResult | None],
    blocked: Callable[[T], bool],
) -> T | None:
    """Find the latest accepted caller request's ready outcome before ordinary results."""
    if latest_request is not None:
        for item in items:
            result = result_of(item)
            if result and result.source_outcome and result.delegation_id == latest_request and not blocked(item):
                return item
    return None


def continuation_predecessors(ownership: WorkOwnership) -> dict[str, tuple[set[str], set[str]]]:
    """Read the earlier branches and publications behind each continuation."""
    predecessors: dict[str, tuple[set[str], set[str]]] = {}
    for binding in ownership.continuations():
        branches, publications = set(binding.predecessors), set(binding.predecessor_items)
        for predecessor in binding.predecessors:
            if predecessor in predecessors:
                parents, results = predecessors[predecessor]
                branches.update(parents)
                publications.update(results)
        predecessors[binding.branch_ref] = branches, publications
    return predecessors


def writer_related_sources(results: Iterable[ReadyResult], ownership: WorkOwnership) -> set[str]:
    """Find the accepted requests for the ready work and its known continuation chain."""
    results = tuple(results)
    branches = {item.attribution.branch_ref for item in results if item.attribution is not None}
    if any(not ownership.request_sources.get(branch) for branch in branches):
        return set()
    continuations = ownership.continuations()
    for binding in reversed(continuations):
        if binding.branch_ref in branches:
            branches.update(binding.predecessors)
    for binding in continuations:
        if branches.intersection(binding.predecessors):
            branches.add(binding.branch_ref)
    sources = {result.delegation_id for result in results if result.delegation_id}
    for branch in branches:
        sources.update(ownership.request_sources.get(branch, ()))
        if transport := ownership.current_transport(branch):
            sources.add(transport)
    return sources


def earlier_results(
    results: Iterable[ReadyResult],
    *,
    ownership: WorkOwnership,
    worknote: WorkNote,
    predecessors: dict[str, tuple[set[str], set[str]]],
    current: Collection[ReadyResult] | None = None,
) -> set[ReadyResult]:
    """Find earlier wording whose confirmed continuation is in the same Writer request."""
    eligible = tuple(
        (result, attribution)
        for result in results
        if (attribution := result.attribution) is not None
        and not (attribution.individual_playback or result.routing_question or result.source_outcome)
    )
    earlier_branches, earlier_items = set(), set()
    for result, attribution in eligible:
        if current is not None and result not in current:
            continue
        branch = attribution.branch_ref
        source = result.delegation_id
        if (
            branch in predecessors
            and source in ownership.request_sources.get(branch, ())
            and worknote.request_confirmed(source)
        ):
            branches, publications = predecessors[branch]
            earlier_branches.update(branches)
            earlier_items.update(publications)
    return {
        result
        for result, attribution in eligible
        if not result.verbatim
        and (
            result.item_id in earlier_items or (not attribution.focused and attribution.branch_ref in earlier_branches)
        )
    }


def held_for_updates[T](
    items: Iterable[T],
    result_of: Callable[[T], ReadyResult | None],
    *,
    ownership: WorkOwnership,
    worknote: WorkNote,
) -> set[T]:
    """Hold answers whose work is being updated by accepted caller input."""
    pending = {
        ref: binding.revision
        for ref, binding in ownership.bindings.items()
        if (owner := ownership.owners.get(binding.owner_ref)) is not None
        and owner.state.pending
        and ref in owner.state.branches
        and ref not in owner.state.settled
        and any(worknote.request_confirmed(source) for source in ownership.request_sources.get(ref, ()))
    }
    predecessors, publications = set(), set()
    for binding in reversed(ownership.continuations()):
        if binding.branch_ref in predecessors or binding.branch_ref in pending:
            predecessors.update(binding.predecessors)
            publications.update(binding.predecessor_items)
    held = set()
    for item in items:
        if (result := result_of(item)) is None or result.committed:
            continue
        if result.item_id in publications:
            held.add(item)
        elif (attribution := result.attribution) is not None:
            ref = attribution.branch_ref
            if ref in predecessors or attribution.binding_revision < pending.get(ref, 0):
                held.add(item)
        elif (
            (carrier := worknote.carrier(result.delegation_id)) is not None
            and carrier.id != result.delegation_id
            and worknote.request_confirmed(carrier.id)
            and not (carrier.ended or carrier.retired)
        ):
            held.add(item)
    return held
