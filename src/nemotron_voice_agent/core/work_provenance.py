# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private Core event attribution, separate from model items and public Live events."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Literal

from pydantic import AfterValidator, BeforeValidator, ConfigDict, Field, StrictBool, StrictInt, StrictStr, TypeAdapter

from nemotron_voice_agent.core.delegation_contract import WORK_PROVENANCE_KEY


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("Work-provenance references must be nonempty")
    return value


def _array(value: object) -> object:
    if not isinstance(value, list):
        raise ValueError("Work-provenance collections must be arrays")
    return value


def _object(value: object) -> object:
    if not isinstance(value, dict):
        raise ValueError("Work-provenance rows must be objects")
    return value


class _WireRecord:
    __pydantic_config__ = ConfigDict(extra="forbid")


type _WireRow[T] = Annotated[T, BeforeValidator(_object)]
type _Rows[T] = Annotated[tuple[T, ...], BeforeValidator(_array)]
_Ref = Annotated[StrictStr, AfterValidator(_nonblank)]
_Revision = Annotated[StrictInt, Field(ge=0)]


@dataclass(frozen=True)
class Binding(_WireRecord):
    """An output branch, its current owner revision, and any inherited playback scope."""

    branch_ref: _Ref
    owner_ref: _Ref
    revision: _Revision
    predecessors: _Rows[_Ref] = ()
    predecessor_items: _Rows[_Ref] = ()


@dataclass(frozen=True)
class BranchSources(_WireRecord):
    """The canonical request sources that have joined this Work, independent of its current writer."""

    branch_ref: _Ref
    source_refs: Annotated[_Rows[_Ref], Field(min_length=1)]


@dataclass(frozen=True)
class TaskFact(_WireRecord):
    """The execution state of one task within a currently owned branch."""

    task_ref: _Ref
    branch_ref: _Ref
    brief: StrictStr | None
    state: Literal[
        "queued",
        "running",
        "waiting_client",
        "pausing",
        "paused",
        "stopping",
        "stop_unconfirmed",
        "answered",
        "failed",
        "cancelled",
    ]


@dataclass(frozen=True)
class OwnerState(_WireRecord):
    """Resolved Core facts for presenting a response and its branches."""

    branches: _Rows[_Ref] = ()
    pending: StrictBool = False
    transferred: StrictBool = False
    answered: StrictBool = False
    settled: _Rows[_Ref] = ()
    failed: _Rows[_Ref] = ()
    successors: _Rows[_Ref] = ()


@dataclass(frozen=True)
class Attribution(_WireRecord):
    """The branch and owner that actually published an item, unaffected by later moves."""

    branch_ref: _Ref
    owner_ref: _Ref
    binding_revision: _Revision
    focused: StrictBool = False
    task_ref: _Ref | None = None
    individual_playback: StrictBool = False
    verbatim: StrictBool = False
    committed: StrictBool = False


@dataclass(frozen=True)
class OwnerSettlement(_WireRecord):
    """A logical owner settlement, which does not fabricate an old response terminal."""

    owner_ref: _Ref
    owner_revision: _Revision
    disposition: Literal["answered", "failed", "cancelled", "handed_over"]
    state: _WireRow[OwnerState]


@dataclass(frozen=True)
class Provenance(_WireRecord):
    """Host-only metadata on an existing event envelope, never on an output item."""

    conversation_ref: _Ref
    response_id: _Ref
    owner_ref: _Ref
    owner_revision: _Revision
    bindings: _Rows[_WireRow[Binding]]
    state: _WireRow[OwnerState]
    item_attribution: _WireRow[Attribution] | None = None
    owner_settlements: _Rows[_WireRow[OwnerSettlement]] = ()
    version: StrictInt = 2
    request_sources: _Rows[_WireRow[BranchSources]] = ()
    source_item: StrictBool = False
    routing_question: StrictBool = False
    tasks: _Rows[_WireRow[TaskFact]] | None = None


_PROVENANCE = TypeAdapter(_WireRow[Provenance])
_REQUIRED_WIRE_FIELDS = {"version", "item_attribution", "owner_settlements"}


def _distinct(values) -> None:
    values = tuple(values)
    if len(values) != len(set(values)):
        raise ValueError("Duplicate private work-provenance identity")


def _validate_state(state: OwnerState) -> None:
    for rows in (state.branches, state.settled, state.failed, state.successors):
        _distinct(rows)
    branches, settled = set(state.branches), set(state.settled)
    if not (settled | set(state.failed)) <= branches:
        raise ValueError("Owner outcomes must name branches owned by that response")
    if sum((state.pending, state.transferred, state.answered)) > 1:
        raise ValueError("Conflicting private owner states")
    if state.answered and (not branches or settled != branches or state.failed):
        raise ValueError("An answered owner must have settled every branch successfully")
    if state.transferred and (not branches or not state.successors or settled):
        raise ValueError("A transferred owner must name its successor and transferred branches")


def decode_provenance(event: Mapping[str, object]) -> Provenance | None:
    """Decode the reserved envelope; legacy absence is ``None``, malformed data raises ``ValueError``.

    Conversation/writer authorization and monotonic ownership are consumer state.
    """
    if WORK_PROVENANCE_KEY not in event:
        return None
    raw = event[WORK_PROVENANCE_KEY]
    if not isinstance(raw, dict) or not raw.keys() >= _REQUIRED_WIRE_FIELDS:
        raise ValueError("Missing required private work-provenance fields")
    value = _PROVENANCE.validate_python(raw)
    if value.version != 2:
        raise ValueError("Unsupported private work-provenance version")
    if value.source_item and value.item_attribution is not None:
        raise ValueError("A source-level item cannot also claim a Work branch")
    if value.routing_question and not value.source_item:
        raise ValueError("A routing question must be a source-level item")
    _distinct(binding.branch_ref for binding in value.bindings)
    for binding in value.bindings:
        _distinct(binding.predecessors)
        _distinct(binding.predecessor_items)
    try:
        TopologicalSorter({binding.branch_ref: binding.predecessors for binding in value.bindings}).prepare()
    except CycleError as error:
        raise ValueError("Private work-provenance predecessors contain a cycle") from error
    _validate_state(value.state)
    _distinct(settlement.owner_ref for settlement in value.owner_settlements)
    _distinct(branch.branch_ref for branch in value.request_sources)
    if value.tasks is not None:
        _distinct(task.task_ref for task in value.tasks)
        if not {task.branch_ref for task in value.tasks} <= set(value.state.branches):
            raise ValueError("Task facts must name branches owned by that response")
    for settlement in value.owner_settlements:
        _validate_state(settlement.state)
    for branch in value.request_sources:
        _distinct(branch.source_refs)
    return value


def encode_provenance(value: Provenance) -> dict:
    """Return a validated JSON-safe envelope; it contains no model item or runtime object."""
    try:
        result = json.loads(json.dumps(asdict(value)))
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid private work-provenance value") from error
    if result["request_sources"] == []:
        result.pop("request_sources")
    if result["source_item"] is False:
        result.pop("source_item")
    if result["routing_question"] is False:
        result.pop("routing_question")
    if result["tasks"] is None:
        result.pop("tasks")
    for binding in result["bindings"]:
        for key in ("predecessors", "predecessor_items"):
            if not binding[key]:
                binding.pop(key)
    attribution = result["item_attribution"]
    if attribution is not None:
        if attribution["focused"] is False:
            attribution.pop("focused")
        if attribution["task_ref"] is None:
            attribution.pop("task_ref")
        if attribution["individual_playback"] is False:
            attribution.pop("individual_playback")
        for key in ("verbatim", "committed"):
            if attribution[key] is False:
                attribution.pop(key)
    decode_provenance({WORK_PROVENANCE_KEY: result})
    return result
