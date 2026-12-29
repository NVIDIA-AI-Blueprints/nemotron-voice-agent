# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish delegation task updates on the LiveKit room's agent event channel."""

from collections.abc import Callable
from typing import Literal

from nemotron_voice_agent.core.fbl_delegations import Ending, ReadyResult

_ROUTING_STATES = {
    "im.routing.started": ("delegation_ids", "planning"),
    "im.routing.applying": ("delegation_ids", "applying"),
    "im.decision.accepted": ("sources", "waiting_result"),
    "im.routing.unresolved": ("delegation_ids", "failed"),
    "im.routing.capacity_unavailable": ("delegation_ids", "failed"),
}
_END_STATES = {
    Ending.ANSWERED: "done",
    Ending.HANDED_OVER: "handed_over",
    Ending.LATE: "done",
    Ending.FAILED: "failed",
    Ending.CANCELLED: "cancelled",
    Ending.LOST: "failed",
}
_TERMINAL_STATES = frozenset(_END_STATES.values())


class RoomTaskCards:
    """Report one change at a time, using Core's delegation, worker, and publication IDs."""

    def __init__(self, emit: Callable[..., object]):
        """Use the room's existing asynchronous event publisher."""
        self._emit = emit
        self._statuses: dict[str, str] = {}
        self._workers: dict[str, dict[str, tuple[str, str]]] = {}
        self._results: set[tuple[str, str]] = set()

    def observe(self, kind: str, **fields) -> None:
        """Publish only the execution events needed by the task card."""
        if kind == "im.task.state":
            source, worker_id, status = fields["source_delegation_id"], fields["task_id"], fields["state"]
            workers = self._workers.setdefault(source, {})
            previous = workers.get(worker_id)
            label = previous[0] if previous else fields["brief"] or f"Worker {len(workers) + 1}"
            if previous != (label, status):
                workers[worker_id] = (label, status)
                worker = {"id": worker_id, "label": label, "status": status}
                self._emit("task_update", task_id=source, worker=worker)
        elif kind in _ROUTING_STATES:
            key, status = _ROUTING_STATES[kind]
            for source in fields[key]:
                if status != "failed" or source not in self._workers:
                    self._status(source, status)

    def started(self, delegation_id: str, request: str) -> None:
        """Label the card even when the first execution update arrived during handoff."""
        if delegation_id not in self._statuses:
            self._statuses[delegation_id] = "queued"
            self._emit("task_update", task_id=delegation_id, status="queued", request=request)
        elif request:
            self._emit("task_update", task_id=delegation_id, request=request)

    def progress(self, delegation_id: str, line: str) -> None:
        """Update the delegation's current progress."""
        self._emit("task_update", task_id=delegation_id, progress=line)

    def shown(self, delegation_id: str, item: dict) -> None:
        """Display published screen detail independently of playback."""
        self._result(delegation_id, item.get("id", ""), "display", item.get("output"))

    def answered(self, result: ReadyResult) -> None:
        """Publish the ready answer independently of the spoken transcript."""
        self._result(result.delegation_id, result.item_id, "answer", result.speak)

    def ended(self, delegation_id: str, how: Ending) -> None:
        """Settle the card without reopening it on later routing events."""
        self._status(delegation_id, _END_STATES[how])

    def _status(self, delegation_id: str, status: str) -> None:
        current = self._statuses.get(delegation_id)
        if current != status and current not in _TERMINAL_STATES:
            self._statuses[delegation_id] = status
            self._emit("task_update", task_id=delegation_id, status=status)

    def _result(self, delegation_id: str, item_id: str, kind: Literal["display", "answer"], text: object) -> None:
        key = (delegation_id, item_id)
        if item_id and isinstance(text, str) and text.strip() and key not in self._results:
            self._results.add(key)
            self._emit("task_update", task_id=delegation_id, result={"id": item_id, "kind": kind, "text": text})
