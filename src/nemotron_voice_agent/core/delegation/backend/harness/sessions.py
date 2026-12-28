# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native worker sessions and the idle pool they can rejoin after a task finishes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loguru import logger

from . import usage
from .bridge import WorkerDoor
from .protocol import Mailbox, SessionEvent, Wake
from .runtime import give_back, retire_opening

if TYPE_CHECKING:
    from nemotron_voice_agent.core.delegation.backend.port import (
        TaskContext,
        ToolSource,
    )

    from .adapter import HarnessAdapter
    from .protocol import HarnessSession, Runtime
    from .retirement import Retirement

OPEN_ATTEMPTS = 2


def item_key(item: Mapping[str, Any]) -> tuple:
    """Return what identifies one item of the IM's conversation in every task's view of it: never its text.

    A call and its output are their kind and the call's id; any other item is its kind and its id. A request's messages
    carry ids from its delegation's id (``with_ids``), and every other message has its own.
    """
    kind = item.get("type", "message")
    identity = item.get("call_id") if kind in ("function_call", "function_call_output") else item.get("id")
    revision = hashlib.sha256(json.dumps(dict(item), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return kind, identity, revision


def keys(items: Sequence[Mapping[str, Any]]) -> list[tuple]:
    """Return the keys of ``items`` (:func:`item_key`), in order."""
    return [item_key(item) for item in items]


@dataclass(frozen=True)
class Unread:
    """What a session has not read of a task's history: ``items``, or ``None`` with ``why`` when it does not fit."""

    items: list[dict] | None
    before: int = 0
    absent: int = 0
    why: str | None = None


def unread(read: Sequence[tuple], history: Sequence[dict]) -> Unread:
    """Return the items of ``history`` that a session has not read, given the keys of all it read, its last answer last.

    It fits when its last answer is in the history and something is new: every item whose key it has not read, in the
    history's order.
    """
    seen, held = set(read), keys(history)
    revisions = {key[:2]: key[2:] for key in read}
    if any(key[:2] in revisions and revisions[key[:2]] != key[2:] for key in held):
        return Unread(None, why="a previously shown history item changed")
    if not read or read[-1] not in held:
        return Unread(None, why="its last answer not in the history")
    items = [item for item, key in zip(history, held, strict=True) if key not in seen]
    if not items:
        return Unread(None, why="nothing new")
    end = held.index(read[-1])
    return Unread(items, sum(key not in seen for key in held[:end]), len(seen - set(held)))


def _idle(runtime: Runtime, session: HarnessSession, door: WorkerDoor) -> bool:
    return (
        runtime.client.alive
        and session.alive
        and session.quiescent
        and door.admission_open
        and not (door.held or door.admitting or door.app_admissions or door.pending_calls)
    )


@dataclass(eq=False)
class KeptSession:
    """A session a task answered in, kept for a later task with what that task's run takes over."""

    runtime: Runtime
    session: HarnessSession
    door: WorkerDoor
    mailbox: Mailbox
    instructions: str
    shown: list[tuple]
    usage: Mapping[str, Any] | None
    served: list[str]
    last_task: str
    idle_since: float
    history_mode: str = "shared"

    def retire(self, bridge: Any) -> bool:
        """Retire the session and close its door on ``bridge``; return whether a close went out (it holds no call)."""
        closed = self.session.retire()
        bridge.close(self.door, "")
        return closed


class WorkerSession:
    """Own a worker's native session, MCP door and continuation state across foregrounds."""

    def __init__(self, host: HarnessAdapter, execution_ref: str):
        """Start without a runtime reservation or native session."""
        self._host = host
        self._execution_ref = execution_ref
        self.runtime: Runtime | None = None
        self.session: HarnessSession | None = None
        self.door: WorkerDoor | None = None
        self._mailbox: Mailbox = asyncio.Queue()
        self.first_prompt_blocks: tuple[str, ...] | None = None
        self.instructions = ""
        self._served: list[str] = []
        self.usage: Mapping[str, Any] | None = None
        self._opening: asyncio.Future[None] | None = None
        self._startup_cleanup: asyncio.Future[bool] | None = None
        self._releasing = False

    def wake(self) -> None:
        """Wake the reader of the current native session."""
        self._mailbox.put_nowait(Wake())

    async def next_event(self) -> SessionEvent:
        """Wait for the native session's next event."""
        return await self._mailbox.get()

    def ready_event(self) -> SessionEvent | None:
        """Read an event already queued by the native session."""
        try:
            return self._mailbox.get_nowait()
        except asyncio.QueueEmpty:
            return None

    async def open(
        self,
        task: TaskContext,
        sources: tuple[ToolSource, ...],
        instructions: str,
    ) -> float | None:
        """Return the native session's setup time in seconds, or ``None`` during release."""
        if self._releasing:
            return None
        if self._opening is not None:
            raise RuntimeError("The native worker session is already opening")
        opening = self._opening = asyncio.get_running_loop().create_future()
        try:
            return await self._open(task, sources, instructions)
        finally:
            self._opening = None
            opening.set_result(None)

    async def _open(self, task: TaskContext, sources: tuple[ToolSource, ...], instructions: str) -> float | None:
        host = self._host
        role, settings = host.workers, host.settings
        if self.runtime is None:
            self.runtime = await host.shared(role)
        if self._releasing:
            return None
        runtime, started = self.runtime, time.monotonic()
        for attempt in range(1, OPEN_ATTEMPTS + 1):
            name = runtime.server_name(role.prefix)
            mailbox: Mailbox = asyncio.Queue()
            door = host.own_door(
                WorkerDoor(
                    name,
                    task,
                    sources,
                    mailbox,
                    tool_timeout_seconds=settings.tool_timeout_seconds,
                    invocation_active=lambda: False,
                ),
            )
            server, session = host.bridge.open(door), None
            folder = None
            try:
                folder = runtime.session_folder(f"{self._execution_ref}-{name}")
                blocks = settings.agent.prepare(folder, instructions)
                session = await runtime.client.new_session(folder, server, mailbox, role="worker")
                listed = not session.capabilities.lists_tools_before_prompt or await self._listed(door)
            except BaseException:
                host.bridge.close(door, task.texts.stopped_output)
                self._startup_cleanup = retire_opening(runtime, folder, session)
                raise
            if listed and not self._releasing:
                break
            host.bridge.close(door, task.texts.stopped_output)
            if self._releasing:
                self._startup_cleanup = retire_opening(runtime, folder, session)
                return None
            session.retire()
            logger.warning(f"harness.session_not_ready task={task.task_id} server={name} attempt={attempt}")
        else:
            raise RuntimeError("The agent did not list the session's tools: its MCP connection to the bridge failed")
        self._mailbox, self.door, self.session = mailbox, door, session
        self.first_prompt_blocks = blocks
        self.usage = dict.fromkeys(usage.COUNTERS, 0)
        self.instructions, self._served = instructions, []
        return round(time.monotonic() - started, 3)

    async def _listed(self, door: WorkerDoor) -> bool:
        try:
            async with asyncio.timeout(self._host.settings.ready_timeout_seconds):
                await door.listed.wait()
            return True
        except TimeoutError:
            return False

    def misfit(
        self,
        kept: KeptSession,
        task: TaskContext,
        sources: tuple[ToolSource, ...],
        instructions: str,
        history: list[dict],
    ) -> str | None:
        """Explain a candidate's incompatibility and retire it if its native session is lost."""
        if not (kept.runtime.client.alive and kept.session.alive):
            why = "session lost" if kept.runtime.client.alive else "process lost"
            self._host.take_kept(kept)
            self._retire_kept(task, kept, why)
            return why
        if not kept.session.quiescent:
            return "native invocation remains unconfirmed"
        if kept.instructions != instructions:
            return "other instructions"
        if kept.history_mode != task.history_mode:
            return "other history mode"
        if not kept.door.serves(task, sources):
            return "another toolset"
        return unread(kept.shown, history).why

    def adopt(self, kept: KeptSession) -> None:
        """Take a rebound session out of the idle pool after its runtime place is reserved."""
        self._host.take_kept(kept)
        self.runtime, self.session, self.door, self._mailbox = kept.runtime, kept.session, kept.door, kept.mailbox
        self.instructions, self._served = kept.instructions, list(kept.served)
        self.usage = kept.usage
        while self.ready_event() is not None:
            pass

    def close_door(self, output: str) -> None:
        """Fence tool dispatch on the current native session."""
        if self.door is not None:
            self._host.bridge.close(self.door, output)

    def retire(self) -> None:
        """Retire the current native session, retaining its terminal evidence."""
        if self.session is not None:
            self.session.retire()

    def discard_failed_session(self, task: TaskContext, why: str) -> None:
        """Discard a reused session that rejected its first prompt before dispatch."""
        session, self.session = self.session, None
        closed = session.retire()
        task.trace("harness.session_retired", server=self.door.name, session=session.id, why=why, closed=closed)

    def release(
        self,
        retirement: Retirement,
        *,
        output: str,
        cancellation: asyncio.Future | None,
        finalize: Callable[[], None],
    ) -> None:
        """Return the runtime reservation after the native turn and its tool effects settle."""
        if self._opening is not None:
            if not self._releasing:
                self._releasing = True

                def after_open(_: asyncio.Future[None]) -> None:
                    if retirement.local_ready or retirement.receipt is not None:
                        return
                    self.close_door(output)
                    self.retire()
                    self.release(retirement, output=output, cancellation=cancellation, finalize=finalize)

                self._opening.add_done_callback(after_open)
            return
        self._releasing = True
        runtime, self.runtime = self.runtime, None
        if runtime is None:
            retirement.finish()
            return
        pending = list(self.door.pending_calls) if self.door is not None else []
        if cancellation is not None:
            pending.append(cancellation)
        retirement.finish(
            give_back(runtime, self.session, pending_calls=pending, startup_cleanup=self._startup_cleanup),
            runtime=runtime,
            finalize=finalize,
        )

    def detach_for_pool(self, task: TaskContext, shown: list[tuple]) -> KeptSession | None:
        """Surrender the runtime place once the native session and door are idle."""
        session, door, runtime = self.session, self.door, self.runtime
        if (
            session is None
            or door is None
            or runtime is None
            or session.outstanding
            or not _idle(runtime, session, door)
        ):
            return None
        kept = KeptSession(
            runtime,
            session,
            door,
            self._mailbox,
            self.instructions,
            list(shown),
            self.usage,
            [*self._served, task.work_id, task.task_id],
            task.task_id,
            time.monotonic(),
            history_mode=task.history_mode,
        )
        self.runtime = self.session = self.door = None
        runtime.leave()
        return kept

    def keep(self, task: TaskContext, kept: KeptSession) -> None:
        """Return an owned idle session to the pool or retire it when reuse is unavailable."""
        if task.after_call:
            self._retire_kept(task, kept, "a marked task")
            return
        evicted = self._host.keep(kept)
        if evicted is kept:
            self._retire_kept(task, kept, "the pool closed")
            return
        task.trace("harness.session_kept", server=kept.door.name, session=kept.session.id)
        if evicted is not None:
            self._retire_kept(task, evicted, "evicted")

    def _retire_kept(self, task: TaskContext, kept: KeptSession, why: str) -> None:
        closed = kept.retire(self._host.bridge)
        task.trace(
            "harness.session_retired",
            server=kept.door.name,
            session=kept.session.id,
            last_task=kept.last_task,
            why=why,
            closed=closed,
        )


class SessionPool:
    """A call's idle worker sessions, at most ``bound``: the sessions of tasks that answered, until a task takes one."""

    def __init__(self, bound: int):
        """Keep at most ``bound`` idle sessions."""
        self.bound = bound
        self.idle: list[KeptSession] = []
        self.closed = False

    def keep(self, kept: KeptSession) -> KeptSession | None:
        """Pool ``kept``; return the session idle longest when the pool passes its bound, for the caller to retire.

        While the pool is closed, it returns ``kept`` itself.
        """
        door, session = kept.door, kept.session
        if (
            self.closed
            or not session.capabilities.continuation
            or not _idle(kept.runtime, session, door)
            or not door.task.can_dispatch()
        ):
            return kept
        if any(each.session is session for each in self.idle):
            raise RuntimeError("The native session is already in the idle pool")
        self.idle.append(kept)
        if len(self.idle) <= self.bound:
            return None
        evicted = min(self.idle, key=lambda each: each.idle_since)
        self.idle.remove(evicted)
        return evicted

    def candidates(self, task: TaskContext) -> list[KeptSession]:
        """Return the idle sessions of ``task``'s thread in the order it tries them, the most recently idle first.

        They are the sessions that served the Work or task its Work continues; a new thread has none. A session holds
        its earlier tasks' work as its own turns, so only a task that continues that work takes it. Any other task
        starts clean, and the idle sessions stay for their own threads, such as one that asked a question.
        """
        by_age = sorted(self.idle, key=lambda each: each.idle_since)
        named = task.continues
        return [each for each in reversed(by_age) if named is not None and named in each.served]

    def take(self, kept: KeptSession) -> None:
        """Take ``kept`` out of the pool, so two tasks never share it."""
        self.idle.remove(kept)

    def drain(self) -> list[KeptSession]:
        """Take every idle session out of the pool, for the caller to retire."""
        idle, self.idle = self.idle, []
        return idle

    def close(self) -> list[KeptSession]:
        """Close the pool until :meth:`open`, and take every idle session out of it, for the caller to retire."""
        self.closed = True
        return self.drain()

    def open(self) -> None:
        """Pool the sessions of later tasks again."""
        self.closed = False
