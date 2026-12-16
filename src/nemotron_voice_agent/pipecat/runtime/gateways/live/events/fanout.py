# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Delivering events to the connections of one session, without letting a slow reader stall the others."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy

from loguru import logger

from nemotron_voice_agent.pipecat.runtime.gateways.live.events.permissions import server_event_allowed
from nemotron_voice_agent.pipecat.runtime.gateways.live.protocol import ProtocolError, SessionConfig
from nemotron_voice_agent.pipecat.shared.ids import uid

MAX_SIDEBAND_OBSERVERS = 8
# The primary carries the session's audio and every delegation event; a sideband only observes.
QUEUE_SIZES = {"primary": 1024, "sideband": 128}
SEND_TIMEOUT_SECONDS = 3
DRAIN_TIMEOUT_SECONDS = 1

Send = Callable[[dict], Awaitable[None]]
Close = Callable[[str], Awaitable[None]]


class Subscription:
    """An independently bounded writer, so a slow observer cannot stall the primary connection."""

    def __init__(self, send: Send, on_failure: Callable[[str], Awaitable[None]], source: str):
        """Start the writer task for one connection; ``on_failure(reason)`` runs once if the connection fails."""
        self.send, self.on_failure, self.source = send, on_failure, source
        self.queue: asyncio.Queue[tuple[dict, asyncio.Future[bool] | None]] = asyncio.Queue(maxsize=QUEUE_SIZES[source])
        self._pending_writes: set[asyncio.Future[bool]] = set()
        self.half = self.queue.maxsize // 2
        # Set while the queue is at most half full, or once the writer has stopped: nothing then waits for room.
        self.room = asyncio.Event()
        self.room.set()
        self.stopped = False
        self.task = asyncio.create_task(self._run(), name=f"{source}-event-writer")
        self._failure: asyncio.Task | None = None

    def _fail(self, reason: str) -> None:
        """Run the failure handler in its own task: it closes the session or the connection, which stops this writer."""
        self._stop()
        if self._failure is None:
            self._failure = asyncio.create_task(self.on_failure(reason), name=f"{self.source}-subscriber-failure")

    def _stop(self) -> None:
        self.stopped = True
        self.room.set()
        for receipt in self._pending_writes:
            if not receipt.done():
                receipt.set_result(False)

    def put(self, message: dict, *, receipt: asyncio.Future[bool] | None = None) -> bool:
        """Queue a message; a full queue means the peer is too slow and its connection is failed."""
        if self.stopped:
            return False
        try:
            self.queue.put_nowait((message, receipt))
        except asyncio.QueueFull:
            self.task.cancel()
            self._fail(f"The {self.source} connection fell {self.queue.maxsize} events behind the session")
            return False
        if self.queue.qsize() > self.half:
            self.room.clear()
        return True

    async def write(self, message: dict) -> bool:
        """Queue one event and wait for the existing writer to finish its send."""
        receipt = asyncio.get_running_loop().create_future()
        if not self.put(message, receipt=receipt):
            return False
        self._pending_writes.add(receipt)
        try:
            return await receipt
        finally:
            self._pending_writes.discard(receipt)

    async def _run(self) -> None:
        try:
            while True:
                message, receipt = await self.queue.get()
                if self.queue.qsize() <= self.half:
                    self.room.set()
                try:
                    if receipt is not None and receipt.cancelled():
                        continue
                    async with asyncio.timeout(SEND_TIMEOUT_SECONDS):
                        await self.send(message)
                    if receipt is not None and not receipt.done():
                        receipt.set_result(True)
                finally:
                    self.queue.task_done()
        except TimeoutError:
            self._fail(f"An event could not be sent to the {self.source} connection within {SEND_TIMEOUT_SECONDS} s")
        except Exception as exc:
            logger.warning(f"An event could not be sent to a {self.source} connection ({type(exc).__name__})")
            self._fail(f"An event could not be sent to the {self.source} connection")
        finally:
            self._stop()

    async def close(self) -> None:
        """Stop the writer."""
        self._stop()
        self.task.cancel()
        if self.task is not asyncio.current_task():
            # wait, not gather: if this waiter is cancelled too, gather raises the writer's cancel in place of the
            # waiter's own, and an anyio cancel scope (Starlette's) lets a cancel that is not its own escape
            await asyncio.wait({self.task})


class Fanout:
    """The connections of one session (one ``primary``, several ``sideband``) and who may see which event."""

    def __init__(
        self, config: Callable[[], SessionConfig], transport: str, on_primary_lost: Callable[[], Awaitable[None]]
    ):
        """Create an empty fan-out; ``on_primary_lost`` is awaited when the primary connection fails."""
        self.config, self.transport, self.on_primary_lost = config, transport, on_primary_lost
        self.subscribers: dict[str, Subscription] = {}

    def subscribe(self, send: Send, source: str, close: Close | None = None) -> str:
        """Attach a connection in its role and return its key; ``close(reason)`` closes a sideband the session drops."""
        if (
            source == "sideband"
            and sum(s.source == "sideband" for s in self.subscribers.values()) >= MAX_SIDEBAND_OBSERVERS
        ):
            raise ProtocolError(f"Too many sideband observers: at most {MAX_SIDEBAND_OBSERVERS}", "rate_limit_exceeded")
        key = uid("subscriber")

        async def failure(reason: str) -> None:
            logger.warning(reason)
            if source == "primary":
                if close is not None:
                    await close(reason)
                else:
                    await self.on_primary_lost()
                return
            await self.unsubscribe(key)
            if close is not None:
                await close(f"{reason}; attach again to observe")

        self.subscribers[key] = Subscription(send, failure, source)
        return key

    def role(self, key: str) -> str | None:
        """Return the role of connection ``key`` (``primary`` or ``sideband``), or ``None`` once it is detached."""
        sub = self.subscribers.get(key)
        return sub.source if sub is not None else None

    async def unsubscribe(self, key: str) -> None:
        """Detach a connection."""
        sub = self.detach(key)
        if sub:
            await sub.close()

    def detach(self, key: str) -> Subscription | None:
        """Revoke authority and stop queued writes synchronously; the owner then awaits the writer's close."""
        sub = self.subscribers.pop(key, None)
        if sub is not None:
            sub._stop()
            sub.task.cancel()
        return sub

    async def publish(self, message: dict, audience: str = "all", *, require_primary: bool = False) -> bool:
        """Queue an event for permitted connections and report admission by at least one connection."""
        subscribers = tuple(
            sub
            for sub in self.subscribers.values()
            if (audience == "all" or sub.source == audience)
            and server_event_allowed(self.config(), self.transport, message, sub.source)
        )
        queued = False
        copy = None
        primary = next((sub for sub in subscribers if sub.source == "primary"), None) if require_primary else None
        if require_primary:
            if primary is None:
                return False
            copy = deepcopy(message)
            # Reconnectable tool results belong to the primary. Observers may see the call only when it queued there.
            if not primary.put(copy):
                return False
            queued = True
        for sub in subscribers:
            if sub is primary:
                continue
            if copy is None:
                copy = deepcopy(message)
            queued = sub.put(copy) or queued
        return queued

    async def send_to(self, key: str, message: dict) -> None:
        """Send ``message`` to the connection ``key`` only, if it may see it; nothing once it is detached."""
        sub = self.subscribers.get(key)
        if sub is not None and server_event_allowed(self.config(), self.transport, message, sub.source):
            sub.put(deepcopy(message))

    async def write_primary(self, message: dict) -> bool:
        """Wait for the primary writer's actual send, without changing other subscribers' pacing."""
        for sub in self.subscribers.values():
            if sub.source == "primary" and server_event_allowed(self.config(), self.transport, message, sub.source):
                return await sub.write(deepcopy(message))
        return False

    async def wait_for_room(self) -> None:
        """Wait while the primary connection's queue is more than half full; at once without a primary."""
        for sub in tuple(self.subscribers.values()):
            if sub.source == "primary":
                await sub.room.wait()

    async def drain(self) -> None:
        """Wait (briefly) until every connection has been sent what was queued for it."""

        async def one(sub: Subscription) -> None:
            try:
                async with asyncio.timeout(DRAIN_TIMEOUT_SECONDS):
                    await sub.queue.join()
            except TimeoutError:
                pass

        await asyncio.gather(*(one(sub) for sub in tuple(self.subscribers.values())))

    async def close(self) -> None:
        """Detach every connection."""
        for key in tuple(self.subscribers):
            await self.unsubscribe(key)
