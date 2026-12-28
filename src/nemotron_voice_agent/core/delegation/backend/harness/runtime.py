# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime processes: each a client of the agent's protocol with its own work folder, opened from the settings."""

from __future__ import annotations

import asyncio
import os
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

from loguru import logger

from .protocol import (
    CancelDispatch,
    DeferredStartupClient,
    HarnessClient,
    HarnessSession,
    NativeCleanup,
    Role,
    Runtime,
    RuntimeLaunch,
)
from .settings import HarnessSettings
from .workdir import NATIVE_OWNER, WorkFolder

# The waits for retired sessions' last prompts, kept so none is collected while it waits.
_ENDINGS: set[asyncio.Future] = set()
_CANCELS: set[asyncio.Future] = set()
_CLEANUPS: set[asyncio.Task] = set()


def _cleanup(
    client: HarnessClient,
    folder: WorkFolder,
    *,
    close_error: BaseException | None = None,
    report: Callable[[NativeCleanup], None] | None = None,
) -> asyncio.Task[NativeCleanup]:
    if close_error is not None and not (folder.path / NATIVE_OWNER).exists():
        folder.protect_native_owner()

    def settle(receipt: NativeCleanup) -> None:
        if receipt.confirmed and receipt.workspace_safe:
            folder.remove()
        elif receipt.completion is None:
            folder.quarantine()
            logger.info(
                f"harness.workspace_quarantined folder={folder.path} scope={receipt.scope} "
                f"confirmed={receipt.confirmed} workspace_safe={receipt.workspace_safe}"
            )
        if report is not None:
            report(receipt)

    def settle_later(initial: NativeCleanup, done: asyncio.Future[NativeCleanup]) -> None:
        if done.cancelled() or done.exception() is not None:
            settle(NativeCleanup(initial.scope, False, False))
        else:
            settle(done.result())

    async def finish() -> NativeCleanup:
        try:
            receipt = await client.wait_closed()
        except Exception as error:
            folder.quarantine()
            logger.error(f"harness.native_cleanup_unconfirmed folder={folder.path} error_type={type(error).__name__}")
            raise
        settle(receipt)
        if receipt.completion is not None:
            # The work folder and its lock remain owned until the exact native cleanup finishes.
            receipt.completion.add_done_callback(lambda done: settle_later(receipt, done))
        return receipt

    task = asyncio.create_task(finish(), name="harness-runtime-cleanup")
    _CLEANUPS.add(task)
    task.add_done_callback(_CLEANUPS.discard)
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    return task


def retire_opening(
    runtime: Runtime, folder: Path | None, session: HarnessSession | None
) -> asyncio.Future[bool] | None:
    """Retire an unclaimed session and return any deferred startup cleanup proof."""
    if folder is not None and isinstance(runtime.client, DeferredStartupClient):
        return runtime.client.retire_opening(folder, session)
    if session is not None:
        session.retire()
    return None


def give_back(
    runtime: Runtime,
    session: HarnessSession | None,
    *,
    pending_calls: Sequence[asyncio.Future] = (),
    startup_cleanup: asyncio.Future[bool] | None = None,
) -> asyncio.Future[bool]:
    """Return physical capacity only after the retired native invocation and its admitted bridge calls settle."""
    pending = tuple(call for call in pending_calls if not call.done())
    if startup_cleanup is None and not pending and (session is None or session.quiescent):
        runtime.leave()
        receipt: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        receipt.set_result(True)
        return receipt

    async def release() -> bool:
        if pending:
            await asyncio.gather(*(asyncio.shield(call) for call in pending), return_exceptions=True)
        if startup_cleanup is not None:
            (result,) = await asyncio.gather(asyncio.shield(startup_cleanup), return_exceptions=True)
            if result is not True:
                return False
        if session is not None:
            try:
                await session.idle()
            except Exception as error:
                logger.info(f"harness.native_place_retained session={session.id} error_type={type(error).__name__}")
                return False
        if session is None or session.quiescent:
            runtime.leave()
            return True
        else:
            logger.info(f"harness.native_place_retained session={session.id} reason=uncertain_native_terminal")
            return False

    ending = asyncio.ensure_future(release())
    _ENDINGS.add(ending)
    ending.add_done_callback(_ENDINGS.discard)
    ending.add_done_callback(lambda done: done.cancelled() or done.exception())
    return ending


def cancel_in_background(session: HarnessSession, seconds: float) -> asyncio.Task[CancelDispatch]:
    """Cancel ``session``'s running turn in the background, within ``seconds``, and retrieve the cancel's error."""
    cancel = asyncio.ensure_future(asyncio.wait_for(session.cancel(), seconds))
    _CANCELS.add(cancel)
    cancel.add_done_callback(_CANCELS.discard)
    cancel.add_done_callback(lambda done: done.cancelled() or done.exception())
    return cancel


class RuntimeProcess:
    """One runtime process: its client, its work folder, its sessions' server names and the places they hold."""

    def __init__(self, client: HarnessClient, folder: WorkFolder):
        """Hold an open ``client`` whose sessions work in ``folder``."""
        self.client, self.work = client, folder
        # Sessions holding one of its turns, also while they wait for the app, when their task holds no IM slot.
        self.places = 0
        self._names: Counter[str] = Counter()
        self._cleanup: asyncio.Task[NativeCleanup] | None = None
        self._closing: asyncio.Task | None = None
        self.cleanup_receipt = NativeCleanup("connection", False, False)

    def leave(self) -> None:
        """Give back the place of a session whose prompts have ended."""
        self.places = max(self.places - 1, 0)

    @property
    def folder(self) -> Path:
        """The process's work folder."""
        return self.work.path

    def server_name(self, prefix: str) -> str:
        """Return a new MCP server name for this process, since an agent may key MCP servers by name per process."""
        self._names[prefix] += 1
        return f"{prefix}{self._names[prefix]}"

    def session_folder(self, name: str) -> Path:
        """Make a new folder for one session, for the agent class to ready (``Agent.prepare``)."""
        return self.work.session_folder(name)

    async def close(self) -> None:
        """Fence the process promptly; retain its workspace until physical cleanup is confirmed."""
        if self._closing is None:
            self._closing = asyncio.create_task(self._close(), name="harness-runtime-close")
            self._closing.add_done_callback(lambda task: task.cancelled() or task.exception())
        await asyncio.shield(self._closing)

    async def _close(self) -> None:
        close_error = None
        try:
            await self.client.close()
        except BaseException as error:
            close_error = error
            raise
        finally:
            if self._cleanup is None:
                self._cleanup = _cleanup(self.client, self.work, close_error=close_error, report=self._record_cleanup)

    def _record_cleanup(self, receipt: NativeCleanup) -> None:
        self.cleanup_receipt = receipt
        if receipt.confirmed and receipt.workspace_safe:
            self.places = 0

    async def wait_closed(self) -> NativeCleanup:
        """Join the runtime's shutdown wait, leaving any pending native cleanup owned."""
        results = await asyncio.gather(self.close(), return_exceptions=True)
        if self._cleanup is not None:
            results.extend(await asyncio.gather(asyncio.shield(self._cleanup), return_exceptions=True))
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return self.cleanup_receipt


class RuntimeOpener:
    """Opens runtime processes from the settings."""

    def __init__(self, settings: HarnessSettings):
        """Open processes as ``settings`` say."""
        self.settings = settings
        self._cleanups: set[asyncio.Task] = set()

    async def wait_closed(self) -> None:
        """Join this opener's failed-start cleanups without cancelling them or losing earlier failures."""
        while self._cleanups:
            cleanups = tuple(self._cleanups)
            results = await asyncio.gather(*(asyncio.shield(task) for task in cleanups), return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            self._cleanups.difference_update(cleanups)

    def _own_cleanup(self, task: asyncio.Task) -> None:
        self._cleanups.add(task)

        def settled(done: asyncio.Task) -> None:
            if not done.cancelled() and done.exception() is None:
                self._cleanups.discard(done)

        task.add_done_callback(settled)

    def environment(self) -> dict[str, str]:
        """Return a started process's whole environment: the ``pass_env`` variables, the agent's needs, then ``env``."""
        env = {name: os.environ[name] for name in self.settings.pass_env if name in os.environ}
        env.update(self.settings.agent.environment())
        env.update(self.settings.env)
        return env

    async def open(self, role: Role) -> RuntimeProcess:
        """Make a work folder, start or reach a process for ``role`` and initialize it, leaving nothing on failure."""
        settings = self.settings
        folder = WorkFolder.make(settings.work_root)
        launch = RuntimeLaunch(
            settings.command,
            self.environment(),
            settings.url,
            folder.path,
        )
        client = settings.protocol.client(
            launch,
            permission=settings.permission,
            start_timeout_seconds=settings.start_timeout_seconds,
            stop_grace_seconds=settings.stop_grace_seconds,
        )
        folder.protect_native_owner()
        try:
            await client.open()
        except BaseException:
            close_error = None
            try:
                await client.close()
            except BaseException as error:
                close_error = error
                raise
            finally:
                cleanup = _cleanup(client, folder, close_error=close_error)
                self._own_cleanup(cleanup)
            raise
        logger.info(f"harness.runtime_opened role={role.name} folder={folder.path}")
        return RuntimeProcess(client, folder)
