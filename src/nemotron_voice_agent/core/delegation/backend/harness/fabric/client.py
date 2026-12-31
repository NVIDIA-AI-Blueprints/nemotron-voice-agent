# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SDK client owns Fabric sessions and their environment handles."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from loguru import logger
from pydantic import ValidationError

from ..protocol import HarnessSession, Mailbox, McpServer, NativeCleanup
from .protocol import FabricProtocol
from .session import FabricSession, FabricStopResult

if TYPE_CHECKING:
    from nemo_fabric import EnvironmentHandle, FabricConfig, Runtime


type _SandboxKey = tuple[str, str, str]


@dataclass(slots=True)
class _Sandbox:
    """Coordinate starts, owned runtime stops, and final detach in a sandbox."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    owners: int = 0
    pending_detach: EnvironmentHandle | None = None

    def leave(self, environment: EnvironmentHandle) -> bool:
        """Drop one owner and save the final handle for detachment."""
        self.owners -= 1
        if self.owners:
            return False
        self.pending_detach = environment
        return True


@dataclass(eq=False, slots=True)
class _StartupCleanup:
    runtime: Runtime
    environment: EnvironmentHandle | None
    confirmed: asyncio.Future[bool]
    task: asyncio.Task[None] | None = None


_SANDBOXES: dict[_SandboxKey, _Sandbox] = {}
# A caller can stop waiting while the exact native operations still own their workspaces.
_DRAINS: set[asyncio.Task[NativeCleanup]] = set()

# Fabric 0.8 preserves these OpenShell pre-start codes but omits the no-effects flag.
_OPENSHELL_START_REJECTIONS = frozenset(
    {
        "host_unavailable",
        "invocation_storage_unavailable",
        "session_adapter_mismatch",
        "session_incompatible",
        "session_not_found",
        "session_ref_invalid",
        "session_resume_unsupported",
        "session_storage_required",
        "state_in_use",
        "validation_failed",
    }
)


def _sandbox_key(environment: EnvironmentHandle) -> _SandboxKey:
    connection = environment.connection
    workspace = connection.get("workspace") or ""
    return connection["gateway"].rstrip("/"), workspace if workspace.strip() else "default", connection["sandbox_id"]


class FabricClient:
    """Manage SDK runtimes without granting ownership of an attached sandbox."""

    def __init__(self, protocol: FabricProtocol, folder: Path, start_timeout: float, control_timeout: float):
        """Create an SDK owner without starting any runtimes."""
        import nemo_fabric

        self.sdk = nemo_fabric
        self.protocol = protocol
        self.folder = folder
        self.start_timeout = start_timeout
        self.control_timeout = control_timeout
        self.connection_id = uuid4().hex
        self._fabric = self.sdk.Fabric()
        self._alive = False
        self._closing = False
        self._uncertain = False
        self._lost: list[Callable[[], None]] = []
        self._starts: set[asyncio.Task[FabricSession]] = set()
        self._failed_starts: dict[Path, asyncio.Future[bool]] = {}
        self._sessions: set[FabricSession] = set()
        self._startup_cleanups: list[_StartupCleanup] = []
        self._drain: asyncio.Task[NativeCleanup] | None = None
        self._pending_detaches: dict[_SandboxKey, _Sandbox] = {}

    @property
    def alive(self) -> bool:
        """Whether the SDK is initialized and can open sessions."""
        return self._alive and not self._closing

    def on_lost(self, callback: Callable[[], None]) -> None:
        """Notify the owner when the client stops accepting sessions."""
        if self._closing:
            callback()
        else:
            self._lost.append(callback)

    async def open(self) -> None:
        """Validate adapter discovery without invoking a model."""
        try:
            async with asyncio.timeout(self.start_timeout):
                config = self.protocol.config(self.folder)
                await asyncio.to_thread(self._fabric.plan, config, base_dir=self.folder)
        except (self.sdk.FabricError, ValidationError) as error:
            raise RuntimeError(f"Fabric could not plan the configured target ({type(error).__name__})") from None
        self._alive = not self._closing

    async def runtime_ready(self, runtime_id: str, environment: EnvironmentHandle | None) -> bool:
        """Check whether the exact runtime can accept another invocation."""
        request = self.sdk.CheckRequest(scope="runtime", runtime_id=runtime_id, level="ready")
        try:
            return (await self._fabric.check(request=request, environment=environment)).outcome == "passed"
        except self.sdk.FabricError:
            return False

    async def new_session(
        self, cwd: Path, server: McpServer, mailbox: Mailbox, *, role: str = "worker"
    ) -> FabricSession:
        """Keep an abandoned startup owned until the SDK reports and cleans it up."""
        if not self.alive:
            raise RuntimeError("The Fabric client is closed")
        abandoned = asyncio.Event()
        confirmed = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(
            self._start_session(cwd, server, mailbox, role, abandoned, confirmed), name="fabric-session-start"
        )
        self._starts.add(task)
        task.add_done_callback(self._starts.discard)
        try:
            async with asyncio.timeout(self.start_timeout):
                return await asyncio.shield(task)
        except BaseException:
            abandoned.set()
            self._failed_starts[cwd] = confirmed
            task.add_done_callback(lambda done: self._retire_abandoned(done, confirmed))
            raise

    def retire_opening(self, cwd: Path, session: HarnessSession | None) -> asyncio.Future[bool] | None:
        """Join the exact failed opening, or retire a session that arrived after its opener was fenced."""
        if isinstance(session, FabricSession):
            return session.retire_opening()
        return self._failed_starts.pop(cwd, None)

    async def _start_session(
        self,
        cwd: Path,
        server: McpServer,
        mailbox: Mailbox,
        role: str,
        abandoned: asyncio.Event,
        confirmed: asyncio.Future[bool],
    ) -> FabricSession:
        if self._closing or abandoned.is_set():
            confirmed.set_result(True)
            raise RuntimeError("The Fabric session opener closed before runtime startup")
        try:
            config = self.protocol.config(cwd, server, role=role)
        except (self.sdk.FabricConfigError, ValueError, OSError):
            confirmed.set_result(True)
            raise RuntimeError("Fabric could not prepare the session configuration") from None
        attach = self.protocol.settings.attach
        environment = None
        try:
            if attach is not None:
                reference = self.sdk.EnvironmentReference.from_mapping(
                    {"provider": "openshell", "resource": attach.model_dump()}
                )
                environment = await self._fabric.attach_environment(config, reference, base_dir=cwd)
                runtime = await self._start_attached(config, environment, cwd, abandoned, confirmed)
            else:
                runtime = await self._fabric.start_runtime(config, base_dir=cwd)
        except Exception as error:
            if isinstance(error, self.sdk.FabricError):
                logger.debug("Fabric startup failed stage={} code={}", error.stage, error.code)
            if attach is None:
                if await self._cleanup_start(error, confirmed):
                    confirmed.set_result(True)
            elif environment is None:
                confirmed.set_result(True)
            elif not confirmed.done() and not any(entry.confirmed is confirmed for entry in self._startup_cleanups):
                confirmed.set_result(False)
            raise RuntimeError(f"Fabric could not start the configured target ({type(error).__name__})") from None
        session = FabricSession(self, runtime, environment, mailbox, role)
        self._sessions.add(session)
        if self._closing:
            session.retire()
        return session

    async def _start_attached(
        self,
        config: FabricConfig,
        environment: EnvironmentHandle,
        cwd: Path,
        abandoned: asyncio.Event,
        confirmed: asyncio.Future[bool],
    ) -> Runtime:
        key = _sandbox_key(environment)
        sandbox = _SANDBOXES.setdefault(key, _Sandbox())
        sandbox.owners += 1
        async with sandbox.lock:
            if sandbox.pending_detach is not None:
                await self._detach(key, sandbox)
            if self._closing or abandoned.is_set():
                if sandbox.leave(environment):
                    await self._detach(key, sandbox)
                confirmed.set_result(True)
                raise RuntimeError("The Fabric attachment opener closed before runtime startup")
            try:
                runtime = await self._fabric.start_runtime_in(config, environment, base_dir=cwd)
            except Exception as error:
                if await self._cleanup_start(error, confirmed, environment):
                    if sandbox.leave(environment):
                        await self._detach(key, sandbox)
                    confirmed.set_result(True)
                raise
        return runtime

    async def _cleanup_start(
        self, error: Exception, confirmed: asyncio.Future[bool], environment: EnvironmentHandle | None = None
    ) -> bool:
        """Release rejected starts and keep ownership of runtimes that still need cleanup.

        OpenShell forwards an adapter's startup cause only after the guest confirms cleanup.
        The attached startup already holds the sandbox lock while running this cleanup.
        """
        runtime = error.cleanup_runtime if isinstance(error, self.sdk.FabricError) else None
        if runtime is None:
            rejected = isinstance(error, self.sdk.FabricConfigError) or (
                isinstance(error, self.sdk.FabricRuntimeError)
                and error.stage == "start"
                and (
                    error.code == "runtime_limit_reached"
                    or (
                        environment is not None
                        and environment.provider == "openshell"
                        and (
                            error.code in _OPENSHELL_START_REJECTIONS
                            or (isinstance(cause := error.details.get("cause_code"), str) and bool(cause))
                        )
                    )
                )
            )
            if not rejected:
                self._uncertain = True
                confirmed.set_result(False)
            return rejected
        result = await self._stop_runtime(runtime)
        if result == "retryable":
            result = await self._stop_runtime(runtime)
        if result == "stopped":
            return True
        cleanup = _StartupCleanup(runtime, environment, confirmed)
        self._startup_cleanups.append(cleanup)
        if result == "retryable":
            # An attached start still holds the sandbox lock. Retry after the opener yields it.
            cleanup.task = asyncio.create_task(self._finish_startup_cleanup(cleanup), name="fabric-startup-cleanup")
            cleanup.task.add_done_callback(lambda task: task.cancelled() or task.exception())
        else:
            confirmed.set_result(False)
        return False

    async def retry_stop(
        self, stop: Callable[[], Awaitable[FabricStopResult]], result: FabricStopResult
    ) -> FabricStopResult:
        """Pace retries for an owned runtime after the SDK reports a retryable stop."""
        delay = min(0.1, self.control_timeout)
        while result == "retryable":
            await asyncio.sleep(delay)
            result = await stop()
            delay = min(delay * 2, self.control_timeout)
        return result

    async def _finish_startup_cleanup(self, cleanup: _StartupCleanup) -> None:
        result = await self.retry_stop(
            lambda: self._stop_runtime(cleanup.runtime, environment=cleanup.environment), "retryable"
        )
        if result == "stopped":
            await self._release_attachment(cleanup.environment)
            self._startup_cleanups.remove(cleanup)
        cleanup.confirmed.set_result(result == "stopped")

    async def _release_attachment(self, environment: EnvironmentHandle | None) -> None:
        if environment is not None:
            key = _sandbox_key(environment)
            sandbox = _SANDBOXES[key]
            if sandbox.leave(environment):
                async with sandbox.lock:
                    if not sandbox.owners:
                        await self._detach(key, sandbox)

    async def _detach(self, key: _SandboxKey, sandbox: _Sandbox) -> None:
        if sandbox.pending_detach is not None:
            try:
                await self._fabric.release_environment(sandbox.pending_detach)
            except Exception as error:
                logger.warning(
                    "Fabric sandbox detach failed with {} stage={} code={}",
                    type(error).__name__,
                    getattr(error, "stage", None),
                    getattr(error, "code", None),
                )
                self._pending_detaches[key] = sandbox
                return
            sandbox.pending_detach = None
        self._pending_detaches.pop(key, None)
        if not sandbox.owners and _SANDBOXES.get(key) is sandbox:
            del _SANDBOXES[key]

    def _retire_abandoned(self, task: asyncio.Task[FabricSession], confirmed: asyncio.Future[bool]) -> None:
        if task.cancelled():
            self._uncertain = True
            if not confirmed.done():
                confirmed.set_result(False)
        elif task.exception() is None:
            task.result().retire_opening(confirmed)

    async def close(self) -> None:
        """Fence the client promptly and start retiring its native runtimes."""
        if self._closing:
            return
        self._closing = True
        for session in tuple(self._sessions):
            session.retire()
        callbacks, self._lost = self._lost, []
        for callback in callbacks:
            callback()

    async def wait_closed(self) -> NativeCleanup:
        """Wait within the stop grace period for the owned shutdown to settle."""
        await self.close()
        if self._drain is None or (self._drain.done() and self._pending_detaches):
            self._drain = asyncio.create_task(self._finish_close(), name="fabric-client-cleanup")
            _DRAINS.add(self._drain)
            self._drain.add_done_callback(_DRAINS.discard)
            self._drain.add_done_callback(lambda task: task.cancelled() or task.exception())
        drain = self._drain
        done, _ = await asyncio.wait((drain,), timeout=self.control_timeout)
        if not done:
            logger.info("Fabric shutdown remains unconfirmed after {:.2f}s", self.control_timeout)
            return NativeCleanup("runtime", False, False, completion=drain)
        return drain.result()

    async def _finish_close(self) -> NativeCleanup:
        if self._starts:
            await asyncio.gather(*(asyncio.shield(task) for task in tuple(self._starts)), return_exceptions=True)
        sessions = tuple(self._sessions)
        if sessions:
            await asyncio.gather(*(session.wait_closed() for session in sessions))
        pending = [cleanup.task for cleanup in self._startup_cleanups if cleanup.task is not None]
        if pending:
            await asyncio.gather(*(asyncio.shield(task) for task in pending))
        for key, sandbox in tuple(self._pending_detaches.items()):
            async with sandbox.lock:
                if sandbox.pending_detach is None or not sandbox.owners:
                    await self._detach(key, sandbox)
        confirmed = not (self._sessions or self._startup_cleanups or self._uncertain or self._pending_detaches)
        return NativeCleanup("runtime", confirmed, confirmed)

    async def _stop_runtime(
        self,
        runtime: Runtime,
        invocation: asyncio.Task[None] | None = None,
        *,
        environment: EnvironmentHandle | None = None,
    ) -> FabricStopResult:
        sandbox = _SANDBOXES[_sandbox_key(environment)] if environment is not None else None
        try:
            async with sandbox.lock if sandbox is not None else nullcontext():
                await runtime.stop()
        except Exception as error:
            logger.warning(
                "Fabric shutdown failed with {} stage={} code={}",
                type(error).__name__,
                getattr(error, "stage", None),
                getattr(error, "code", None),
            )
            if isinstance(error, self.sdk.FabricRuntimeError):
                if invocation is not None and error.stage == "stop" and error.code == "runtime_busy":
                    await asyncio.gather(asyncio.shield(invocation), return_exceptions=True)
                    return await self._stop_runtime(runtime, environment=environment)
                if error.retryable:
                    return "retryable"
            return "unconfirmed"
        return "stopped"

    async def release_session(self, session: FabricSession, invocation: asyncio.Task[None] | None) -> FabricStopResult:
        """Join native shutdown and the invocation observer before forgetting the owner."""
        result = await self._stop_runtime(session.runtime, invocation, environment=session.environment)
        if result == "retryable":
            return result
        if invocation is not None:
            await asyncio.gather(asyncio.shield(invocation), return_exceptions=True)
        if result == "stopped":
            await self._release_attachment(session.environment)
            self._sessions.discard(session)
        return result
