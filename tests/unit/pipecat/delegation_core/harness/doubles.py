# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D105, D107

"""Doubles of the harness's own seams, and the recorded Hermes wire in ``fixtures/``."""

from __future__ import annotations

import asyncio
import atexit
import itertools
import json
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.control import (
    ControlVocabulary,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.harness.acp.hermes import (
    HermesAgent,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.harness.acp.updates import (
    SessionUpdates,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.harness.adapter import (
    HarnessAdapter,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.harness.bridge import Door
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.harness.protocol import (
    CancelDispatch,
    HarnessCapabilities,
    McpServer,
    MessageChunk,
    NativeCleanup,
    PromptDispatched,
    PromptEnded,
    PromptState,
    Role,
    SessionBinding,
    ThoughtChunk,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.harness.render import Renderer
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.harness.retirement import (
    Retirements,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.harness.sessions import (
    SessionPool,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.harness.settings import (
    HarnessSettings,
)
from tests.unit.pipecat.delegation_core import helpers
from tests.unit.pipecat.delegation_core.helpers import CORE_SETTINGS, TEXTS

# The shipped prompts and agent blocks: the prompts have no default, and neither has Hermes's command guard.
PROMPTS = dict(CORE_SETTINGS.backend.blocks["harness"]["prompts"])
AGENT_BLOCKS = {name: dict(block) for name, block in CORE_SETTINGS.backend.blocks["harness"]["agents"].items()}
WIRE = Path(__file__).parent / "fixtures" / "hermes_wire.json"


def vocabulary() -> ControlVocabulary:
    return ControlVocabulary(TEXTS.control_tools, TEXTS.conductor_prompt, TEXTS.refusal("idle"), TEXTS.failed_output)


def hermes(**block: Any) -> HermesAgent:
    return HermesAgent.from_settings({**AGENT_BLOCKS["hermes"], **block})


def wire(scenario: str) -> list[dict]:
    """Return a recorded scenario of the real Hermes wire: one message per line of ``fixtures/hermes_wire.json``."""
    return json.loads(WIRE.read_text(encoding="utf-8"))[scenario]


def settings(**block: Any) -> HarnessSettings:
    """Build settings from the shipped prompts and agent configuration."""
    base = {"prompts": PROMPTS, "agents": AGENT_BLOCKS, "agent": "hermes", "command": ["runtime", "acp"]}
    return HarnessSettings.model_validate({**base, "ready_timeout_seconds": 1, "stop_timeout_seconds": 0.5, **block})


def plain(**block: Any) -> HarnessSettings:
    """Build settings for a plain ACP agent, which has no mid-turn steer: a newer request cancels and re-prompts."""
    return settings(**{"agent": "acp", **block})


_SCRATCH: list[Path] = []


def scratch(prefix: str) -> Path:
    """Make a fresh folder under one root per test process, which is removed when the process ends."""
    if not _SCRATCH:
        _SCRATCH.append(Path(tempfile.mkdtemp(prefix="harness-tests-")))
        atexit.register(shutil.rmtree, _SCRATCH[0], True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=_SCRATCH[0]))


async def until(condition, timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


class FakeTaskContext(helpers.FakeTaskContext):
    """The core's task double, with what the harness also reads: the thread its Work continues, its after-call mark.

    Its history's messages carry ids, as the IM's do: by default one request, D1.
    """

    def __init__(
        self, *, continues: str | None = None, after_call: bool = False, history: list | None = None, **kwargs: Any
    ):
        request = {"id": "D1", "type": "message", "role": "user", "content": "Do the task."}
        super().__init__(history=history or [request], **kwargs)
        self.continues, self.after_call = continues, after_call
        self.conversation_ref = "conversation_trace_test"
        self._taken_inputs: set[str] = set()

    def refresh_history(self, *, unconfirmed_calls=()) -> None:
        """The fake's explicit history is already its canonical current view."""

    def take_boundary_input(self):
        boundary = super().take_boundary_input()
        if boundary.steering is not None:
            self._taken_inputs.add(boundary.steering.id)
        return boundary

    def pending_input_ready(self):
        return bool(self._steering or self._taken_inputs)

    def settle(self, steering, delivery):
        self._taken_inputs.discard(steering.id)
        super().settle(steering, delivery)

    def traced(self, kind: str) -> list[dict]:
        """Return the fields of each trace of ``kind``, in order."""
        return [fields for each, fields in self.traces if each == kind]


class FakeSession:
    """A ``HarnessSession``: what the run sends is recorded; the test ends prompts and puts events in the mailbox."""

    def __init__(self, mailbox: asyncio.Queue, number: int = 1, closes: bool = False):
        self.id = f"session-{number}"
        self.mailbox = mailbox
        self.sent: list[tuple[int, str, str]] = []
        self.cancels = 0
        self.retired = False
        # Whether retiring it sends a close: its agent advertises one.
        self.closes = closes
        # Set by a test: the agent ended the session while its process runs on.
        self.lost = False
        self._numbers = itertools.count(1)
        self._outstanding: set[int] = set()
        self._ended: dict[int, asyncio.Event] = {}
        self.capabilities = HarnessCapabilities()
        self.binding = SessionBinding("fake-connection", self.id, "acp", 1, "fake", "worker")
        self._states: dict[int, PromptState] = {}
        self._terminal_callbacks: dict[int, dict[object, Callable[[PromptEnded], None]]] = {}
        self.reject_next_prompt = False
        self.hold_next_prompt = False
        self.dispatch_pending = None

    @property
    def outstanding(self) -> frozenset[int]:
        return frozenset(self._outstanding)

    @property
    def alive(self) -> bool:
        return not (self.retired or self.lost)

    @property
    def quiescent(self) -> bool:
        return not self._outstanding

    def prompt(self, text: str, *, may_dispatch=None) -> int:
        if self.reject_next_prompt:
            self.reject_next_prompt = False
            return self._send("prompt", text, lambda: False)
        return self._send("prompt", text, may_dispatch)

    def prompt_state(self, prompt: int) -> PromptState:
        return self._states[prompt]

    def on_prompt_terminal(self, prompt: int, callback: Callable[[PromptEnded], None]) -> Callable[[], None]:
        if terminal := self.prompt_state(prompt).terminal:
            return asyncio.get_running_loop().call_soon(callback, terminal).cancel
        token = object()
        callbacks = self._terminal_callbacks.setdefault(prompt, {})
        callbacks[token] = callback
        return lambda: callbacks.pop(token, None)

    def _send(self, kind: str, text: str, may_dispatch=None) -> int:
        number = next(self._numbers)
        self._outstanding.add(number)
        self._ended[number] = asyncio.Event()
        invocation_id = f"fake:{self.id}:{number}"
        self._states[number] = PromptState(invocation_id)
        if self.hold_next_prompt:
            self.hold_next_prompt = False
            self.dispatch_pending = lambda: self._dispatch(number, kind, text, may_dispatch)
        else:
            self._dispatch(number, kind, text, may_dispatch)
        return number

    def _dispatch(self, number: int, kind: str, text: str, may_dispatch) -> None:
        self.dispatch_pending = None
        if may_dispatch is not None and not may_dispatch():
            self.end(number, error="fenced before native dispatch", dispatch="not_dispatched")
            return
        self.sent.append((number, kind, text))
        self._states[number].phase, self._states[number].dispatched = "dispatched", True
        self.mailbox.put_nowait(PromptDispatched(number, self._states[number].invocation_id))

    async def cancel(self) -> CancelDispatch:
        if not self._outstanding:
            return "not_dispatched"
        self.cancels += 1
        return "dispatched"

    async def ended(self, prompt: int) -> None:
        event = self._ended.get(prompt)
        if event is not None:
            await event.wait()

    async def idle(self) -> None:
        while self._outstanding:
            await asyncio.sleep(0.01)

    def retire(self) -> bool:
        """Retire it; a close goes out only where its agent advertises one (``closes``)."""
        self.retired = True
        return self.closes

    def end(
        self,
        prompt: int,
        stop: str | None = "end_turn",
        usage: dict | None = None,
        error: str | None = None,
        invocation_usage: dict | None = None,
        completion_calls: int | None = None,
        dispatch: str = "dispatched",
        terminal_confirmed: bool = True,
    ):
        self._outstanding.discard(prompt)
        ended = PromptEnded(
            prompt,
            stop,
            usage,
            error,
            completion_calls=completion_calls,
            invocation_usage=invocation_usage,
            invocation_id=self._states[prompt].invocation_id,
            dispatch=dispatch,
            terminal_confirmed=terminal_confirmed,
        )
        self._states[prompt].phase, self._states[prompt].terminal = "ended", ended
        self.mailbox.put_nowait(ended)
        self._ended.pop(prompt).set()
        for callback in self._terminal_callbacks.pop(prompt, {}).values():
            asyncio.get_running_loop().call_soon(callback, ended)

    def say(self, message_id: str, *chunks: str, thought: bool = True) -> None:
        if thought:
            self.mailbox.put_nowait(ThoughtChunk(message_id))
        for chunk in chunks:
            self.mailbox.put_nowait(MessageChunk(message_id, chunk))

    def answer(self, prompt: int, message_id: str, *chunks: str, **usage) -> None:
        """Report the assistant's text and successful terminal for one prompt."""
        self.say(message_id, *chunks)
        self.end(prompt, **usage)

    def put(self, event: Any) -> None:
        self.mailbox.put_nowait(event)

    def replay(self, update: dict, server: str = "client") -> None:
        """Put the event a recorded Hermes update carries, read as the Hermes agent class reads it."""
        parsed = SessionUpdates(hermes(), server).read(update)
        if parsed is not None:
            self.mailbox.put_nowait(parsed)

    def texts(self, kind: str) -> list[str]:
        return [text for _, sent_kind, text in self.sent if sent_kind == kind]

    def last_prompt(self) -> int:
        return self.sent[-1][0]


class FakeClient:
    def __init__(self):
        self.sessions: list[FakeSession] = []
        self.servers: list[McpServer] = []
        self.folders: list[Path] = []
        self.alive = True
        self._lost = None
        self.capabilities = HarnessCapabilities()
        # Whether its agent closes each session it retires.
        self.closes = False

    def on_lost(self, callback):
        self._lost = callback

    def lose(self):
        self.alive = False
        if self._lost is not None:
            callback, self._lost = self._lost, None
            callback()

    async def new_session(self, cwd: Path, server: McpServer, mailbox: asyncio.Queue, *, role="worker") -> FakeSession:
        session = FakeSession(mailbox, len(self.sessions) + 1, self.closes)
        session.capabilities = self.capabilities
        self.sessions.append(session)
        self.servers.append(server)
        self.folders.append(cwd)
        return self.sessions[-1]

    async def close(self) -> None:
        self.alive = False
        self._lost = None

    async def wait_closed(self) -> NativeCleanup:
        return NativeCleanup("runtime", True, True)


class FakeRuntime:
    def __init__(self):
        self.client = FakeClient()
        self.closed = False
        self.places = 0
        self.folder = scratch("work-")
        self.cleanup_receipt = NativeCleanup("connection", False, False)
        self._names: dict[str, int] = {}

    def leave(self) -> None:
        self.places -= 1

    def server_name(self, prefix: str) -> str:
        self._names[prefix] = self._names.get(prefix, 0) + 1
        return f"{prefix}{self._names[prefix]}"

    def session_folder(self, name: str) -> Path:
        folder = self.folder / "sessions" / name
        folder.mkdir(parents=True)
        return folder

    async def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> NativeCleanup:
        self.cleanup_receipt = NativeCleanup("runtime", True, True)
        return self.cleanup_receipt


class FakeBridge:
    """The bridge's door book with no HTTP: opening a door counts as the runtime listing its tools (ready)."""

    def __init__(self, *, lists: bool = True):
        self.doors: dict[str, Door] = {}
        self.closed: list[tuple[Door, str]] = []
        self.lists = lists

    def open(self, door: Door) -> McpServer:
        self.doors[door.token] = door
        if self.lists:
            door.listed.set()
        return McpServer(door.name, "http://bridge.test/mcp", door.token)

    def close(self, door: Door, text: str) -> None:
        self.closed.append((door, text))
        door.retire(text)

    async def forget(self, door: Door) -> None:
        self.doors.pop(door.token, None)

    async def start(self) -> None:
        pass


class FakeHost:
    """The adapter as a worker run and a conductor see it: settings, renderer, bridge, tools, roles, runtimes."""

    def __init__(self, harness: HarnessSettings | None = None, *, tools=(), bridge: FakeBridge | None = None):
        self.settings = harness or settings()
        self.renderer = Renderer(self.settings.prompts)
        self.bridge = bridge or FakeBridge()
        self.tools = tuple(tools)
        self.vocabulary = vocabulary()
        self.max_running = self.settings.max_running
        self.workers = Role("workers", "w")
        self.conductor_role = Role("conductor", "c")
        self.runtime = FakeRuntime()
        self.runtime.client.capabilities = self.settings.agent.capabilities
        self.closed = False
        self.pool = SessionPool(self.max_running)
        self._doors = set()
        self.retirements = Retirements()

    async def shared(self, role: Role) -> FakeRuntime:
        if self.closed:
            raise RuntimeError("The harness session is closing")
        self.runtime.places += 1
        return self.runtime

    def take_place(self, runtime: FakeRuntime) -> bool:
        limit = self.settings.turns_per_process
        if (limit is not None and runtime.places >= limit) or not runtime.client.alive:
            return False
        runtime.places += 1
        return True

    def idle(self) -> list[FakeSession]:
        """Return the pooled sessions, idle longest first."""
        return [kept.session for kept in self.pool.idle]

    # The adapter's own methods, so that a session is pooled, tried and taken as the adapter does.
    candidates = HarnessAdapter.candidates
    own_door = HarnessAdapter.own_door
    take_kept = HarnessAdapter.take_kept
    keep = HarnessAdapter.keep
