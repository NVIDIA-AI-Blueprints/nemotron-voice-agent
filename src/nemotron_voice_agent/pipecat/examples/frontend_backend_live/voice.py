# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One call's voice: which run of the talker each one is, what its decision does, and what the backend sends."""

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import pairwise
from math import isfinite
from typing import TYPE_CHECKING, ClassVar
from weakref import WeakKeyDictionary

from loguru import logger
from pipecat.frames.frames import (
    InterruptionFrame,
    LLMContextAssistantTimestampFrame,
    LLMContextUserTurnFrame,
    LLMMessagesAppendFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext, standard_message_text
from pipecat.utils.context.llm_context_summarization import LLMContextSummarizationUtil

from nemotron_voice_agent.core.fbl_decision import (
    ACTIONS,
    UNUSABLE,
    CallSpec,
    TalkerDecision,
    after_failure,
    floored,
    speech_hold_change,
)
from nemotron_voice_agent.core.fbl_delegations import DelegationReader, ReadyResult
from nemotron_voice_agent.core.fbl_display import NullDisplay
from nemotron_voice_agent.core.fbl_requests import (
    CALL_FIELDS,
    Layout,
    fit_answer_prefix,
    message_tokens,
    missing_caller_request,
    projected_caller_requests,
    routing_question_context,
)
from nemotron_voice_agent.core.fbl_schedule import (
    RelayScope,
    continuation_predecessors,
    earlier_results,
    held_for_updates,
    ready_batch,
    ready_source_outcome,
    relay_scope,
    writer_related_sources,
)
from nemotron_voice_agent.core.fbl_text_decision import (
    WORDING_FAILED,
    TextRouting,
    apply_worded_route,
    routing_state,
    wording_instruction,
)
from nemotron_voice_agent.core.fbl_worknote import ProgressKey, ProgressSource, WorkNote
from nemotron_voice_agent.core.ids import approx_tokens
from nemotron_voice_agent.core.observe import log_observation
from nemotron_voice_agent.core.work_provenance import Attribution
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.handoffs import Acknowledgements, HandOffs
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.heard_log import HeardLog
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.media.silent_lines import PLAYBACK_KEY
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.spoken import Line, LineKind, Outcome, SpokenLines
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.talker import (
    WRITER_SPEC,
    WRITER_TEXT,
    TalkerCall,
    ToolCalls,
    relay_line,
)

if TYPE_CHECKING:
    from pipecat.pipeline.worker import PipelineWorker
    from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator, LLMUserAggregator

    from nemotron_voice_agent.core.delegation_contract import DelegationPort, SettleCallerTurn
    from nemotron_voice_agent.core.fbl_decision_models import TextDecisionEndpoint
    from nemotron_voice_agent.core.fbl_display import DisplaySink
    from nemotron_voice_agent.core.fbl_prompts import FixedLines, PromptSet
    from nemotron_voice_agent.core.fbl_requests import Request
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.config_manager.schema import LiveConfig
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.spoken import Playback
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.talker import RoutingFormat, TalkerChat


@dataclass(frozen=True)
class Kind:
    """What a message of the talker's context is to the talker, and how its calls read it."""

    name: str
    role: str
    reference: bool = False
    turn: bool = False


CALLER = Kind("caller", "user", turn=True)
SPOKEN = Kind("spoken", "assistant")
HANDOFF = Kind("handoff", "assistant")
CALL = Kind("call", "assistant")
CALL_RESULT = Kind("call_result", "tool")
RESULT = Kind("result", "user", reference=True)
APP_CONTEXT = Kind("app_context", "user", reference=True)
TYPED = Kind("typed", "user", reference=True)
# What the aggregators write, by role; any other message the voice did not write is a note no call reads.
WRITTEN = {"user": CALLER, "assistant": SPOKEN, "tool": CALL_RESULT}


@dataclass(frozen=True)
class Greeting(ReadyResult):
    """The one-time greeting instructions and the fixed greeting used if wording fails."""

    fallback: str

    @property
    def unworded(self) -> str:
        """The fallback line."""
        return self.fallback


@dataclass(frozen=True)
class NamedNotice(ReadyResult):
    """A notice whose writer sees its request, with the original fixed line as fallback."""

    fallback: str

    @property
    def unworded(self) -> str:
        """The original notice when its single wording call cannot supply a line."""
        return self.fallback


@dataclass(eq=False)
class Owed:
    """Something to say, with an optional reference message to retain alongside the spoken line."""

    said: ReadyResult
    kind: LineKind
    message: dict | None = None
    answers: bool = False

    @property
    def worded(self) -> bool:
        """Whether it is worded by the relay, rather than said as written."""
        return not self.said.verbatim and (self.message is not None or isinstance(self.said, Greeting))

    @property
    def individual_playback(self) -> bool:
        """Whether this answer needs its own playback receipt."""
        attribution = self.said.attribution
        return self.answers and attribution is not None and attribution.individual_playback


@dataclass(frozen=True)
class UnfinishedWording:
    """An interrupted draft section and the words still owed from it."""

    line: Line
    original: str
    remaining: str
    items: tuple[Owed, ...]


@dataclass(frozen=True)
class Turnover:
    """The end of a delegation, or its handover to ``taker``, applied in its turn."""

    delegation_id: str
    taker: str | None = None
    branch_ref: str | None = field(default=None, kw_only=True)


LINE_KIND_ORDER = (LineKind.RESULT, LineKind.COMMENTARY, LineKind.NOTICE)


@dataclass
class Routing:
    """A routing call: a decision on the caller's undecided turns, an instruction, or a caller turn with no words."""

    covers: tuple[dict, ...]
    request: str
    work_open: bool
    selected: TalkerDecision | None = None
    note: str = ""

    streams: ClassVar[bool] = True

    def cut_by_result(self) -> bool:
        """Return whether a result cuts it: only a decision on caller turns reads the work note a result changes."""
        return bool(self.covers)

    def moved(self, voice: Voice) -> bool:
        """Return ``False``: only a result cuts a decision."""
        return False

    def holds(self, delegation_id: str) -> bool:
        """Return ``False``: it words no item."""
        return False

    def finished(self, voice: Voice, call: TalkerCall, decision: TalkerDecision | None) -> str:
        """Carry the decision out; a hand-off reserves its work-note entry with nothing awaited before it."""
        if self.selected is not None:
            if call.said:
                decision = replace(decision, diagnostics={**decision.diagnostics, **self.selected.diagnostics})
            else:
                decision = apply_worded_route(self.selected, decision, apology=voice.lines.apology)
        recovery = decision.diagnostics.get("recovery")
        routing_failed = recovery in UNUSABLE or recovery == WORDING_FAILED
        if call.said:
            decision = TalkerDecision("speak", call.said, decision.diagnostics)
        else:
            decision = floored(decision, work_open=self.work_open, holding=voice.lines.holding)
        voice.decided_by(self)
        voice.observe("talker.completed", action=decision.action, **decision.diagnostics)
        if voice._text_routing is not None:
            voice._text_routing.record_talker(voice._text_turns(self), decision)
        return voice._apply_routing(self, call, decision, routing_failed=routing_failed)

    def dropped(self, voice: Voice) -> None:
        """Leave its turns for the run the result brings, which decides them with the result in view."""
        voice.observe("talker.cut_off")

    def cancelled(self, voice: Voice, call: TalkerCall) -> None:
        """Leave its turns undecided, unless its words went to speech."""
        if call.said:
            voice.decided_by(self)
            voice._settle_caller_turns(self.covers)

    def failed(self, voice: Voice, call: TalkerCall) -> bool:
        """Settle the turn and handle a current selection before its snapshot can change."""
        if self.selected is not None and (call.cut or voice.floor.caller_speaking) and not call.said:
            self.dropped(voice)
            return False
        voice.decided_by(self)
        if call.said:
            voice._settle_caller_turns(self.covers, routing_failed=True)
            return False
        if self.selected is not None:
            self.recover(voice)
            return False
        return True

    def recover(self, voice: Voice) -> None:
        """Keep the failed turn at the frontend while work is open; otherwise delegate without a lead-in."""
        decision = after_failure({"recovery": "talker_failed"}, work_open=self.work_open, holding=voice.lines.holding)
        if self.selected is not None:
            decision = floored(
                apply_worded_route(self.selected, decision, apology=voice.lines.apology),
                work_open=self.work_open,
                holding=voice.lines.holding,
            )
        if voice._text_routing is not None:
            voice._text_routing.record_talker(voice._text_turns(self), decision)
        voice._apply_routing(self, None, decision, routing_failed=True)


@dataclass
class Relay:
    """A relay: what is owed, worded into one line with the writer's rules."""

    batch: tuple[Owed, ...]
    stamp: tuple
    queued_before: tuple[Owed | Turnover, ...] = ()

    def cut_by_result(self) -> bool:
        """Check for a compatible result once it enters the queue."""
        return False

    def moved(self, voice: Voice) -> bool:
        """Return whether the first batch or the evidence it uses changed."""
        batch = voice._ready_batch(voice._with_owed(self.batch, self.queued_before))
        if batch != self.batch:
            batch = voice._fit_batch(batch)
        return batch != self.batch or voice._stamp(self.batch) != self.stamp

    def holds(self, delegation_id: str) -> bool:
        """Return whether it words an item of ``delegation_id``, whose end or handover then waits for its re-word."""
        return any(item.worded and item.said.delegation_id == delegation_id for item in self.batch)

    def delivered(self, voice: Voice, decision: TalkerDecision | None) -> Line | None:
        """Honor valid wording or omission; on failure consider raw fallback independently per item."""
        words = relay_line(decision)
        if words is None:
            return voice.relay_fallback(self.batch, queued_before=self.queued_before)
        words = words.strip()
        if not words:
            voice.delivered(tuple(item for item in self.batch if item.worded), "")
            fixed = tuple(item for item in self.batch if not item.worded)
            if not fixed:
                return None
            return voice.guard_presentation(voice.delivered(fixed, ""), fixed, queued_before=self.queued_before)
        return voice.guard_presentation(
            voice.delivered(self.batch, words), self.batch, queued_before=self.queued_before
        )

    def finished(self, voice: Voice, call: TalkerCall, decision: TalkerDecision | None) -> str:
        """Return the worded line, or the items as written when it fails the checks; nothing once it moved."""
        if call.said:
            voice.finish_writer_stream(call, relay_line(decision) if not call.cut else None)
            return ""
        if self.moved(voice):
            self.dropped(voice)
            return ""
        delivered = self.delivered(voice, decision)
        return voice.hand(delivered) if delivered else ""

    def dropped(self, voice: Voice) -> None:
        """Return the batch to its place among the queued replies."""
        voice.owe_again(self.batch, queued_before=self.queued_before)

    def cancelled(self, voice: Voice, call: TalkerCall) -> None:
        """Owe its items again."""
        if not call.said:
            self.dropped(voice)

    def failed(self, voice: Voice, call: TalkerCall) -> bool:
        """Allow raw fallback while the Writer has released no draft speech."""
        return not call.said

    def recover(self, voice: Voice) -> None:
        """Recheck the current source frontier before any raw fallback; make no further model call."""
        line = voice.relay_fallback(self.batch, fixed_current=not self.moved(voice), queued_before=self.queued_before)
        if line is not None:
            voice.say(line)


@dataclass
class Progress:
    """One progress line from a frozen batch of quiet jobs' backend evidence."""

    sources: tuple[ProgressSource, ...]
    version: int
    check_in_turn: int | None = None

    streams: ClassVar[bool] = False

    def cut_by_result(self) -> bool:
        """Return ``True``: a result moves what the line is about."""
        return self.check_in_turn is None

    def moved(self, voice: Voice) -> bool:
        """Return whether a new item or the voice's version moved since it was offered."""
        if self.check_in_turn is not None:
            return (
                voice._speech_hold_since is None
                or voice.floor.caller_starts != self.check_in_turn
                or voice.floor.caller_speaking
                or voice._deciding()
            )
        return (
            voice.version != self.version
            or voice._progress_blocked_by_owed_reply()
            or not voice.worknote.progress_current(self.sources)
        )

    def holds(self, delegation_id: str) -> bool:
        """Return ``False``: it words no item."""
        return False

    def finished(self, voice: Voice, call: TalkerCall, decision: TalkerDecision | None) -> str:
        """Say the line only if nothing moved while it was worded; its news is taken either way then."""
        ids = tuple(dict.fromkeys(source.id for source in self.sources))
        if self.moved(voice):
            voice.observe("progress.dropped", delegations=list(ids))
            return ""
        voice.worknote.progress_worded(self.sources)
        text = (relay_line(decision) or "").strip()
        refs = frozenset(source.branch_ref for source in self.sources if source.branch_ref is not None)
        if not text:
            voice.observe("progress.silent", delegations=list(ids))
            return ""
        if len(self.sources) == 1:
            source = self.sources[0]
            request = voice.worknote.entries.get(source.id)
            if request is not None and voice.spoken.heard_handoff(text, source.id, source.branch_ref, request.parts):
                voice.observe("progress.repeated_handoff", delegation_id=source.id)
                return ""
        voice.observe("progress.said", delegations=list(ids))
        return voice.hand(Line(LineKind.STATUS, text, ids, tells=ids, again=False, work_refs=refs, work_tells=refs))

    def dropped(self, voice: Voice) -> None:
        """Keep its news for the next quiet spell."""
        voice.observe("progress.dropped", delegations=[source.id for source in self.sources])

    def cancelled(self, voice: Voice, call: TalkerCall) -> None:
        """Do nothing: a progress line holds no fact to keep."""

    def failed(self, voice: Voice, call: TalkerCall) -> bool:
        """Return ``False``: nothing is said."""
        return False

    def recover(self, voice: Voice) -> None:
        """Do nothing."""


@dataclass
class Saying:
    """A line said with no model call: a lead-in, a fixed line, a line said once more."""

    line: Line

    streams: ClassVar[bool] = False

    def cut_by_result(self) -> bool:
        """Return ``False``: it asks no model."""
        return False

    def moved(self, voice: Voice) -> bool:
        """Return ``False``: it asks no model."""
        return False

    def holds(self, delegation_id: str) -> bool:
        """Return ``False``: what it says is delivered already."""
        return False

    def finished(self, voice: Voice, call: TalkerCall, decision: TalkerDecision | None) -> str:
        """Hand the line to speech."""
        return voice.hand(self.line)

    def dropped(self, voice: Voice) -> None:
        """Do nothing: it is never cut."""

    def cancelled(self, voice: Voice, call: TalkerCall) -> None:
        """Do nothing: the cut that cancelled it settles it as not heard."""

    def failed(self, voice: Voice, call: TalkerCall) -> bool:
        """Return ``False``: it sends no request."""
        return False

    def recover(self, voice: Voice) -> None:
        """Do nothing."""


class Floor:
    """When the caller speaks, and how long the voice has been idle."""

    def __init__(self, clock: Callable[[], float]):
        """Start idle, with the caller silent."""
        self.clock = clock
        self.caller_speaking = False
        self.caller_starts = 0
        self.idle = True
        self.idle_since = clock()
        self._changed = asyncio.Event()

    def caller(self, speaking: bool) -> None:
        """Note that the caller started or stopped speaking."""
        self.caller_speaking = speaking
        self.caller_starts += speaking
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()

    def settle(self, idle: bool) -> None:
        """Note whether the voice is idle now: the caller silent, no call running, nothing in flight or due."""
        if idle and not self.idle:
            self.idle_since = self.clock()
        self.idle = idle

    async def wait_caller_silent(self) -> None:
        """Return once the caller is silent: at once when they are."""
        while self.caller_speaking:
            await self._changed.wait()


@dataclass(eq=False)
class EarlyLine:
    """A relay's request and decision while it is worded out of band."""

    call: TalkerCall
    messages: list[dict]
    task: asyncio.Task | None = None
    decision: TalkerDecision | None = None
    completed: bool = False
    claimed: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def plan(self) -> Relay:
        """The selected relay for this request."""
        return self.call.plan

    def cut(self) -> None:
        """Stop the wording if it is still under way."""
        if self.task is not None:
            self.task.cancel()


@dataclass(frozen=True)
class PresentationGuard:
    """A queued line's original items and context; never retained as an instruction to replay speech."""

    batch: tuple[Owed, ...]
    stamp: tuple
    input_stamp: tuple
    fallback_reason: str | None = None
    handed: bool = False
    omitted: tuple[Owed, ...] = ()
    queued_before: tuple[Owed | Turnover, ...] = ()


def _logged_crash(task: asyncio.Task) -> None:
    """Log a background task that stopped on an error, which its close only gathers."""
    if not task.cancelled() and task.exception() is not None:
        logger.opt(exception=task.exception()).error(f"{task.get_name()} stopped on an error")


class Voice:
    """One call's voice: chooses each run of the talker and acts on its decision; says what the backend sends."""

    def __init__(
        self,
        *,
        config: LiveConfig,
        prompts: PromptSet,
        lines: FixedLines,
        empty_turn_note: str,
        delegation: DelegationPort,
        item_text: Callable[[dict], str],
        display: DisplaySink | None = None,
        preset_routing: str = "",
        text_decision: TextDecisionEndpoint | None = None,
        observe: Callable[..., None] = log_observation,
        clock: Callable[[], float] = time.monotonic,
    ):
        """Wire the call's records and its delegation part; the talker is bound by :meth:`bind`."""
        self.config, self.prompts, self.lines, self.delegation = config, prompts, lines, delegation
        self.empty_turn_note, self.observe, self.clock = empty_turn_note, observe, clock
        self.layout = Layout(prompts, preset_routing=preset_routing)
        self.display = display or NullDisplay()
        self.routing_spec = CallSpec("talker", ACTIONS, prompts.call_hints.talker, prompts.call_hints.lead_in)
        self._text_routing = TextRouting(text_decision, observe) if text_decision else None
        self.actions: dict[str, Callable[[Routing, TalkerCall | None, TalkerDecision], str]] = {
            "speak": self._spoke,
            "delegate": self._delegated,
            "wait": self._waited,
        }
        self.floor = Floor(clock)
        self.worknote = WorkNote(prompts, tracks=delegation.reports_events, clock=clock, observe=observe)
        self.heard_log = HeardLog(prompts)
        self.spoken = SpokenLines(self, observe=observe, audio_recorded=self._record_playback)
        self.acknowledgements = Acknowledgements(self.floor, self._lead_in, observe=observe)
        self.handoffs = HandOffs(
            delegation,
            self.heard_log,
            self.worknote,
            self.display,
            self.acknowledgements,
            refused=lambda: self.notice(None, lines.refusal),
            observe=observe,
        )
        self.reader = DelegationReader(
            self.worknote,
            self,
            self.display,
            lines,
            display_label=config.display_label,
            app_wait_seconds=config.delegation.app_wait_seconds,
            client_tool_timeout_seconds=config.client_tool_timeout_seconds,
            item_text=item_text,
            observe=observe,
            outcome_arrived=self.acknowledgements.drop,
        )
        self.worknote.on_answer = self.result_arrived
        self.talker: TalkerChat | None = None
        self.routing_format: RoutingFormat | None = None
        self.context: LLMContext | None = None
        self.instructions: list[str] = []
        self.seed_roles: list[str] = []
        self.kinds: dict[int, tuple[dict, Kind]] = {}
        self.spoken_messages: dict[int, Line] = {}
        self.decided: dict[int, dict] = {}
        self._pending_caller_turns: dict[int, SettleCallerTurn] = {}
        self._awaiting_input = 0
        self.input_delivery: dict[int, dict] = {}
        self.noted: dict[int, tuple[dict, int | None]] = {}
        self.unsaid: set[int] = set()
        self.sent: list[dict] = []
        self._writes: list[dict] = []
        self.owed: deque[Owed | Turnover] = deque()
        self._interrupted_until_caller: dict[Owed, Line] = {}
        self._incomplete_writer_items: set[Owed] = set()
        self._writer_turn = 0
        self.early: EarlyLine | None = None
        self._wording_changed: asyncio.Future[None] | None = None
        self.waiting_lines: deque[Line] = deque()
        self._presentation_guards: WeakKeyDictionary[Line, PresentationGuard] = WeakKeyDictionary()
        self.lead_ins: dict[str, Line] = {}
        self.instruction_due = False
        self.progress_due: tuple[str | ProgressKey, ...] | None = None
        self.call: TalkerCall | None = None
        self.failures: deque[TalkerCall] = deque()
        self.responses = 0
        self.run_requested = False
        self.version = 0
        self._offered_at = float("-inf")
        self._made = 0
        self._tasks: set[asyncio.Task] = set()
        self._quiet_task: asyncio.Task | None = None
        self._speech_hold_since: float | None = None
        self._speech_check_in_at: float | None = None
        self._speech_check_in_timer: asyncio.TimerHandle | None = None
        self._closed = False
        self._attachment_snapshot: dict | None = None
        delegation.listen(self.reader)

    def seed(self, messages: Sequence[dict]) -> list[dict]:
        """Take the host's seed: its system and developer texts are the instructions; the rest starts the context.

        Instructions stay out of the context, so the bound never drops them; a labeled user message is reference data.
        """
        conversation = []
        labels = {self.prompts.result_label: RESULT, self.prompts.context_label: APP_CONTEXT}
        for message in messages:
            text = standard_message_text(message)
            if message.get("role") in ("system", "developer"):
                self.instructions.append(text)
                self.seed_roles.append(message["role"])
                continue
            kind = next((kind for label, kind in labels.items() if text.startswith(label)), None)
            if message.get("role") == "user" and kind is not None:
                message = {**message, "role": "developer"}
                self._register(message, kind)
            conversation.append(message)
            self.decided[id(message)] = message
        return conversation

    def show(self, display: DisplaySink) -> None:
        """Show each delegation on ``display``, a sink made once the pipeline's worker is built."""
        self.display = self.reader.display = self.handoffs.display = display

    def bind(self, talker: TalkerChat, context: LLMContext) -> None:
        """Run ``talker`` on ``context``; a routing call asks in the talker's routing format, framed in its texts."""
        self.talker, self.context = talker, context
        self.routing_format = talker.routing_format(self.prompts)
        self.layout.routing_texts = self.routing_format.routing_texts(self.prompts)
        talker.bind(self)

    def start(self) -> None:
        """Start the quiet task that offers progress lines, once; the host that built the voice starts it."""
        progress_after = self.config.delegation.progress_after_seconds
        if self._quiet_task is None and progress_after is not None:
            self._quiet_task = asyncio.create_task(self._quiet(progress_after), name="delegation-progress")
            self._quiet_task.add_done_callback(_logged_crash)

    async def close(self) -> None:
        """Ignore later delegation events, drop what waits to be said, and stop every task. Safe twice."""
        self._closed = True
        self._cancel_speech_check_in()
        self.reader.close()
        self.acknowledgements.drop_all()
        self.handoffs.close()
        for settle in self._pending_caller_turns.values():
            settle()
        self._pending_caller_turns.clear()
        early, self.early = self.early, None
        if early is not None:
            early.cut()
        tasks = [*self._tasks, *([self._quiet_task] if self._quiet_task else [])]
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._text_routing is not None:
            await self._text_routing.aclose()
        self.owed.clear()
        self.waiting_lines.clear()
        self._presentation_guards.clear()

    def _register(self, message: dict, kind: Kind) -> None:
        self.kinds[id(message)] = (message, kind)

    def kind_of(self, message: dict) -> Kind | None:
        """Return what a context message is: one the voice wrote, one an aggregator wrote, or ``None`` for a note."""
        registered = self.kinds.get(id(message))
        if registered is not None and registered[0] is message:
            return registered[1]
        if message.get("tool_calls"):
            return CALL
        return WRITTEN.get(message.get("role"))

    @staticmethod
    def as_read(message: dict, kind: Kind) -> dict:
        """Return ``message`` as the talker's calls read it: its kind's role, its text, and a tool call's fields."""
        fields = {name: message[name] for name in CALL_FIELDS if name in message}
        return {"role": kind.role, "content": standard_message_text(message), **fields}

    def conversation(self, *, routing: bool = False) -> list[dict]:
        """Return a view of what the talker's calls read, each message with its kind; it changes nothing.

        With ``routing``, omit raw worker results as the routing call does.
        """
        history = []
        for message in self._read(exclude=self._routing_exclude() if routing else frozenset()):
            kind = self.kind_of(message)
            read = self.as_read(message, kind)
            history.append({**read, "kind": (SPOKEN if kind is HANDOFF else kind).name})
        return history

    def context_tokens(self) -> int:
        """Estimate a routing request from the current context without compacting it."""
        request = self._routing_request(self._undecided())
        messages = request.messages(self._read(exclude=self._routing_exclude()))
        return LLMContextSummarizationUtil.estimate_context_tokens(LLMContext(messages))

    def export_attachment(self, max_items: int) -> tuple[dict, Iterator[tuple[int, dict]]]:
        """Collect private reconnect evidence without forwarding work or speech."""
        flights = list(self.spoken.in_flight_lines())
        in_flight = {line.number for line in flights}
        pending = [
            *self.owed,
            *getattr(getattr(self.call, "plan", None), "batch", ()),
            *(item for line in self.waiting_lines for item in line.items),
        ]
        uncertain = dict.fromkeys(
            [
                *(line.text for line in flights if line.text),
                *(item.said.speak for item in pending if hasattr(item, "said") and item.said.speak),
                *(line.text for line in self.waiting_lines if line.text),
            ]
        )
        if self.context is not None:
            self._settle_results(self.context)
        messages = []
        for message in self._read():
            kind = self.kind_of(message)
            identity = id(message)
            noted = self.noted.get(identity)
            messages.append(
                {
                    "content": standard_message_text(message),
                    "kind": kind.name,
                    "decided": identity in self.decided,
                    "noted": noted is not None,
                    **({"caller_note_seq": noted[1]} if noted is not None and noted[1] is not None else {}),
                    "delivery": self.input_delivery.get(identity),
                    "call_fields": {key: message[key] for key in CALL_FIELDS if key in message},
                }
            )
        playback, rows = self.spoken.export_attachment(flights)
        return {
            "response_number": max(
                [self.responses, *in_flight, *(entry.line or 0 for entry in self.heard_log.entries)]
            ),
            "instructions": list(self.instructions),
            "instruction_due": self.instruction_due,
            **(
                {"speech_hold": {"since": self._speech_hold_since, "check_in_at": self._speech_check_in_at}}
                if self._speech_hold_since is not None
                else {}
            ),
            "seed_roles": list(self.seed_roles),
            "messages": messages,
            "uncertain": list(uncertain)[-max_items:],
            "progress": self.worknote.attachment_progress(),
            **self.heard_log.export_attachment(in_flight, max_items),
            **playback,
        }, rows

    def restore_attachment(self, snapshot: dict) -> None:
        """Restore context behind the attachment fence, without rerunning caller requests."""
        if self.call is not None or self.spoken.in_flight() or self.owed:
            raise ValueError("Frontend attachment restore requires a fresh voice")
        response_number = snapshot.get("response_number", 0)
        if type(response_number) is not int or response_number < 0:
            raise ValueError("Invalid frontend attachment response number")
        kinds = {kind.name: kind for kind in (CALLER, SPOKEN, HANDOFF, CALL, CALL_RESULT, RESULT, APP_CONTEXT, TYPED)}
        self.instructions = list(snapshot["instructions"])
        self.seed_roles = list(snapshot["seed_roles"])
        messages = []
        for item in snapshot["messages"]:
            kind = kinds[item["kind"]]
            message = {"role": kind.role, "content": item["content"], **item.get("call_fields", {})}
            self._register(message, kind)
            messages.append(message)
            delivery = item.get("delivery")
            if delivery is not None:
                self.input_delivery[id(message)] = dict(delivery)
            pending = not item.get("decided", True) or delivery and delivery.get("state") == "never_forwarded"
            if not pending:
                self.decided[id(message)] = message
            if item.get("noted", False):
                sequence = item.get("caller_note_seq")
                self.noted[id(message)] = (message, sequence if type(sequence) is int else None)
        if snapshot.get("messages_omitted"):
            omitted = {"role": APP_CONTEXT.role, "content": self.heard_log.words.omitted}
            if not any(self.kind_of(message) is APP_CONTEXT and message == omitted for message in messages):
                self._register(omitted, APP_CONTEXT)
                messages.insert(0, omitted)
        if snapshot["uncertain"]:
            note = self.prompts.reconnect_note().format(text="\n".join(snapshot["uncertain"]))
            message = {"role": "developer", "content": self.prompts.context_label + note}
            self._register(message, APP_CONTEXT)
            messages.append(message)
        uncertain_inputs = [
            row
            for row in snapshot["messages"]
            if row.get("delivery") and row["delivery"].get("state") in {"unknown", "attempted"}
        ]
        if uncertain_inputs:
            message = {"role": "developer", "content": json.dumps({"private_input_delivery": uncertain_inputs})}
            self._register(message, APP_CONTEXT)
            messages.append(message)
        present_results = {message.get("tool_call_id") for message in messages}
        paired = []
        for message in messages:
            paired.append(message)
            for call in message.get("tool_calls", ()):
                if call["id"] not in present_results:
                    placeholder = {"role": "tool", "tool_call_id": call["id"], "content": '{"status": "unknown"}'}
                    self._register(placeholder, CALL_RESULT)
                    paired.append(placeholder)
        self.context.set_messages(paired)
        self.instruction_due = bool(snapshot.get("instruction_due", False))
        if (hold := snapshot.get("speech_hold")) is not None:
            if not isinstance(hold, dict) or set(hold) != {"since", "check_in_at"}:
                raise ValueError("Invalid speech hold in frontend attachment")
            since, check_in_at = hold["since"], hold["check_in_at"]
            if type(since) not in (int, float) or not isfinite(since) or since > self.clock():
                raise ValueError("Invalid speech hold in frontend attachment")
            if check_in_at is not None and (
                type(check_in_at) not in (int, float) or not isfinite(check_in_at) or check_in_at < since
            ):
                raise ValueError("Invalid speech check-in in frontend attachment")
            self._speech_hold_since, self._speech_check_in_at = since, check_in_at
        self.heard_log.restore_attachment(snapshot)
        self.responses = max([response_number, *(entry.line or 0 for entry in self.heard_log.entries)])
        if snapshot["uncertain"]:
            self.heard_log.uncertain_after_reconnect()
        self._attachment_snapshot = snapshot

    def resume_attachment(self) -> None:
        """Restore scoped presentation evidence after replay reconstructs work ownership."""
        snapshot = self._attachment_snapshot
        if snapshot is None:
            return
        ownership = self.reader.ownership
        self.worknote.restore_request_wording(self._confirmed_requests(snapshot["messages"]), ownership)
        self.worknote.restore_attachment_progress(snapshot.get("progress", []), ownership)
        continuations = ownership.continuations()
        scopes = set(ownership.bindings)
        scopes.update(ref for binding in continuations for ref in binding.predecessors)
        self.spoken.restore_attachment(snapshot, scopes)
        self.spoken.retain_continuations(scopes)
        for binding in continuations:
            self.spoken.inherit_work(
                binding.branch_ref, binding.predecessors, predecessor_items=binding.predecessor_items
            )
        self._attachment_snapshot = None

    def resume_pending(self) -> None:
        """Rearm local speech scheduling after the host admits a restored frontend."""
        self._arm_speech_check_in()
        if self._due():
            self.request_run()

    @staticmethod
    def _confirmed_requests(messages: list[dict]) -> dict[str, tuple[tuple[int | None, str], ...]]:
        """Recover complete caller wording for accepted handoffs."""
        grouped: dict[str, list[dict]] = {}
        for row in messages:
            delivery = row.get("delivery") or {}
            source = delivery.get("delegation_id")
            if row["kind"] == "caller" and delivery.get("state") == "accepted" and isinstance(source, str) and source:
                grouped.setdefault(source, []).append(row)
        confirmed = {}
        for source, parts in grouped.items():
            wording = " ".join(row["content"] for row in parts)
            digest = sha256(wording.encode()).hexdigest()
            if all(row["delivery"].get("request_digest") == digest for row in parts):
                confirmed[source] = tuple(
                    (sequence if type(sequence := row.get("caller_note_seq")) is int else None, row["content"])
                    for row in parts
                )
        return confirmed

    def _read(self, retained: Sequence[dict] | None = None, *, exclude: frozenset[int] = frozenset()) -> list[dict]:
        """Read the visible context and pending appends, with optional exclusions for this call."""
        if retained is None:
            retained = self.context.get_messages() if self.context else []
        messages = list(retained)
        held = {id(message) for message in messages}
        on_the_way = [message for message in self.sent if id(message) not in held]
        invisible = self.unsaid | exclude
        return [m for m in [*messages, *on_the_way] if self.kind_of(m) is not None and id(m) not in invisible]

    def bound(self, *, request: Request | None = None, exclude: frozenset[int] = frozenset()) -> bool:
        """Drop the oldest turn groups once the context passes ``memory.compact_at`` of ``memory.context_tokens``.

        The count holds the instructions and each line in flight whole; each caller turn opens a group, and the newest
        group never leaves. When given a request, compact against its rendered size and the full budget instead.
        """
        memory = self.config.memory
        if self.context is None:
            return request is None or (
                sum(map(message_tokens, request.messages(self._read(exclude=exclude)))) <= memory.context_tokens
            )
        limit = memory.context_tokens if request is not None else memory.compact_at * memory.context_tokens
        messages = self.context.get_messages()
        held = {id(message) for message in messages}
        self.sent = [message for message in self.sent if id(message) not in held]
        pinned = [
            {"role": self.seed_roles[i] if i < len(self.seed_roles) else "developer", "content": text}
            for i, text in enumerate(self.instructions)
        ]
        tokens = sum(map(message_tokens, pinned)) + sum(map(self._tokens, self.sent))
        tokens += sum(
            message_tokens({"role": SPOKEN.role, "content": line.text}) for line in self.spoken.lines.values()
        )
        groups: list[list[int]] = []
        for index, message in enumerate(messages):
            if id(message) in self.unsaid:
                continue
            kind = self.kind_of(message)
            if (kind is not None and kind.turn) or not groups:
                groups.append([])
            groups[-1].append(index)
        weights = [sum(self._tokens(messages[index]) for index in group) for group in groups]
        tokens += sum(weights)
        dropped: set[int] = set()
        retained = messages
        size = (
            tokens
            if request is None
            else sum(map(message_tokens, request.messages(self._read(retained, exclude=exclude))))
        )
        for group, weight in zip(groups[:-1], weights[:-1], strict=True):
            if size <= limit:
                break
            protected = False
            for index in group:
                message = messages[index]
                kind = self.kind_of(message)
                delivery = self.input_delivery.get(id(message), {})
                if (kind is not None and kind.turn and id(message) not in self.decided) or delivery.get("state") in {
                    "never_forwarded",
                    "unknown",
                    "attempted",
                }:
                    protected = True
                    break
            if protected:
                continue
            dropped.update(group)
            tokens -= weight
            if request is None:
                size = tokens
            else:
                retained = [message for index, message in enumerate(messages) if index not in dropped]
                size = sum(map(message_tokens, request.messages(self._read(retained, exclude=exclude))))
        if dropped and (request is None or size <= limit):
            for index in dropped:
                key = id(messages[index])
                for records in (
                    self.kinds,
                    self.decided,
                    self.noted,
                    self.input_delivery,
                    self.spoken_messages,
                ):
                    records.pop(key, None)
            if request is None:
                retained = [message for index, message in enumerate(messages) if index not in dropped]
            self.context.set_messages(retained)
        return size <= memory.context_tokens

    def _tidy(self) -> None:
        """Remove items not said yet and compact retained conversation history."""
        self._take_out(self.unsaid)
        self.bound()

    def _tokens(self, message: dict) -> int:
        """Return the estimated tokens of ``message`` as the calls read it; none for a note or an item not said."""
        kind = self.kind_of(message)
        if kind is None or id(message) in self.unsaid:
            return 0
        return message_tokens(self.as_read(message, kind))

    def runtime_data(self) -> str:
        """Return the routing call's runtime data now, with no turn named."""
        return self.layout.runtime_data(self.worknote.line())

    def _undecided(self) -> list[dict]:
        """Return the caller turns no routing call decided yet, oldest first."""
        messages = self.context.get_messages() if self.context else ()
        return [m for m in messages if (kind := self.kind_of(m)) and kind.turn and id(m) not in self.decided]

    def hold_pending_caller_turns(self) -> None:
        """Register finalized, undecided input before routing it or reopening a restored call."""
        begin = getattr(self.delegation, "begin_caller_turn", None)
        if self._closed or not callable(begin):
            return
        for message in self._undecided():
            key = id(message)
            if key not in self._pending_caller_turns and (settle := begin()) is not None:
                self._pending_caller_turns[key] = settle

    def _settle_caller_turns(self, messages: Sequence[dict], *, routing_failed: bool = False) -> None:
        for message in messages:
            settle = self._pending_caller_turns.pop(id(message), None)
            if settle is not None:
                if routing_failed:
                    settle(routing_failed=True)
                else:
                    settle()

    def _append(self, message: dict, kind: Kind, *, run: bool) -> None:
        """Queue ``message`` for the talker's context; ``run``: run the talker then, unless one is already asked for."""
        self._register(message, kind)
        self.sent.append(message)
        self._queue(LLMMessagesAppendFrame(messages=[message], run_llm=run and not self.run_requested))
        self.run_requested = self.run_requested or run

    def request_run(self) -> None:
        """Run the talker once nobody speaks: an empty append, which the assistant aggregator holds and bundles."""
        if self._speech_hold_since is not None and not self._due():
            return
        if not self.run_requested and not self._awaiting_input:
            self.run_requested = True
            self._queue(LLMMessagesAppendFrame(messages=[], run_llm=True))

    @contextmanager
    def awaiting_caller_input(self) -> Iterator[None]:
        """Keep background speech pending while an incoming turn follows its interruption."""
        self._awaiting_input += 1
        self._move()
        try:
            yield
        finally:
            self._awaiting_input -= 1
            self._after_call()

    def _queue(self, frame) -> None:
        """Queue ``frame`` at the talker, uninterruptible, so it passes any interruption on the way."""
        if self.talker is None or self._closed:
            return
        frame.interruptible = False
        task = asyncio.get_running_loop().create_task(self.talker.queue_frame(frame))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def next_call(self, context: LLMContext) -> TalkerCall | None:
        """Return the call this run of the talker makes; ``None``: no request.

        A caller turn, an instruction or an empty turn's note makes a routing call; then come a waiting line, what is
        owed in one relay, and a progress line.
        """
        self.run_requested = False
        call = None
        self._settle_results(context)
        note = self._empty_turn(context)
        undecided = self._undecided()
        hold = self._speech_hold_since is not None
        if (
            not (hold or self._awaiting_input or note or undecided or self.instruction_due or self.waiting_lines)
            and self.owed
        ):
            try:
                await self._worded_early()
            except asyncio.CancelledError:
                self._after_call()
                raise
            undecided = self._undecided()
        if undecided or (not self._awaiting_input and (self.instruction_due or (note and not hold))):
            call = self._routing(undecided, note if not hold else "")
        elif not (self.floor.caller_speaking or self._awaiting_input):
            if hold:
                if self._speech_check_in_due():
                    call = self._speech_check_in()
            elif self.waiting_lines:
                call = self.saying(self._next_line())
            elif (queued := tuple(self.owed)) and (batch := self._take()):
                call = self._said_by(batch, queued[: queued.index(batch[0])])
            elif self.progress_due is not None:
                call = self._progress()
        self.call = call
        if (
            self._text_routing is not None
            and call is not None
            and isinstance(plan := call.plan, Routing)
            and plan.covers
            and plan.request.strip()
            and not self.instruction_due
            and await self._route_with_text_decision(call, plan)
        ):
            return None
        if call is None:
            self._after_call()
        if call is not None and call.spec is not None:
            call.deadline = call.deadline or self._attempt_deadline()
        self._moved()
        return call

    async def _route_with_text_decision(self, call: TalkerCall, plan: Routing) -> bool:
        """Settle a selected wait immediately or ask the Talker to word a selected action."""
        text_routing = self._text_routing
        request = call.request
        assert text_routing is not None and request is not None and call.spec is not None
        turns = self._text_turns(plan)
        if not turns:
            return False

        def current_state() -> tuple[bool, bool, bool]:
            work = bool(self.worknote.open() or self.reader.open or self.reader.requests)
            pending = bool(self.owed or self.waiting_lines or self.worknote.answer_ready() or self.spoken.in_flight())
            return work, pending, self._speech_hold_since is not None

        work_open, pending, held = current_state()
        state = routing_state(
            plan.request, request.messages(()), work_open=work_open, answer_pending=pending, speech_held=held
        )
        revision, writer_turn, starts = self.version, self._writer_turn, self.floor.caller_starts
        eligible = len(plan.covers) == 1 and not (held or self._awaiting_input or self.floor.caller_speaking)
        full_route = text_routing.mode == "route"
        if full_route and not eligible:
            return False
        work_revision = self.worknote.routing_revision() if full_route else None
        idle = eligible and not (work_open or pending)

        def still_current() -> bool:
            return not (
                self._closed
                or self.call is not call
                or call.cut
                or self.floor.caller_speaking
                or starts != self.floor.caller_starts
                or revision != self.version
                or writer_turn != self._writer_turn
                or tuple(map(id, self._undecided())) != tuple(map(id, plan.covers))
                or ((idle or full_route) and self._awaiting_input)
                or (
                    full_route
                    and (
                        current_state() != (work_open, pending, held)
                        or self.worknote.routing_revision() != work_revision
                    )
                )
            )

        try:
            decision = await text_routing.decide(state, turns, idle=idle)
        except asyncio.CancelledError:
            self.cancelled(call)
            raise
        if self._closed or self.call is not call:
            return True
        if not still_current():
            self.dropped(call)
            return True
        if decision is None or (not full_route and any(current_state())):
            return False
        if decision.action == "wait":
            self.finished(call, decision)
            return True

        ordinary_spec = call.spec
        instruction = wording_instruction(decision.action, tools=isinstance(call.format, ToolCalls))
        wording = replace(self._routing_request(plan.covers, plan.note, wording=instruction), history=request.history)
        if sum(map(message_tokens, wording.messages(()))) <= self.config.memory.context_tokens:
            plan.selected = decision
            call.request = wording
            call.spec = replace(call.spec, actions=(decision.action,))
            call.streams = call.streams and decision.action == "speak"
            call.selection_current = still_current
            if decision.action == "speak":

                def retry_wording(worded: TalkerDecision | None) -> bool:
                    if call.said or (
                        worded is not None
                        and apply_worded_route(decision, worded, apology=self.lines.apology).diagnostics.get("recovery")
                        != WORDING_FAILED
                    ):
                        return False
                    if asyncio.get_running_loop().time() >= call.deadline:
                        return False
                    plan.selected = None
                    call.selection_current = None
                    call.request, call.spec = request, ordinary_spec
                    call.started, call.first_token_ms = time.monotonic(), None
                    self.observe("text_decision.wording_fallback", action="speak")
                    return True

                call.retry_wording = retry_wording
        return False

    def _text_turns(self, plan: Routing) -> tuple[int, ...]:
        return tuple(
            sequence
            for message in plan.covers
            if (sequence := self.noted.get(id(message), (message, None))[1]) is not None
        )

    def _attempt_deadline(self) -> float:
        return asyncio.get_running_loop().time() + self.config.reliability.talker_attempt_timeout_seconds

    def _settle_results(self, context: LLMContext) -> None:
        """Write each routing tool result Pipecat deferred into its call's placeholder, as if it came first."""
        messages = context.get_messages()
        placeholders = {m.get("tool_call_id"): m for m in messages if self.kind_of(m) is CALL_RESULT}
        for message in messages:
            payload = async_tool_messages.parse_message(message) if self.kind_of(message) is None else None
            if payload is not None and payload.kind == "final" and payload.tool_call_id in placeholders:
                placeholders[payload.tool_call_id]["content"] = payload.result

    def _empty_turn(self, context: LLMContext) -> str:
        """Take Pipecat's notes out of the context; return the empty-turn note when the run is that turn's own."""
        messages = list(context.get_messages())
        notes = [message for message in messages if self.kind_of(message) is None]
        if not notes:
            return ""
        own = notes[-1] is messages[-1] and messages[-1].get("content") == self.empty_turn_note
        context.set_messages([message for message in messages if self.kind_of(message) is not None])
        return self.empty_turn_note if own else ""

    def _routing(self, undecided: list[dict], note: str = "") -> TalkerCall | None:
        """Return the routing call on the caller's undecided turns, an instruction or an empty turn's ``note``."""
        turn = " ".join(standard_message_text(message) for message in undecided)
        if turn.strip():
            self._interrupted_until_caller.clear()
            self._writer_turn += 1
            self._incomplete_writer_items.clear()
        request = turn or (self.instructions[-1] if self.instruction_due else "")
        plan = Routing(tuple(undecided), request, bool(self.worknote.open()), note=note)
        self._tidy()
        routing = self._routing_request(undecided, note)
        exclude = self._routing_exclude()
        if not self.bound(request=routing, exclude=exclude):
            if undecided:
                caller_notes = set()
                for message in undecided:
                    key = id(message)
                    if (noted := self.noted.get(key)) is not None and noted[1] is not None:
                        caller_notes.add(noted[1])
                    if self.input_delivery.get(key, {}).get("state") == "never_forwarded":
                        self.input_delivery.pop(key)
                self.heard_log.routing_failed("context_budget", caller_notes)
            self.decided_by(plan)
            self._settle_caller_turns(plan.covers, routing_failed=True)
            self.observe("talker.routing_failed", reason="context_budget")
            if self._speech_hold_since is None:
                return self.saying(Line(LineKind.REPLY, self.lines.apology))
            return None
        for message in undecided:
            if id(message) not in self.noted:
                sequence = self.heard_log.caller(standard_message_text(message))
                self.noted[id(message)] = (message, sequence)
        return TalkerCall(
            spec=self.routing_spec,
            request=replace(routing, history=tuple(self._read(exclude=exclude))),
            streams=plan.streams and self._speech_hold_since is None,
            format=self.routing_format,
            plan=plan,
        )

    def _routing_request(self, undecided: Sequence[dict], note: str = "", *, wording: str = "") -> Request:
        """Frame routing instructions and mark where the latest caller turn starts."""
        if self._speech_hold_since is not None:
            note = "\n\n".join(part for part in (self.prompts.speech_hold_note, note) if part)
        routing = self.layout.routing("\n\n".join(self.instructions), self.worknote.line(), note, wording=wording)
        return replace(routing, latest_turn_start=undecided[0]) if undecided else routing

    def _routing_exclude(self) -> frozenset[int]:
        """Keep caller history and explicit seed context in routing, omitting journaled worker output."""
        return frozenset(
            id(message)
            for message in self._read()
            if self.kind_of(message) is RESULT and id(message) not in self.decided
        )

    def _held_for_updates(self, entries: Iterable[Owed | Turnover]) -> set[Owed]:
        """Hold earlier answers and their interrupted sections while an accepted update is pending."""
        items = [item for item in entries if isinstance(item, Owed)]
        held = held_for_updates(
            items,
            lambda item: item.said if item.answers else None,
            ownership=self.reader.ownership,
            worknote=self.worknote,
        )
        if held:
            unfinished, _ = self._unfinished_sections([item for item in items if item.worded])
            for section in unfinished:
                if held.intersection(section.items):
                    held.update(section.items)
        return held

    def _owed_batch(self, entries: Iterable[Owed | Turnover]) -> tuple[Owed, ...]:
        """Group consecutive items that can use the same Writer context."""
        entries = tuple(entries)
        held = self._held_for_updates(entries) | self._incomplete_writer_items
        return ready_batch(
            (item for item in entries if isinstance(item, Owed)),
            blocked=lambda item: item in held or self._waiting_for_proposal_reply(item),
            individual=lambda item: item.individual_playback or item.said.verbatim,
            scope=lambda item: self._item_relay_scope(item) if item.worded else None,
        )

    def _take(self) -> list[Owed]:
        """Take one Writer batch and handle turnovers in queue order."""
        selected = self._fit_batch(self._ready_batch())
        superseded = self._superseded_by_tool_result(self.owed, current=selected)
        if superseded:
            earlier = [item for item in self.owed if item in superseded]
            self.owed = deque(item for item in self.owed if item not in superseded)
            self._not_conveyed(earlier, "superseded_by_tool_result")
        first = next((entry for entry in self.owed if isinstance(entry, Owed)), None)
        if selected and selected[0] is not first:
            for entry in selected:
                self.owed.remove(entry)
            return list(selected)
        batch: list[Owed] = []
        while self.owed:
            if len(batch) == len(selected) and isinstance(self.owed[0], Owed):
                break
            entry = self.owed.popleft()
            if isinstance(entry, Owed):
                batch.append(entry)
            elif not any(self._turnover_holds(entry, item) for item in batch):
                self._turnover(entry)
        return batch

    def _ready_batch(self, entries: Sequence[Owed | Turnover] | None = None) -> tuple[Owed, ...]:
        """Select Writer items against the current playback and delegated input."""
        queued = self.owed if entries is None else entries
        if self._incomplete_writer_items:
            queued = tuple(item for item in queued if item not in self._incomplete_writer_items)
        if superseded := self._superseded_by_tool_result(queued):
            queued = tuple(item for item in queued if item not in superseded)
        delivery = self._latest_delivery()
        outcome = self._ready_source_outcome(queued, delivery)
        batch = (outcome,) if outcome is not None else self._owed_batch(queued)
        if (
            any(item.worded for item in batch)
            and self._relay_scope(batch) is not RelayScope.ROUTING_QUESTION
            and any(line.kind is LineKind.REPLY for line in self.spoken.in_flight_lines())
        ):
            return ()
        if not batch or any(item.said.committed or not item.answers for item in batch):
            return batch
        source = delivery.get("delegation_id")
        if delivery.get("state") not in ("never_forwarded", "attempted", "accepted"):
            return batch
        if source and any(item.said.delegation_id == source for item in batch):
            return batch
        digest = delivery.get("request_digest")
        newer = [
            entry
            for entry in self.worknote.open()
            if entry.id == source or (entry.reserved and sha256(entry.request.encode()).hexdigest() == digest)
        ]
        waiting = any(not (entry.ended or entry.retired) for entry in newer)
        if not waiting and not any(entry.ready for entry in newer):
            return batch
        if self._unfinished_sections(batch)[1]:
            return batch
        items = tuple(entry for entry in queued if isinstance(entry, Owed))
        remaining = items[items.index(batch[-1]) + 1 :]
        while following := self._owed_batch(remaining):
            if following[0].said.committed or self._unfinished_sections(following)[1]:
                return following
            remaining = remaining[remaining.index(following[-1]) + 1 :]
        return () if waiting else batch

    def _superseded_by_tool_result(
        self, entries: Iterable[Owed | Turnover], *, current: Sequence[Owed] | None = None
    ) -> set[Owed]:
        """Retire unplayed predecessors of a linked terminal tool result."""
        items = [item for item in entries if isinstance(item, Owed) and item.answers]
        terminal = {item.said for item in (items if current is None else current) if item.said.verbatim}
        if not terminal:
            return set()
        ownership = self.reader.ownership
        earlier = earlier_results(
            (item.said for item in items),
            ownership=ownership,
            worknote=self.worknote,
            predecessors=continuation_predecessors(ownership),
            current=terminal,
        )
        return {item for item in items if item.said in earlier}

    def _latest_delivery(self) -> dict:
        latest = next((message for message in reversed(self._read()) if self.kind_of(message) is CALLER), None)
        return self.input_delivery.get(id(latest), {})

    def _ready_source_outcome(self, entries: Iterable[Owed | Turnover], delivery: dict) -> Owed | None:
        if delivery.get("state") != "accepted":
            return None
        entries = tuple(entries)
        held = self._held_for_updates(entries) | self._incomplete_writer_items
        return ready_source_outcome(
            (item for item in entries if isinstance(item, Owed) and item.answers),
            delivery.get("delegation_id"),
            result_of=lambda item: item.said,
            blocked=lambda item: item in held or self._waiting_for_proposal_reply(item),
        )

    @staticmethod
    def _turnover_holds(entry: Turnover, item: Owed) -> bool:
        attribution = item.said.attribution
        return item.worded and (
            attribution is not None and attribution.branch_ref == entry.branch_ref
            if entry.branch_ref is not None
            else item.said.delegation_id == entry.delegation_id
        )

    def _turnover(self, entry: Turnover) -> None:
        if entry.branch_ref is not None:
            self.spoken.forget_work(entry.branch_ref)
        elif entry.taker is None:
            self.spoken.forget(entry.delegation_id)
        else:
            self.spoken.carry_told(entry.delegation_id, entry.taker)

    def _said_by(self, batch: list[Owed], queued_before: tuple[Owed | Turnover, ...]) -> TalkerCall | None:
        """Return the call that says ``batch``: the relay's, or the fixed lines as written when none is worded."""
        if any(item.worded for item in batch):
            return self.relay(batch, queued_before=queued_before)
        line = self.delivered(batch, "")
        return self.saying(line) if line else None

    def relay(self, batch: list[Owed], *, queued_before: tuple[Owed | Turnover, ...] = ()) -> TalkerCall | None:
        """Return the call that says ``batch``: its early wording while its stamp holds, else a relay."""
        early, self.early = self.early, None
        if early is not None:
            if early.completed and early.plan.stamp == self._stamp(batch):
                early.plan.queued_before = queued_before
                self.observe("answer.worded_early", items=len(batch))
                if early.call.prefetched is not None:
                    early.claimed.set()
                    return early.call
                line = early.plan.delivered(self, early.decision)
                return self.saying(line) if line else None
            early.cut()
        if prepared := self._prepare_relay(batch):
            call, _ = prepared
            call.plan.queued_before = queued_before
            return call
        line = self.relay_fallback(batch, reason="context_budget", queued_before=queued_before)
        return self.saying(line) if line else None

    def _prepare_relay(self, batch: Sequence[Owed]) -> tuple[TalkerCall, list[dict]] | None:
        """Budget the rendered Writer request, compacting only the history it reads."""
        scope = self._relay_scope(batch)
        with_history = scope is not RelayScope.ROUTING_QUESTION
        if with_history:
            self._tidy()
        exclude = self._writer_exclusions(batch) if with_history else frozenset()
        history = self._read(exclude=exclude) if with_history else []
        call = self._relay_call(batch, history)
        limit = self.config.memory.context_tokens
        if sum(map(message_tokens, call.request.messages(history))) > limit:
            if not with_history or not self.bound(request=call.request, exclude=exclude):
                return None
            history = self._read(exclude=exclude)
            call = self._relay_call(batch, history)
            if sum(map(message_tokens, call.request.messages(history))) > limit:
                return None
        snapshot = [dict(message) for message in history]
        if with_history:
            call.request = replace(call.request, history=tuple(snapshot))
        return call, snapshot

    def _fit_batch(self, batch: tuple[Owed, ...]) -> tuple[Owed, ...]:
        """Fit a prefix without separating interrupted sections or exposing earlier results as current."""
        if len(batch) < 2 or not any(item.worded for item in batch):
            return batch

        sections, _ = self._unfinished_sections([item for item in batch if item.worded], require_playback=True)
        interruption_reserves = {}
        for section in sections:
            groups, earlier, _ = self._wording_sections(section.items)
            originals = "\n\n".join(text for text, _ in (*groups, *earlier))
            interruption_reserves[section.items] = max(0, approx_tokens(originals) - approx_tokens(section.remaining))

        def fits(prefix: tuple[Owed, ...]) -> bool:
            history = (
                []
                if self._relay_scope(prefix) is RelayScope.ROUTING_QUESTION
                else self._read(exclude=self._writer_exclusions(prefix))
            )
            request = self._relay_call(prefix, history).request
            selected = set(prefix)
            reserve = sum(cost for items, cost in interruption_reserves.items() if selected.issuperset(items))
            return sum(map(message_tokens, request.messages(history))) + reserve <= self.config.memory.context_tokens

        if fits(batch):
            return batch
        positions = {item: index for index, item in enumerate(batch)}
        crossed = set()
        for section in sections:
            indices = [positions[item] for item in section.items]
            crossed.update(range(min(indices) + 1, max(indices) + 1))
        boundaries = [end for end in range(1, len(batch) + 1) if end not in crossed]
        return fit_answer_prefix(batch, boundaries, fits, earlier_results=self._earlier_result_items)

    def _writer_exclusions(self, batch: Sequence[Owed] = ()) -> frozenset[int]:
        """Select this Writer request's transcript. A focused result's task label scopes shared caller input."""
        history = self._read()
        excluded = {id(message) for message in history if self.kind_of(message) in (RESULT, HANDOFF)}
        pending = self._writer_pending_turns(batch, history)
        if self._relay_scope(batch) is RelayScope.WORK:
            shared = self.worknote.sources_with_other_tasks(
                tuple(item.said.attribution for item in batch if item.worded)
            )
            if shared:
                turns: dict[str, list[int]] = {}
                for message in history:
                    delivery = self.input_delivery.get(id(message), {})
                    source = delivery.get("delegation_id")
                    if self.kind_of(message) is CALLER and delivery.get("state") == "accepted" and source in shared:
                        turns.setdefault(source, []).append(id(message))
                excluded.update(identities[0] for identities in turns.values() if len(identities) == 1)
        if not pending:
            return frozenset(excluded)
        excluded.update(pending)
        legacy, branches = self._update_scopes(batch)
        relevant = set(self.spoken.context_lines(legacy, branches))
        related_sources = self._writer_related_sources(batch)
        earlier: dict[str, list[int]] = {}
        for message in history:
            identity = id(message)
            kind = self.kind_of(message)
            if kind is CALLER:
                delivery = self.input_delivery.get(identity, {})
                if delivery.get("state") == "accepted" and (source := delivery.get("delegation_id")):
                    earlier.setdefault(source, []).append(identity)
            line = self.spoken_messages.get(identity)
            if kind is not SPOKEN or line is None or line in relevant or not line.fully_played or len(line.items) != 1:
                continue
            item = line.items[0]
            attribution = item.said.attribution
            if item.answers and attribution is not None and attribution.focused:
                source = self.worknote.completed_result_source(attribution)
                if source is not None and source not in related_sources:
                    excluded.add(identity)
                    excluded.update(earlier.get(source, ()))
        return frozenset(excluded)

    def _writer_pending_turns(self, batch: Sequence[Owed], history: Sequence[dict]) -> dict[int, tuple[str, str]]:
        """Find caller turns for separate pending work without inferring relationships from wording."""
        if not batch or self._relay_scope(batch) in (RelayScope.ROUTING_QUESTION, RelayScope.SOURCE_OUTCOME):
            return {}
        related = self._writer_related_sources(batch)
        if not related:
            return {}
        waiting = self.worknote.pending_request_refs() - related
        pending = {}
        for message in history:
            if self.kind_of(message) is not CALLER:
                continue
            delivery = self.input_delivery.get(id(message), {})
            source = delivery.get("delegation_id")
            if source in waiting:
                pending[id(message)] = (source, standard_message_text(message))
        return pending

    def _writer_related_sources(self, batch: Sequence[Owed]) -> set[str]:
        """Protect the requests for ready work and its known continuation chain."""
        return writer_related_sources((item.said for item in batch if item.worded), self.reader.ownership)

    def _relay_call(self, batch: Sequence[Owed], history: Sequence[dict] = ()) -> TalkerCall:
        """Return the relay that words ``batch`` with its frozen source/presentation note."""
        scope = self._relay_scope(batch)
        relevant = set(self.spoken.context_lines(*self._update_scopes(batch)))
        related_sources = self._writer_related_sources(batch)
        played_in_history = tuple(
            line
            for message in history
            if (line := self.spoken_messages.get(id(message))) is not None
            and line.heard
            and (line in relevant or related_sources.intersection(line.delegation_ids))
        )
        content, interrupted, note, has_pending = self._update(batch, history, played_in_history=played_in_history)
        worded = [item for item in batch if item.worded]
        single = worded[0] if len(worded) == 1 and not interrupted else None
        instructions = "\n\n".join(self.instructions)
        relay = self.layout.relay(
            instructions,
            content,
            note,
            interrupted=interrupted,
            has_pending=has_pending,
            routing_question=scope is RelayScope.ROUTING_QUESTION,
            source_outcome=scope is RelayScope.SOURCE_OUTCOME,
            single_task=(
                scope is RelayScope.WORK
                and single is not None
                and bool(self.worknote.result_task_label(single.said.attribution))
            ),
            single_answer=single is not None and single.answers,
        )
        if scope is RelayScope.ROUTING_QUESTION:
            relay = replace(relay, include_history=False)
        streams = (
            scope is not RelayScope.ROUTING_QUESTION
            and all(item.answers and item.worded and not item.individual_playback for item in batch)
            and bool(self._unfinished_sections(batch)[1])
        )
        plan = Relay(tuple(batch), self._stamp(batch))
        return TalkerCall(spec=WRITER_SPEC, request=relay, format=WRITER_TEXT, plan=plan, streams=streams)

    @staticmethod
    def _update_scopes(batch: Sequence[Owed]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        worded = [item for item in batch if item.worded]
        legacy = tuple(
            dict.fromkeys(
                item.said.delegation_id for item in worded if item.said.delegation_id and item.said.attribution is None
            )
        )
        branches = tuple(
            dict.fromkeys(item.said.attribution.branch_ref for item in worded if item.said.attribution is not None)
        )
        return legacy, branches

    def _item_relay_scope(self, item: Owed) -> RelayScope:
        return relay_scope(item.said, self.prompts)

    def _relay_scope(self, batch: Sequence[Owed]) -> RelayScope:
        """Read the scope shared by the batch's worded items."""
        return next((self._item_relay_scope(item) for item in batch if item.worded), RelayScope.CONVERSATION)

    def _question_context(self, sources: tuple[str, ...]) -> str:
        """Keep the question's caller input and later caller turns, including turns handled locally."""
        caller = [
            (
                self.input_delivery.get(id(message), {}).get("delegation_id"),
                self.noted.get(id(message), (message, None))[1],
                standard_message_text(message),
            )
            for message in self._read()
            if self.kind_of(message) is CALLER
        ]
        return routing_question_context(
            caller,
            sources,
            lambda source: self.worknote.result_request(source, None),
            self.worknote.first_request_sequence,
        )

    def _playback_note(
        self,
        legacy: tuple[str, ...],
        branches: tuple[str, ...],
        history: Sequence[dict],
        *,
        scope_labels: dict[str, str],
        playback: Sequence[Line] | None = None,
        include_handoff_words: bool = False,
        played_in_history: Sequence[Line] = (),
    ) -> str:
        """Give the model recorded speech and its scope without the internal playback receipt."""
        recorded = {
            standard_message_text(message).removesuffix(self.prompts.cut_mark)
            for message in history
            if self.kind_of(message) is SPOKEN
        }
        notes = []
        if task_label := self.prompts.writer_notes.heard_task_label:
            for line in played_in_history:
                if (
                    line.fully_played
                    and len(line.items) == 1
                    and isinstance(line.items[0], Owed)
                    and (task := self.worknote.result_task_label(line.items[0].said.attribution))
                ):
                    notes.append(f"- {task_label.format(task=task).strip()}")
        for line in self.spoken.context_lines(legacy, branches) if playback is None else playback:
            if line in played_in_history or (line.kind is LineKind.LEAD_IN and not include_handoff_words):
                continue
            if line.heard in recorded:
                continue
            if not line.heard and line.outcome is not None and not include_handoff_words:
                continue
            tasks = dict.fromkeys(
                label
                for item in line.items
                if isinstance(item, Owed) and (label := self.worknote.result_task_label(item.said.attribution))
            )
            refs = []
            if scope_labels:
                receipt = self.spoken.presentation(line)
                relevant = set(receipt["context_work_refs"]).intersection(branches)
                relevant.update(set(receipt["context_delegation_ids"]).intersection(legacy))
                refs = [label for ref, label in scope_labels.items() if ref in relevant]
            scope = f"For {', '.join((*tasks, *refs))}: " if tasks or refs else ""
            if line.heard:
                delivery = "Played" if line.fully_played else "Words recorded before speech stopped"
                state = f"{delivery}: {json.dumps(line.heard, ensure_ascii=False)}"
            elif line.outcome is None:
                state = "Playback has no recorded words yet." if line.audio_started else "An earlier update is queued."
            else:
                state = "Earlier speech stopped before any words were recorded."
            notes.append(f"- {scope}{state}")
        return "\n".join(dict.fromkeys(notes))

    def _update(
        self, batch: Sequence[Owed], history: Sequence[dict] = (), *, played_in_history: Sequence[Line] = ()
    ) -> tuple[str, str, str, bool]:
        """Separate ready results, earlier unfinished wording, and background context."""
        legacy, branches = self._update_scopes(batch)
        unfinished, fresh = self._unfinished_sections([item for item in batch if item.worded], require_playback=True)
        unfinished = [*self._interrupted_context(batch), *unfinished]
        scope_labels = self._scope_labels((*legacy, *branches))
        scope = self._relay_scope(batch)
        playback = self.spoken.context_lines(legacy, branches)
        told = self._playback_note(
            legacy,
            branches,
            history,
            scope_labels=scope_labels,
            playback=playback,
            played_in_history=played_in_history,
        )
        full_history = self._read()
        retained = {id(message) for message in history}
        pending_turns = {
            identity: row
            for identity, row in self._writer_pending_turns(batch, full_history).items()
            if identity not in retained
        }
        pending = self._pending_work(batch, history, projected_turns=pending_turns)
        shown_turns = set()
        shown_sources = {source for source, _ in pending_turns.values()}
        for message in history:
            if self.kind_of(message) is CALLER:
                if (noted := self.noted.get(id(message))) is not None:
                    shown_turns.add(noted[1])
                if source := self.input_delivery.get(id(message), {}).get("delegation_id"):
                    shown_sources.add(source)
        request_turns = self.worknote.request_turns()
        shown_requests = set()
        shared_sources = (
            self.worknote.sources_with_other_tasks(tuple(item.said.attribution for item in batch if item.worded))
            if scope is RelayScope.WORK
            else set()
        )

        def missing_request(item: Owed) -> str:
            if scope is RelayScope.ROUTING_QUESTION:
                return ""
            result = item.said
            return missing_caller_request(
                self.worknote.result_request_part(result.delegation_id, result.attribution),
                request_turns,
                shown_requests=shown_requests,
                shown_turns=shown_turns,
                shared_sources=shared_sources,
                shown_sources=shown_sources,
            )

        grouped = not unfinished and not legacy and len(branches) == 1 and len(fresh) > 1
        group_request = missing_request(fresh[0]) if grouped else ""
        related_requests = []
        ordinary_single = scope is RelayScope.CONVERSATION and not unfinished and not pending_turns
        if ordinary_single and len(batch) == len(fresh) == 1 and (request := missing_request(fresh[0])):
            related_requests.append(request)

        def result_text(text: str, items: Sequence[Owed]) -> str:
            result = items[0].said
            return self.layout.result(
                text,
                task=self.worknote.result_task_label(result.attribution),
                requests=tuple(request for candidate in items if (request := missing_request(candidate))),
                source_outcome=result.source_outcome,
            )

        groups, earlier, resume = self._wording_sections(fresh, unfinished, playback=(*played_in_history, *playback))
        ready = [result_text(text, items) for text, items in groups]
        if group_request:
            heading = self.prompts.work_texts.request_group.format(
                request=json.dumps(group_request, ensure_ascii=False)
            )
            ready.insert(0, heading)
        related_requests.extend(
            request for section in unfinished for item in section.items if (request := missing_request(item))
        )
        related = (
            self._question_context(legacy)
            if scope is RelayScope.ROUTING_QUESTION
            else "\n".join(
                f"- Request for this update: {json.dumps(request, ensure_ascii=False)}" for request in related_requests
            )
        )
        results = "\n\n".join(result_text(text, items) for text, items in earlier) if earlier else None
        note = self.layout.note(told, related, pending=pending, earlier=results)
        return "\n\n".join(ready), "\n\n".join(resume), note, bool(pending)

    def _wording_sections(
        self,
        items: Sequence[Owed],
        unfinished: Sequence[UnfinishedWording] = (),
        *,
        playback: Sequence[Line] = (),
    ) -> tuple[list[tuple[str, list[Owed]]], list[tuple[str, list[Owed]]], list[str]]:
        """Render current and earlier continuation results without changing playback records."""
        ownership = self.reader.ownership
        predecessors = continuation_predecessors(ownership)
        if not predecessors or len(items) + len(unfinished) < 2:
            return [(item.said.speak, [item]) for item in items], [], [section.remaining for section in unfinished]

        def scope(item: Owed) -> tuple[bool, str | None] | None:
            result, attr = item.said, item.said.attribution
            if (
                attr is None
                or item.individual_playback
                or not item.answers
                or result.routing_question
                or result.source_outcome
            ):
                return None
            return attr.focused, self.worknote.result_task_label(attr)

        def follows(item: Owed, older: Owed) -> bool:
            newer_attr, older_attr = item.said.attribution, older.said.attribution
            if newer_attr is None or older_attr is None:
                return False
            branches, publications = predecessors.get(newer_attr.branch_ref, (set(), set()))
            return older.said.item_id in publications or older_attr.branch_ref in branches

        sections: list[list[Owed]] = []
        by_wording: dict[tuple[str, tuple[bool, str | None]], list[list[Owed]]] = {}
        for item in items:
            item_scope = scope(item)
            if item_scope is None:
                sections.append([item])
                continue
            candidates = by_wording.setdefault((item.said.speak, item_scope), [])
            for group in candidates:
                if any(follows(item, older) for older in group):
                    group.append(item)
                    break
            else:
                group = [item]
                candidates.append(group)
                sections.append(group)
        resume = []
        replacements: dict[Owed, str] = {}
        for section in unfinished:
            earlier = section.items
            section_scope = scope(earlier[0]) if earlier else None
            if section_scope is None or any(scope(item) != section_scope for item in earlier):
                resume.append(section.remaining)
                continue
            words = (section.remaining,)
            line = section.line
            if line in playback and line.heard and line.heard.strip() == line.text[: line.played_prefix_end].strip():
                words += (section.original,)
            for group in (group for text in words for group in by_wording.get((text, section_scope), ())):
                if any(all(follows(item, older) for older in earlier) for item in group):
                    prior = replacements.get(group[0], "")
                    replacements[group[0]] = max(prior, section.remaining, key=len)
                    break
            else:
                resume.append(section.remaining)
        superseded = earlier_results(
            (item.said for item in items if item.answers),
            ownership=ownership,
            worknote=self.worknote,
            predecessors=predecessors,
        )
        ready, earlier = [], []
        for group in sections:
            wording = (replacements.get(group[0], group[0].said.speak), group)
            if all(item.answers and item.said in superseded for item in group):
                earlier.append(wording)
            else:
                ready.append(wording)
        return ready, earlier, resume

    def _earlier_result_items(self, items: Sequence[Owed]) -> set[Owed]:
        _, earlier, _ = self._wording_sections([item for item in items if item.worded])
        return {item for _, group in earlier for item in group}

    def _pending_work(
        self,
        batch: Sequence[Owed],
        history: Sequence[dict],
        *,
        projected_turns: dict[int, tuple[str, str]] | None = None,
    ) -> str:
        """Describe pending work without quoting an already visible caller turn again."""
        scope = self._relay_scope(batch)
        if scope in (RelayScope.ROUTING_QUESTION, RelayScope.SOURCE_OUTCOME):
            return ""
        turns = [message for message in self._read() if self.kind_of(message) is CALLER]
        recorded = {}
        visible = {id(message) for message in history}
        for index, message in enumerate(turns):
            if id(message) in visible:
                delivery = self.input_delivery.get(id(message), {})
                if source := delivery.get("delegation_id") or delivery.get("request_digest"):
                    recorded[source] = "Latest caller request" if index == len(turns) - 1 else "Earlier caller request"
        projected = projected_turns or {}
        latest = projected.get(id(turns[-1])) if turns else None
        return self.worknote.pending_for_reply(
            frozenset((item.said.delegation_id, item.said.item_id) for item in batch),
            recorded_requests=recorded,
            projected_requests=projected_caller_requests(projected.values(), latest[0] if latest else None),
        )

    def _unfinished_sections(
        self, items: Sequence[Owed], *, require_playback: bool = False
    ) -> tuple[list[UnfinishedWording], list[Owed]]:
        """Find interrupted wording for results that remain pending."""
        pending = set(items)
        remaining = []
        if pending:
            for line in reversed(self.spoken.presentations):
                if line.outcome is not Outcome.CUT or (played := line.played_prefix_end) is None:
                    continue
                for (start, _), (end, section) in pairwise(((0, ()), *line.item_ends)):
                    if end <= played or (require_playback and start >= played):
                        continue
                    remainder = line.text[max(start, played) : end].strip()
                    if remainder and pending.issuperset(section):
                        remaining.append(UnfinishedWording(line, line.text[start:end].strip(), remainder, section))
                        pending.difference_update(section)
                if not pending:
                    break
        return sorted(remaining, key=lambda section: section.line.number), [item for item in items if item in pending]

    def _interrupted_context(self, batch: Sequence[Owed]) -> list[UnfinishedWording]:
        """Keep earlier wording available while the individually tracked reply gives the caller a turn."""
        if not any(item.individual_playback and not item.said.committed for item in batch):
            return []
        lines = self.spoken.context_lines(*self._update_scopes(batch))
        related = {item for line in lines for item in line.items}
        earlier, _ = self._unfinished_sections([item for item in self.owed if item in related and item not in batch])
        return earlier

    def _defer_interrupted_context(self, line: Line) -> None:
        """Pause recoveries owned by the proposal's work while giving the caller its next turn."""
        interrupted = self._interrupted_context(line.items)
        if not interrupted:
            return
        branches = set(line.work_refs)
        publications = set()
        for binding in reversed(self.reader.ownership.continuations()):
            if binding.branch_ref in branches:
                branches.update(binding.predecessors)
                publications.update(binding.predecessor_items)
        for section in interrupted:
            if all(
                item.said.item_id in publications
                or (item.said.attribution is not None and item.said.attribution.branch_ref in branches)
                for item in section.items
            ):
                self._interrupted_until_caller.update((item, line) for item in section.items)

    def _waiting_for_proposal_reply(self, item: Owed) -> bool:
        line = self._interrupted_until_caller.get(item)
        return line is not None and (line.outcome is None or line.fully_played)

    def _scope_labels(self, refs: tuple[str, ...]) -> dict[str, str]:
        if len(refs) < 2:
            return {}
        return {ref: self.prompts.work_texts.work_item.format(number=number) for number, ref in enumerate(refs, 1)}

    def _stamp(self, batch: Sequence[Owed]) -> tuple:
        """Keep normal playback advancement from spending another wording call on unchanged facts."""
        legacy, branches = self._update_scopes(batch)
        return (
            tuple(batch),
            self.spoken.context_stamp(legacy, branches),
            self.version,
            self._input_stamp(batch),
        )

    def _input_stamp(self, batch: Sequence[Owed]) -> tuple:
        """Conversation input and source relationships that can change what is still owed.

        Writer requests omit native call/result messages and handoff words. A recorded direct reply
        can answer part of what a pending draft would say and changes the conversation it reads.
        """
        legacy, branches = self._update_scopes(batch)
        if self._relay_scope(batch) is RelayScope.ROUTING_QUESTION:
            return tuple(self.instructions), self._question_context(legacy)
        heard_reply = next(
            (line.number for line in reversed(self.spoken.presentations) if line.kind is LineKind.REPLY and line.heard),
            None,
        )
        history = self._read()
        return (
            tuple(self.instructions),
            self.worknote.newer_requests(legacy, branches),
            self._pending_work(batch, history),
            tuple(self._writer_pending_turns(batch, history).values()),
            heard_reply,
            "\n".join(
                standard_message_text(message)
                for message in history
                if (kind := self.kind_of(message)) and (kind.turn or kind in (APP_CONTEXT, TYPED))
            ),
        )

    def _deciding(self) -> bool:
        """Return whether a caller turn or an instruction waits for its routing call, or is being decided."""
        return self.instruction_due or bool(self._undecided())

    def _word_early(self) -> None:
        """Word queued results early once the caller's input has been routed."""
        if (
            self.talker is None
            or self._closed
            or self._speech_hold_since is not None
            or self._awaiting_input
            or self.floor.caller_speaking
            or self._deciding()
        ):
            return
        batch = self._fit_batch(self._ready_batch())
        early = self.early
        if not any(item.worded for item in batch):
            if early is not None and self._held_for_updates(early.plan.batch):
                early.cut()
                self.early = None
            return
        if early is not None and early.plan.stamp == self._stamp(batch):
            return
        if self.waiting_lines or self.spoken.awaiting_result_playback(*self._update_scopes(batch)):
            return
        prepared = self._prepare_relay(batch)
        if prepared is None:
            return
        call, history = prepared
        messages = call.request.messages(history)
        if early is not None:
            if early.plan.batch == call.plan.batch and early.messages == messages:
                early.plan.stamp = call.plan.stamp
                return
            early.cut()
        self.early = EarlyLine(call, messages)
        words = self._words(self.early, call, LLMContext(history))
        task = self.early.task = asyncio.create_task(words, name="early-wording")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _words(self, early: EarlyLine, call: TalkerCall, context: LLMContext) -> None:
        """Start the Writer request before its turn at the output."""
        try:
            call.deadline = self._attempt_deadline()
            async with asyncio.timeout_at(call.deadline):
                if call.streams:
                    call.prefetched = await self.talker.prefetch(call, context)
                else:
                    early.decision = await self.talker.run_call(call, context)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"Wording early failed ({type(exc).__name__}: {exc}); checking presentation fallback")
            self.observe("commentary.recovered", error_type=type(exc).__name__, results=len(early.plan.batch))
        early.completed = True
        if self._wording_changed is not None and not self._wording_changed.done():
            self._wording_changed.set_result(None)
        if call.prefetched is not None:
            stream = call.prefetched
            try:
                async with asyncio.timeout_at(call.deadline):
                    await early.claimed.wait()
            except TimeoutError:
                pass
            finally:
                if not early.claimed.is_set():
                    call.prefetched = None
                    await self.talker._close_inner_stream(stream)

    async def _worded_early(self) -> None:
        """Wait for the wording under way of what is owed now, so the relay says its line rather than word it again."""
        self._word_early()
        while (
            (early := self.early) is not None
            and early.task is not None
            and not early.completed
            and not early.task.done()
        ):
            if self._awaiting_input or self.floor.caller_speaking or self._deciding() or self.waiting_lines:
                return
            batch = self._fit_batch(self._ready_batch())
            if early.plan.stamp != self._stamp(batch):
                return
            changed = self._wording_changed = asyncio.get_running_loop().create_future()
            try:
                await asyncio.wait((early.task, changed), return_when=asyncio.FIRST_COMPLETED)
            finally:
                self._wording_changed = None

    def saying(self, line: Line) -> TalkerCall:
        """Return a call that says ``line`` with no model call."""
        return TalkerCall(text=line.text, plan=Saying(line))

    def _raw_current(self, item: Owed) -> bool:
        """Allow raw fallback only with a retained original source and no later unincorporated input.

        This is a conservative identity/frontier check, not a decision that newer work superseded this
        result. Unknown lineage forbids raw fallback; a newer independent item's own frontier can pass.
        """
        if not item.worded or isinstance(item.said, (Greeting, NamedNotice)):
            return True
        if not self.worknote.publication_current(item.said.delegation_id, item.said.attribution):
            return False
        messages = self._read()
        sources = [
            (index, self.input_delivery[id(message)])
            for index, message in enumerate(messages)
            if id(message) in self.input_delivery
            and item.said.delegation_id == self.input_delivery[id(message)].get("delegation_id")
        ]
        if not sources or any(row.get("instruction_revision") != len(self.instructions) for _, row in sources):
            return False
        source_calls = {row["call_id"] for _, row in sources if row.get("call_id")}
        # This receipt cannot consume caller input received during the tool call.
        source_call_positions = [
            index
            for index, message in enumerate(messages)
            if any(call.get("id") in source_calls for call in message.get("tool_calls", ()))
        ]
        frontier = max(index for index, _ in sources)
        for index, message in enumerate(messages[frontier + 1 :], frontier + 1):
            kind = self.kind_of(message)
            if kind is not None and (kind.turn or kind in (APP_CONTEXT, TYPED)):
                return False
            if (
                kind is CALL_RESULT
                and message.get("tool_call_id") not in source_calls
                and (not source_call_positions or index >= min(source_call_positions))
            ):
                return False
        return True

    def relay_fallback(
        self,
        batch: Sequence[Owed],
        *,
        fixed_current: bool = True,
        reason: str = "writer_failed",
        queued_before: tuple[Owed | Turnover, ...] = (),
    ) -> Line | None:
        """Keep current independent raw items eligible and journal every unsafe item as not conveyed."""
        held = self._held_for_updates(batch)
        if held:
            self.owe_again([item for item in batch if item in held], queued_before=queued_before)
        unfinished, fresh = self._unfinished_sections([item for item in batch if item.worded], require_playback=True)
        unsafe = self._earlier_result_items(batch)
        unsafe.update(item for item in batch if item not in held and not self._raw_current(item))
        if not fixed_current:
            unsafe.update(item for item in batch if item.worded and isinstance(item.said, (Greeting, NamedNotice)))
        for section in unfinished:
            if unsafe.intersection(section.items):
                unsafe.update(section.items)
        safe, withheld = [], []
        for item in batch:
            if item not in held:
                (withheld if item in unsafe else safe).append(item)
        if withheld:
            self.delivered(withheld, "", omission_reason=reason)
        self.observe("commentary.fallback", reason=reason, raw_items=len(safe), withheld_items=len(withheld))
        if not safe:
            return None
        position = {item: index for index, item in enumerate(safe)}
        wording = {
            min(section.items, key=position.__getitem__): (section.remaining, section.items)
            for section in unfinished
            if all(item in position for item in section.items)
        }
        wording.update(
            (item, (text, (item,))) for item in fresh if item in position and (text := item.said.unworded.strip())
        )
        included = {item for _, items in wording.values() for item in items}
        spoken = tuple(item for item in safe if not item.worded or item in included)
        omitted = tuple(item for item in safe if item.worded and item not in included)
        line = self.delivered(spoken, "", wording=wording, separator="\n")
        if line is None:
            self._not_conveyed(omitted, reason)
        return self.guard_presentation(
            line,
            safe,
            fallback_reason=reason,
            omitted=omitted,
            queued_before=queued_before,
        )

    def guard_presentation(
        self,
        line: Line | None,
        batch: Sequence[Owed],
        *,
        fallback_reason: str | None = None,
        omitted: tuple[Owed, ...] = (),
        queued_before: tuple[Owed | Turnover, ...] = (),
    ) -> Line | None:
        """Keep the frozen wording frontier until actual handoff, without persisting a speech replay plan."""
        if line is not None:
            self._presentation_guards[line] = PresentationGuard(
                tuple(batch),
                self._stamp(batch),
                self._input_stamp(batch),
                fallback_reason,
                omitted=omitted,
                queued_before=queued_before,
            )
        return line

    def delivered(
        self,
        batch: Sequence[Owed],
        words: str,
        *,
        omission_reason: str = "writer_omitted",
        wording: dict[Owed, tuple[str, tuple[Owed, ...]]] | None = None,
        separator: str = " ",
    ) -> Line | None:
        """Put Writer speech at the first worded item's position and keep each fixed line's playback boundary."""
        parts: list[str] = []
        ends: list[tuple[int, tuple[Owed, ...]]] = []
        worded = tuple(item for item in batch if item.worded)
        length = 0
        for item in batch:
            if item.worded:
                if wording is None:
                    text, words = words.strip(), ""
                    items = worded
                else:
                    text, items = wording.get(item, ("", ()))
            else:
                text, items = item.said.speak.strip(), (item,)
            if text:
                length += len(text) + (len(separator) if parts else 0)
                parts.append(text)
                ends.append((length, items))
        if not parts:
            self._not_conveyed(batch, omission_reason)
            return None
        kinds = {item.kind for item in batch}
        kind = next(each for each in LINE_KIND_ORDER if each in kinds)
        ids = tuple(dict.fromkeys(item.said.delegation_id for item in batch if item.said.delegation_id))
        refs = frozenset(item.said.attribution.branch_ref for item in batch if item.said.attribution is not None)
        return Line(
            kind,
            separator.join(parts),
            ids,
            items=tuple(batch),
            results=any(item.answers for item in batch),
            work_refs=refs,
            item_ends=tuple(ends),
        )

    def _not_conveyed(self, batch: Sequence[Owed], reason: str) -> None:
        """Settle each result and keep its original reference available for later recap."""
        evidence = [
            {
                "delegation_id": item.said.delegation_id,
                "item_id": item.said.item_id,
                "branch_ref": item.said.attribution.branch_ref if item.said.attribution is not None else None,
                "task_ref": item.said.attribution.task_ref if item.said.attribution is not None else None,
                "kind": item.kind.value,
            }
            for item in batch
            if not isinstance(item.said, Greeting)
        ]
        for item in batch:
            if item.message is not None and id(item.message) in self.unsaid:
                self.unsaid.remove(id(item.message))
                self._append(item.message, self.kind_of(item.message), run=False)
        if evidence:
            note = self.heard_log.not_conveyed(evidence, reason)
            self._append({"role": "developer", "content": note}, RESULT, run=False)
        self.observe("answer.not_conveyed", reason=reason, items=evidence)
        self._done(batch)

    def _progress_blocked_by_owed_reply(self) -> bool:
        """Check whether queued speech takes priority over progress."""
        return any(isinstance(item, Owed) and not self._waiting_for_proposal_reply(item) for item in self.owed)

    def _progress(self) -> TalkerCall | None:
        """Return a progress line about the quiet work offered, worded from the work note, if it is still quiet."""
        ids, self.progress_due = self.progress_due, None
        if self._progress_blocked_by_owed_reply():
            return None
        sources, update = self.worknote.prepare_progress(ids, self.config.delegation.progress_max_per_delegation)
        if not sources:
            return None
        self._tidy()
        exclude = self._writer_exclusions()
        told = self._playback_note(
            tuple(source.id for source in sources if source.branch_ref is None),
            tuple(source.branch_ref for source in sources if source.branch_ref is not None),
            self._read(exclude=exclude),
            scope_labels=self._scope_labels(tuple(source.branch_ref or source.id for source in sources)),
            include_handoff_words=True,
        )
        progress = self.layout.progress("\n\n".join(self.instructions), update, self.layout.note(told))
        if not self.bound(request=progress, exclude=exclude):
            return None
        progress = replace(progress, history=tuple(dict(message) for message in self._read(exclude=exclude)))
        self.worknote.progress_offered(sources)
        self.observe("progress.offered", delegations=[source.id for source in sources])
        plan = Progress(sources, self.version)
        return TalkerCall(spec=WRITER_SPEC, request=progress, format=WRITER_TEXT, plan=plan)

    def speaking(self, text: str) -> None:
        """Record streamed speech on the current response before the text reaches TTS."""
        line = self.spoken.lines.get(self.responses)
        if line is not None:
            line.text += text
        elif self.call is not None and isinstance(plan := self.call.plan, Relay):
            line = self.delivered(plan.batch, text)
            assert line is not None
            line.text = text
            line.item_ends = ()
            line.streaming = True
            line.again = False
            line.writer_turn = self._writer_turn
            self.hand(self.guard_presentation(line, plan.batch, queued_before=plan.queued_before))
        else:
            self.hand(Line(LineKind.REPLY, text, streaming=True))

    def finish_writer_stream(self, call: TalkerCall, words: str | None) -> None:
        """Commit delivery boundaries only once the Writer's terminal output is valid."""
        line = self.spoken.lines.get(self.responses)
        if line is None or words is None:
            return
        line.writer_turn = None
        line.again = True
        line.item_ends = ((len(line.text), tuple(call.plan.batch)),)
        self.spoken.finish_stream(line)
        self.bound()
        self._move()

    def finished(self, call: TalkerCall, decision: TalkerDecision | None) -> str:
        """Act on the call's decision (its plan's); return the words the response lets out at its end."""
        self.call = None
        try:
            return call.plan.finished(self, call, decision)
        finally:
            self._after_call()

    def _spoke(self, plan: Routing, call: TalkerCall | None, decision: TalkerDecision) -> str:
        """Say a reply: streamed already, or let out now (the holding line, speech decoded before the action)."""
        line = self.spoken.lines.get(self.responses) if call is not None and call.said else None
        if line is not None:
            if not decision.diagnostics.get("recovery"):
                line.text = decision.speech
            self.spoken.finish_stream(line)
            self.bound()
            self._move()
            return ""
        reply = Line(LineKind.REPLY, decision.speech)
        if call is None:
            self.say(reply)
            return ""
        return self.hand(reply)

    def _apply_routing(
        self,
        plan: Routing,
        call: TalkerCall | None,
        decision: TalkerDecision,
        *,
        routing_failed: bool = False,
    ) -> str:
        if (
            hold := speech_hold_change(decision, from_caller=bool(plan.covers), routing_failed=routing_failed)
        ) is not None:
            self._set_speech_hold(hold)
        if decision.action != "delegate" or not plan.request:
            self._settle_caller_turns(plan.covers, routing_failed=routing_failed)
        if self._speech_hold_since is not None:
            if decision.action == "speak":
                return ""
            if decision.action == "delegate" and decision.lead_in:
                decision = replace(decision, lead_in="")
        return self.actions[decision.action](plan, call, decision)

    def _delegated(self, plan: Routing, _call: TalkerCall | None, decision: TalkerDecision) -> str:
        """Hand the caller's request and the optional acknowledgment to the delegation part."""
        if plan.request:
            decided_at = self.floor.caller_starts
            frontier = {
                "state": "never_forwarded",
                "delegation_id": None,
                "instruction_revision": len(self.instructions),
                "call_id": decision.call_id,
                "request_digest": sha256(plan.request.encode()).hexdigest(),
            }
            for message in plan.covers:
                self.input_delivery[id(message)] = frontier

            def receipt(state: str, delegation_id: str | None) -> None:
                frontier.update(state=state, delegation_id=delegation_id)
                if state == "accepted" and delegation_id:
                    turns = tuple(
                        (noted[1], standard_message_text(message))
                        for message in plan.covers
                        if (noted := self.noted.get(id(message))) is not None and noted[1] is not None
                    )
                    if len(turns) == len(plan.covers):
                        self.worknote.remember_request_turns(delegation_id, turns)
                if state != "attempted":
                    self._settle_caller_turns(plan.covers)
                if state == "unknown":
                    self._after_call()

            self.handoffs.delegate(
                plan.request,
                decision.lead_in,
                decided_at=decided_at,
                call_id=decision.call_id,
                receipt=receipt,
            )
        return ""

    def _waited(self, plan: Routing, call: TalkerCall | None, decision: TalkerDecision) -> str:
        """Say nothing for the turn."""
        self.observe("talker.waited")
        return ""

    def _set_speech_hold(self, hold: bool) -> None:
        """Apply a caller's hold before settling their turn or waking any queued speech."""
        if not hold and self._speech_hold_since is None:
            return
        self._cancel_speech_check_in()
        self._speech_hold_since = self.clock() if hold else None
        self._speech_check_in_at = None
        if hold:
            if self.early is not None:
                self.early.cut()
                self.early = None
            timeout = self.config.speech.pause_check_in_seconds
            if timeout is not None and self.prompts.speech_check_in:
                self._speech_check_in_at = self._speech_hold_since + timeout
                self._arm_speech_check_in()
        self.observe("speech.held" if hold else "speech.resumed")

    def _cancel_speech_check_in(self) -> None:
        if self._speech_check_in_timer is not None:
            self._speech_check_in_timer.cancel()
            self._speech_check_in_timer = None

    def _arm_speech_check_in(self) -> None:
        if self._speech_check_in_at is not None and self._speech_check_in_timer is None:
            delay = max(0.0, self._speech_check_in_at - self.clock())
            self._speech_check_in_timer = asyncio.get_running_loop().call_later(delay, self._wake_for_speech_check_in)

    def _wake_for_speech_check_in(self) -> None:
        self._speech_check_in_timer = None
        if self._closed or self._speech_check_in_at is None:
            return
        if self.clock() < self._speech_check_in_at:
            self._arm_speech_check_in()
        elif self._speech_check_in_due():
            self.request_run()

    def _speech_check_in_due(self) -> bool:
        return (
            self._speech_check_in_at is not None
            and self.clock() >= self._speech_check_in_at
            and not self.floor.caller_speaking
            and not self._awaiting_input
        )

    def _speech_check_in(self) -> TalkerCall | None:
        """Offer one check-in with no ready results or answer settlement."""
        self._cancel_speech_check_in()
        self._speech_check_in_at = None
        elapsed = int(self.clock() - self._speech_hold_since)
        request = self.layout.speech_check_in("\n\n".join(self.instructions), elapsed)
        exclude = self._writer_exclusions()
        if not self.bound(request=request, exclude=exclude):
            return None
        request = replace(request, history=tuple(dict(message) for message in self._read(exclude=exclude)))
        plan = Progress((), self.version, check_in_turn=self.floor.caller_starts)
        return TalkerCall(spec=WRITER_SPEC, request=request, format=WRITER_TEXT, plan=plan)

    def decided_by(self, plan: Routing) -> None:
        """Mark the plan's caller turns as decided, and any instruction read with them."""
        for message in plan.covers:
            self.decided[id(message)] = message
        self.instruction_due = False

    def hand(self, line: Line) -> str:
        """Validate the line against current input, then hand it to speech and record it as queued."""
        guard = self._presentation_guards.get(line)
        if guard is not None:
            queued = self._with_owed(guard.batch, guard.queued_before)
            outcome = self._ready_source_outcome(queued, self._latest_delivery())
            if outcome is not None and outcome not in guard.batch:
                self._presentation_guards.pop(line, None)
                self.owe_again(guard.batch, queued_before=guard.queued_before)
                self.observe("answer.wording_moved", items=len(guard.batch))
                self.request_run()
                return ""
            current = not self._held_for_updates(guard.batch) and (
                guard.input_stamp == self._input_stamp(guard.batch)
                if guard.handed
                else guard.stamp == self._stamp(guard.batch)
            )
            if guard.fallback_reason is not None and (
                not current or not all(self._raw_current(item) for item in guard.batch)
            ):
                self._presentation_guards.pop(line, None)
                refreshed = self.relay_fallback(
                    guard.batch, fixed_current=current, reason=guard.fallback_reason, queued_before=guard.queued_before
                )
                return self.hand(refreshed) if refreshed is not None else ""
            if guard.fallback_reason is None and not current:
                self._presentation_guards.pop(line, None)
                self.owe_again(guard.batch, queued_before=guard.queued_before)
                self.observe("answer.wording_moved", items=len(guard.batch))
                self.request_run()
                return ""
        if guard is None or not guard.handed:
            if guard is not None and guard.omitted:
                self._not_conveyed(guard.omitted, guard.fallback_reason or "writer_omitted")
                guard = replace(guard, batch=line.items, input_stamp=self._input_stamp(line.items), omitted=())
            self._defer_interrupted_context(line)
            for item in line.items:
                if item.message is not None:
                    if item.said.delegation_id:
                        if item.said.attribution is not None:
                            self.spoken.forget_work(item.said.attribution.branch_ref)
                        else:
                            self.spoken.forget(item.said.delegation_id)
                    self.unsaid.discard(id(item.message))
            if line.items:
                self.observe("answer.said", items=len(line.items), delegations=list(line.delegation_ids))
        if guard is not None:
            self._presentation_guards[line] = replace(guard, handed=True)
        said_as, line.number = line.number, self.responses
        self.spoken.handed(line)
        self._record_playback(line, replaces=said_as if line.retried else None)
        self._write_with(line)
        self.bound()
        self._move()
        return line.text

    def _write_with(self, line: Line) -> None:
        """Put the items ``line`` says on their way into the context, out of where a line nobody heard left them."""
        self._writes = [item.message for item in line.items if item.message is not None]
        if self._writes:
            self._take_out({id(message) for message in self._writes})
            self.sent += self._writes

    def _take_out(self, ids: set[int]) -> None:
        """Remove the messages ``ids`` from the talker's context and from the voice's appends on their way."""
        if not ids:
            return
        if self.context is not None and any(id(message) in ids for message in self.context.get_messages()):
            self.context.set_messages([message for message in self.context.get_messages() if id(message) not in ids])
        self.sent = [message for message in self.sent if id(message) not in ids]

    def written(self) -> list[dict]:
        """Return the developer messages that go into the context right before the line just handed."""
        writes, self._writes = self._writes, []
        return writes

    def dropped(self, call: TalkerCall) -> None:
        """End the call, which a result reached before it said anything."""
        if self.call is call:
            self.call = None
        call.plan.dropped(self)
        self._after_call()

    def cancelled(self, call: TalkerCall) -> None:
        """End the call an interruption cancelled."""
        if self.call is call:
            self.call = None
        call.plan.cancelled(self, call)
        self._after_call()

    def failed(self, call: TalkerCall, error: BaseException) -> None:
        """Note the failed call; its fallback runs from the pipeline's error event (:meth:`recover`)."""
        if self.call is call:
            self.call = None
        logger.warning(f"Talker failed ({type(error).__name__}: {error}); recovering the call")
        self.observe("talker.recovered", error_type=type(error).__name__)
        if call.plan.failed(self, call):
            self.failures.append(call)
        self._after_call()

    def recover(self) -> None:
        """Run each failed call's fallback once Pipecat reported the failure."""
        while self.failures:
            self.failures.popleft().plan.recover(self)
        self._after_call()

    async def hand_off(self, call_id: str) -> bool | None:
        """Hand over the turn the ``delegate`` call ``call_id`` decided; return whether the part accepted it."""
        return await self.handoffs.hand_off(call_id)

    def response_started(self) -> int:
        """Return the number of the response the talker starts."""
        self.responses += 1
        return self.responses

    def response_ended(self) -> int:
        """Return the number of the response the talker ends, handing over what no call's handler will run."""
        self.handoffs.after_response()
        return self.responses

    def interrupted(self) -> int:
        """Drop speech retries and return the latest response to which the interruption applies."""
        newest = self.responses
        self._drop_retries()
        return newest

    def _drop_retries(self) -> None:
        """Settle each line waiting to be said again as not heard: it goes with the interruption."""
        retries = [line for line in self.waiting_lines if line.retried]
        if retries:
            self.waiting_lines = deque(line for line in self.waiting_lines if not line.retried)
            for line in retries:
                line.heard = ""
                self.not_heard(line)

    def caller_started(self) -> None:
        """Note the caller speaking: drop the lead-ins not said yet, and say nothing meanwhile."""
        if self._text_routing is not None:
            self._text_routing.cancel_shadow()
        self.floor.caller(True)
        self.acknowledgements.drop_all()
        self._withdraw()
        self._moved()

    def caller_stopped(self) -> None:
        """Note that the caller stopped speaking."""
        if self.floor.caller_speaking:
            self.observe("caller.turn.ended", turn=self.floor.caller_starts)
        self.floor.caller(False)
        self._moved()
        if self._speech_check_in_due():
            self.request_run()

    def result_arrived(self) -> None:
        """Cut the call in progress that has said nothing, when a result changes what it read."""
        call = self.call
        if call is not None and not call.said and call.plan.cut_by_result():
            call.cut = True

    def _after_call(self) -> None:
        """Ask for one more run once nobody speaks, when anything is still due."""
        self._moved()
        if self._due():
            self.request_run()

    def _due(self) -> bool:
        """Return whether anything waits for a run of the talker."""
        if self.instruction_due or self._undecided():
            return True
        if self._speech_hold_since is not None:
            return self._speech_check_in_due()
        return bool(self.waiting_lines or self.progress_due or self._ready_batch())

    def _moved(self) -> None:
        call = self.call
        if call is not None and not call.said and call.plan.moved(self):
            call.cut = True
        elif call is not None and isinstance(plan := call.plan, Relay) and call.said:
            queued = self._with_owed(plan.batch, plan.queued_before)
            outcome = self._ready_source_outcome(queued, self._latest_delivery())
            stale = self._superseded_by_tool_result(queued) | self._held_for_updates(queued)
            if (outcome is not None and outcome not in plan.batch) or stale.intersection(plan.batch):
                call.cut = True
        idle = not self.floor.caller_speaking and self.call is None and not self.spoken.in_flight() and not self._due()
        self.floor.settle(idle)
        self._word_early()
        if self._wording_changed is not None and not self._wording_changed.done():
            self._wording_changed.set_result(None)

    def _move(self) -> None:
        """Note that something every wording reads moved: a line said or taken back, an instruction, thinking, a cut."""
        self.version += 1
        self._moved()

    def _record_playback(self, line: Line, *, replaces: int | None = None) -> None:
        self.heard_log.presented(line, self.spoken.presentation(line), replaces=replaces)

    def audio_started(self, line: Line) -> None:
        """Attribute the frontend's observed audio start without inferring missing words."""
        self._record_playback(line)
        self.observe(
            "line.audio_started",
            line=line.number,
            line_kind=line.kind.value,
            after_turn=self.floor.caller_starts if not self.floor.caller_speaking else None,
            result_delegations=list(
                dict.fromkeys(
                    item.said.delegation_id for item in line.items if item.answers and item.said.delegation_id
                )
            ),
        )

    def heard(self, line: Line) -> None:
        """Settle playback using recorded words and requeue incomplete Writer replies."""
        if not (line.audio_complete and line.outcome is Outcome.HEARD):
            self._record_playback(line)
        guard = self._presentation_guards.pop(line, None)
        if line.writer_turn is not None:
            if line.writer_turn == self._writer_turn:
                self._incomplete_writer_items.update(line.items)
            self._requeue(line, line.items, queued_before=guard.queued_before if guard is not None else ())
            self._move()
            return
        if line.outcome is Outcome.CUT and line.results and line.heard != line.text:
            played = line.played_prefix_end or 0
            completed = line.confirmed_items | {
                item for end, items in line.item_ends if end <= played for item in items
            }
            self._done(tuple(item for item in line.items if item in completed))
            self._requeue(line, tuple(item for item in line.items if item not in completed))
            self._move()
            return
        elif line.outcome in (Outcome.SYNTHESIS_FAILED, Outcome.PLAYBACK_FAILED) and line.items:
            self._done(tuple(item for item in line.items if item in line.confirmed_items))
            missing = tuple(item for item in line.items if item not in line.confirmed_items)
            if missing:
                self._not_conveyed(missing, line.outcome.value)
        else:
            self._done(line.items)
        self._moved()
        self._resume_after_reply(line)

    def not_heard(self, line: Line, *, audio_exhausted: bool = False) -> None:
        """Return interrupted items to the queue or settle silent items after their audio attempts."""
        if line.outcome is Outcome.CUT or (
            line.items and line.number and not audio_exhausted and not line.audio_started
        ):
            self._record_playback(line)
        else:
            self.heard_log.unsay(line.number)
        guard = self._presentation_guards.pop(line, None)
        if line.writer_turn is not None:
            if (
                audio_exhausted
                and guard is not None
                and line.writer_turn == self._writer_turn
                and not self.floor.caller_speaking
            ):
                fallback = self.relay_fallback(
                    guard.batch,
                    fixed_current=guard.input_stamp == self._input_stamp(guard.batch),
                    queued_before=guard.queued_before,
                )
                if fallback is not None:
                    self.say(fallback)
            else:
                self._requeue(line, line.items, queued_before=guard.queued_before if guard is not None else ())
            self._move()
            return
        if line.items:
            if audio_exhausted:
                self._not_conveyed(line.items, "no_audio")
            else:
                self._requeue(line, line.items)
        self._move()
        self._resume_after_reply(line)

    def _resume_after_reply(self, line: Line) -> None:
        """Schedule work that became eligible when a direct reply settled."""
        if line.kind is LineKind.REPLY and self._due():
            self.request_run()

    def _requeue(self, line: Line, items: Sequence[Owed], *, queued_before: tuple[Owed | Turnover, ...] = ()) -> None:
        if items:
            self.owe_again(items, queued_before=queued_before)
            self.observe("answer.requeued", line=line.number, items=len(items))
            self.request_run()

    def say_again(self, line: Line) -> None:
        """Say ``line`` once more, behind the lines already waiting: it produced no audio."""
        self.say(line)

    def _queue_position_after(self, earlier: tuple[Owed | Turnover, ...]) -> int:
        """Return the insertion position after any older queue entries the batch passed."""
        if not earlier:
            return 0
        earlier_ids = {id(item) for item in earlier}
        return max((index for index, item in enumerate(self.owed, 1) if id(item) in earlier_ids), default=0)

    def _with_owed(
        self, items: tuple[Owed, ...], queued_before: tuple[Owed | Turnover, ...]
    ) -> tuple[Owed | Turnover, ...]:
        queued = tuple(self.owed)
        position = self._queue_position_after(queued_before)
        return (*queued[:position], *items, *queued[position:])

    def owe_again(self, items: Sequence[Owed], *, queued_before: tuple[Owed | Turnover, ...] = ()) -> None:
        """Restore the items in queue order and keep their messages out of the context."""
        position = self._queue_position_after(queued_before)
        for item in reversed(items):
            self.owed.insert(position, item)
            if item.message is not None:
                self.unsaid.add(id(item.message))
        self._take_out({id(item.message) for item in items if item.message is not None})

    def _done(self, items: Sequence[Owed]) -> None:
        """Count each result among ``items`` as said in the work note."""
        for item in items:
            self._incomplete_writer_items.discard(item)
            if item.answers and item.said.delegation_id:
                self.worknote.said(
                    item.said.delegation_id,
                    attribution=item.said.attribution,
                    item_id=item.said.item_id,
                )

    def say(self, line: Line) -> None:
        """Say ``line`` with no model call, in its turn once nobody speaks."""
        if line not in self._presentation_guards:
            self.spoken.register(line)
        self.waiting_lines.append(line)
        self.request_run()

    def _next_line(self) -> Line:
        line = self.waiting_lines.popleft()
        for delegation_id in line.delegation_ids:
            if self.lead_ins.get(delegation_id) is line:
                del self.lead_ins[delegation_id]
        return line

    def _lead_in(self, delegation_id: str, text: str) -> None:
        """Say a delegation's lead-in, which tells the caller about it."""
        request = self.worknote.entries.get(delegation_id)
        line = Line(
            LineKind.LEAD_IN,
            text,
            (delegation_id,),
            tells=(delegation_id,),
            handoff_request=request.parts if request is not None else (),
        )
        self.lead_ins[delegation_id] = line
        self.say(line)

    def _withdraw(self) -> None:
        """Take back the lead-ins not said yet, which the caller's words would cut: a later decision answers them."""
        withdrawn, self.lead_ins = list(self.lead_ins.values()), {}
        self.waiting_lines = deque(line for line in self.waiting_lines if all(line is not w for w in withdrawn))
        for line in withdrawn:
            self.observe("acknowledgement.dropped", delegation_id=line.delegation_ids[0])

    def _own_id(self, kind: str) -> str:
        self._made += 1
        return f"{kind}_{self._made}"

    def _owe(self, entry: Owed | Turnover) -> None:
        """Owe ``entry``; apply an end or handover at the head, unless the call under way words its item."""
        if self._closed:
            return
        self.owed.append(entry)
        while self.owed and isinstance(head := self.owed[0], Turnover) and not self._holds_turnover(head):
            self._turnover(self.owed.popleft())
        self._moved()

    def _holds_turnover(self, entry: Turnover) -> bool:
        if entry.branch_ref is None:
            return self._holds(entry.delegation_id)
        return (
            self.call is not None
            and isinstance(self.call.plan, Relay)
            and any(self._turnover_holds(entry, item) for item in self.call.plan.batch)
        )

    def _holds(self, delegation_id: str) -> bool:
        """Return whether the call under way words an item of ``delegation_id``."""
        return self.call is not None and self.call.plan.holds(delegation_id)

    def ready(self, result: ReadyResult) -> None:
        """Owe a ready result, a ``final_answer`` item, and run once nobody speaks; its line writes it in."""
        message = {"role": "developer", "content": self.prompts.result_label + result.speak}
        self._register(message, RESULT)
        self.unsaid.add(id(message))
        self._owe(Owed(result, LineKind.RESULT, message, answers=True))
        self.request_run()

    def notice(self, delegation_id: str | None, text: str) -> None:
        """Word a task-bound notice once, retaining its fixed line as the writer's fallback."""
        self._notice(delegation_id, text)

    def work_notice(self, delegation_id: str, text: str, attribution: Attribution) -> None:
        """Report only this branch; a combined parent request cannot supply a guessed subject."""
        self._notice(delegation_id, text, attribution=attribution)

    def _notice(self, delegation_id: str | None, text: str, *, attribution: Attribution | None = None) -> None:
        if text.strip():
            entry = (
                self.worknote.branches.get(attribution.branch_ref)
                if attribution is not None
                else self.worknote.entries.get(delegation_id)
            )
            if attribution is not None and entry is not None and not entry.request_known:
                entry = None
            message = None
            said = ReadyResult(delegation_id or "", self._own_id("notice"), text, attribution=attribution)
            if entry is not None:
                content = self.prompts.notice_update.format(request=entry.request, text=text)
                message = {"role": "developer", "content": self.prompts.context_label + content}
                self._register(message, APP_CONTEXT)
                self.unsaid.add(id(message))
                said = NamedNotice(delegation_id, said.item_id, content, text, attribution=attribution)
            self._owe(Owed(said, LineKind.NOTICE, message))
            self.request_run()

    def work_binding(
        self,
        branch_ref: str,
        delegation_id: str,
        *,
        predecessors: tuple[str, ...] = (),
        predecessor_items: tuple[str, ...] = (),
    ) -> None:
        """Associate a host-observed branch with actual unscoped lead-ins, without retagging their identities."""
        self.spoken.bind_work(branch_ref, delegation_id)
        if self._attachment_snapshot is None and (predecessors or predecessor_items):
            self.spoken.retain_continuations(self.reader.ownership.bindings.keys() | self.worknote.branches.keys())
            self.spoken.inherit_work(branch_ref, predecessors, predecessor_items=predecessor_items)

    def work_ended(self, branch_ref: str, delegation_id: str) -> None:
        """End only this branch; defer consuming its spoken context behind its own queued result."""
        branch = self.worknote.branches.get(branch_ref)
        if branch is not None and branch.id != delegation_id:
            return
        self.worknote.branch_ended(branch_ref)
        self._owe(Turnover(delegation_id, branch_ref=branch_ref))
        self._after_call()

    def ended(self, delegation_id: str) -> None:
        """Forget, in its turn, what the caller heard of a delegation that ended with nothing more to say."""
        self._owe(Turnover(delegation_id))
        self._after_call()

    def handed_over(self, delegation_id: str, taker: str) -> None:
        """Move, in its turn, what the caller heard of a delegation to ``taker``, which carries its work."""
        self._owe(Turnover(delegation_id, taker))

    def commentary(self, text: str, delegation_id: str | None = None) -> None:
        """Drop every pending lead-in, then owe the application's commentary, unless blank, for ``delegation_id``."""
        self.acknowledgements.drop_all()
        if not text.strip():
            return
        self._worded(ReadyResult(delegation_id or "", self._own_id("commentary"), text), text)

    def greet(self, instructions: str) -> None:
        """Ask the Writer for the startup greeting without retaining its instructions."""
        greeting = Greeting("", self._own_id("commentary"), instructions, self.lines.greeting)
        self._owe(Owed(greeting, LineKind.COMMENTARY))
        self.request_run()

    def _worded(self, said: ReadyResult, text: str) -> None:
        message = {"role": "developer", "content": self.prompts.context_label + text}
        self._register(message, APP_CONTEXT)
        self.unsaid.add(id(message))
        self._owe(Owed(said, LineKind.COMMENTARY, message))
        self.request_run()

    def thinking(self, text: str) -> None:
        """Drop every pending lead-in, then keep silent context, unless blank, for later decisions and delegations."""
        self.acknowledgements.drop_all()
        if not text.strip():
            return
        self.heard_log.context(text)
        self._append({"role": "developer", "content": self.prompts.context_label + text}, APP_CONTEXT, run=False)
        self._move()

    def typed(self, text: str) -> None:
        """Put the application's typed question into the talker's context, but not into the heard log."""
        if text.strip():
            self._writer_turn += 1
            self._incomplete_writer_items.clear()
        self._append({"role": "developer", "content": self.prompts.context_label + text}, TYPED, run=False)

    async def instruction(self, text: str) -> None:
        """Pin a new direction, cut the line in progress, and decide it in turn; a blank one does nothing."""
        if not text.strip():
            return
        if self._text_routing is not None:
            self._text_routing.cancel_shadow()
        self.instructions.append(text)
        self.heard_log.instruction(text)
        self.instruction_due = True
        self._move()
        if self.talker is not None:
            # An interruption at the talker, not at the pipeline's start: the caller's turn in progress stays.
            await self.talker.queue_frame(InterruptionFrame())
        self.request_run()

    def attach(
        self,
        user: LLMUserAggregator,
        assistant: LLMAssistantAggregator,
        worker: PipelineWorker,
    ) -> None:
        """Hear each assistant turn's end, the caller's idle spells, and the talker's errors in the pipeline."""
        playout: ContextVar[Playback | None] = ContextVar("playout", default=None)
        interrupted_playout: Playback | None = None

        @user.event_handler("on_before_push_frame")
        async def before_caller_turn(_, frame):
            if isinstance(frame, LLMContextUserTurnFrame) and not frame.speculation:
                self.hold_pending_caller_turns()
                self._moved()

        @user.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(_, strategy, message):
            self.caller_stopped()

        @assistant.event_handler("on_before_process_frame")
        async def identify_playout(_, frame):
            nonlocal interrupted_playout
            # Pipecat runs its turn callback in a task that inherits this frame's playback.
            playback = frame.metadata.get(PLAYBACK_KEY)
            playout.set(playback)
            if isinstance(frame, InterruptionFrame) and playback is not None:
                interrupted_playout = playback

        @assistant.event_handler("on_before_push_frame")
        async def bind_playback(aggregator, frame):
            playback = playout.get() or interrupted_playout
            if isinstance(frame, LLMContextAssistantTimestampFrame) and playback is not None:
                # Pipecat has appended the assistant aggregation before emitting its timestamp.
                message = next(
                    (each for each in reversed(aggregator.context.get_messages()) if self.kind_of(each) is SPOKEN),
                    None,
                )
                if message is not None:
                    if playback.line.kind is LineKind.LEAD_IN and playback.outcome is Outcome.HEARD:
                        self._register(message, HANDOFF)
                    elif playback.line.results:
                        self.spoken_messages[id(message)] = playback.line

        @assistant.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message):
            nonlocal interrupted_playout
            playback = playout.get()
            if playback is None and message.interrupted:
                playback, interrupted_playout = interrupted_playout, None
            elif playback is interrupted_playout:
                interrupted_playout = None
            if (
                playback is not None
                and self.spoken.played(playback, message.content)
                and message.interrupted
                and not playback.line.fully_played
            ):
                self._mark_cut(aggregator.context, message.content)
            self.bound()

        @assistant.event_handler("on_after_process_frame")
        async def settle_playout_without_transcript(aggregator, frame):
            nonlocal interrupted_playout
            # An interruption with an open Pipecat turn queues _AssistantTurnInterruptedFrame
            # behind any pending text frames; wait for on_assistant_turn_stopped instead of
            # settling early with an empty transcript.
            if isinstance(frame, InterruptionFrame) and getattr(aggregator, "_assistant_turn_interrupted", False):
                return
            # A boundary with no open Pipecat turn has no callback. Give a queued callback first claim.
            if (playback := frame.metadata.pop(PLAYBACK_KEY, None)) is not None:
                if playback is interrupted_playout:
                    interrupted_playout = None
                asyncio.get_running_loop().call_soon(self.spoken.played, playback, "")

        @user.event_handler("on_user_turn_idle")
        async def on_user_turn_idle(aggregator):
            self.on_user_idle()

        @worker.event_handler("on_pipeline_error")
        async def on_pipeline_error(worker, frame):
            if frame.processor is self.talker:
                self.recover()

    def on_user_idle(self) -> None:
        """Run whatever is still due once the caller has been idle: a turn with no words brings no run."""
        if self._due():
            self.run_requested = False
            self.request_run()

    def _mark_cut(self, context: LLMContext, played: str) -> None:
        if not played:
            return
        message = next((each for each in reversed(context.get_messages()) if self.kind_of(each) is SPOKEN), None)
        if message is None or standard_message_text(message) != played:
            return
        message["content"] = played.rstrip() + self.prompts.cut_mark
        self._move()

    async def _quiet(self, after: float) -> None:
        """Offer a progress line when work has run through a quiet spell of ``after`` seconds."""
        tick = max(0.05, min(1.0, after / 4))
        cap = self.config.delegation.progress_max_per_delegation
        while True:
            await asyncio.sleep(tick)
            self._moved()
            if self._speech_hold_since is not None or not self.floor.idle or self.progress_due is not None:
                continue
            entries = tuple(
                entry for entry in self.worknote.quiet_candidates(cap) if self.clock() - entry.created_at >= after
            )
            if not entries:
                continue
            if self.clock() - max(self.floor.idle_since, self._offered_at) < after:
                continue
            self._offered_at = self.clock()
            self.progress_due = tuple(self.worknote.progress_key(entry) for entry in entries)
            self.request_run()
