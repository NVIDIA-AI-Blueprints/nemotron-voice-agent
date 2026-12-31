# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The LiveKit voice frontend shared by room and Live API sessions."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import replace
from itertools import count, pairwise
from typing import TYPE_CHECKING, Any

from livekit import rtc
from livekit.agents import NOT_GIVEN, Agent, AgentSession, APIError, ModelSettings, llm, tts
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS
from livekit.agents.voice import ErrorEvent, SpeechHandle
from livekit.agents.voice.agent_activity import ActivityClosedError

from nemotron_voice_agent.core.delegation.items import TEXT_PART_TYPES, message_text
from nemotron_voice_agent.core.delegation_contract import (
    CALLER_CONTEXT,
    CALLER_EXCERPT,
    CALLER_EXCERPT_CHARS,
    MAX_TRANSCRIPT_CHARS,
    CallerContext,
    DelegationPort,
    SettleCallerTurn,
)
from nemotron_voice_agent.core.fbl_decision import (
    ACTIONS,
    UNUSABLE,
    CallSpec,
    TalkerDecision,
    after_failure,
    decision_schema,
    floored,
    speech_hold_change,
    unusable_decision,
)
from nemotron_voice_agent.core.fbl_delegations import DelegationReader, ReadyResult
from nemotron_voice_agent.core.fbl_display import DisplaySink, NullDisplay
from nemotron_voice_agent.core.fbl_prompts import Prompts
from nemotron_voice_agent.core.fbl_requests import (
    Layout,
    fit_answer_prefix,
    message_tokens,
    retain_handoff_entries,
)
from nemotron_voice_agent.core.fbl_schedule import (
    held_for_updates,
    ready_batch,
    ready_source_outcome,
    relay_scope,
)
from nemotron_voice_agent.core.fbl_settings import AppWaitConfig, ContextConfig, SpeechHoldConfig
from nemotron_voice_agent.core.fbl_text_decision import (
    WORDING_FAILED,
    TextRouting,
    apply_worded_route,
    routing_state,
    wording_instruction,
)
from nemotron_voice_agent.core.fbl_worknote import WorkNote
from nemotron_voice_agent.core.observe import log_observation
from nemotron_voice_agent.core.work_provenance import Attribution

from .completions import Completions
from .playback import Presentation, record_playback
from .writer import Result, UnfinishedWording, WriterContext, unfinished_wording

if TYPE_CHECKING:
    from nemotron_voice_agent.core.fbl_decision_models import TextDecisionEndpoint

log = logging.getLogger(__name__)


class _VoiceAgent(Agent):
    """Use LiveKit's native turn and speech pipeline with FBL routing in the LLM node."""

    def __init__(self, frontend: Frontend, context: llm.ChatContext):
        super().__init__(instructions=frontend.instructions, chat_ctx=context)
        self.frontend = frontend

    async def on_user_turn_completed(self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage) -> None:
        """Record the committed caller turn as handoff evidence, including silent decisions."""
        if text := new_message.raw_text_content:
            self.frontend.caller_committed(new_message.id, text)

    async def llm_node(
        self, chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> AsyncIterator[str]:
        """Run the Talker after LiveKit commits the caller turn."""
        async with aclosing(self.frontend.route(chat_ctx)) as reply:
            async for speech in reply:
                yield speech


class Frontend:
    """Run the Talker and Writer while LiveKit owns the conversation and audio."""

    def __init__(
        self,
        session: AgentSession,
        completions: Completions,
        delegation: DelegationPort,
        *,
        instructions: str,
        prompts: Prompts,
        structured_routing: bool,
        preset_routing: str = "",
        display: DisplaySink | None = None,
        display_label: str = "delegation_core",
        initial_history: Iterable[Mapping[str, Any]] = (),
        memory: ContextConfig | None = None,
        delegation_settings: AppWaitConfig | None = None,
        speech_hold: SpeechHoldConfig | None = None,
        client_tool_timeout_seconds: float | None = None,
        text_decision: TextDecisionEndpoint | None = None,
    ):
        """Bind a native LiveKit session to dialogue and delegation state."""
        self.session, self.completions = session, completions
        self.model, self.tts = session.llm, session.tts
        self.prompts, self.lines = prompts.cascade, prompts.lines
        self.layout = Layout(self.prompts, preset_routing=preset_routing)
        self._text_routing = TextRouting(text_decision, log_observation) if text_decision else None
        self.memory = memory or ContextConfig()
        self.speech_hold = speech_hold or SpeechHoldConfig()
        self.instructions = instructions or prompts.text("Talker", "generic")
        self.sequence = count()
        self._input_revision = 0
        self._current_handoffs: set[str] = set()
        self._notes: list[tuple[int, str]] = []
        self._pending_notes: list[tuple[int, str]] = []
        self._instructions: list[str] = []
        seed = llm.ChatContext()
        for item in initial_history:
            parts = item.get("content")
            text = (
                parts
                if isinstance(parts, str)
                else "\n".join(part["text"] for part in parts or [] if part.get("type") in TEXT_PART_TYPES)
            )
            role = item.get("role")
            if text and role == "developer":
                self._instructions.append(text)
            elif text and role == "user" and text.startswith((self.prompts.result_label, self.prompts.context_label)):
                self._remember_note(text)
            elif text and role in ("user", "assistant"):
                seed.add_message(role=role, content=text)
        self.agent = _VoiceAgent(self, seed)
        self.delegation = delegation
        self.display, self.display_label = display or NullDisplay(), display_label
        hints = self.prompts.call_hints
        self._routing_spec = CallSpec("talker", ACTIONS, hints.talker, hints.lead_in)
        self.routing_format = self._routing_format(ACTIONS) if structured_routing else None

        self.caller_turns: list[tuple[int, str]] = []
        self._latest_caller_request: str | None = None
        self._transcript_pending = False
        self._pending_caller_turns: dict[str, SettleCallerTurn | None] = {}
        self._caller_sequences: dict[str, int] = {}
        self._playback: list[dict] = []
        self._pending: list[Result] = []
        self._writer_waiting: set[Result] = set()
        self._resume_waiting: set[str] = set()
        self._publications: set[tuple[str, str]] = set()
        self._speech: dict[str, Presentation] = {}
        self._speech_hold_since: float | None = None
        self._speech_check_in_timer: asyncio.TimerHandle | None = None
        self._speech_check_in_due = False
        self._closed = False
        self._routing = 0
        self._turn_revision = 0
        self._ack_revision = 0
        self._ready = asyncio.Event()
        self._presenter: asyncio.Task | None = None
        self._draft: asyncio.Task | None = None
        self._app_turn: asyncio.Task | None = None
        self._acknowledgements: dict[str, asyncio.Task] = {}
        self.worknote = WorkNote(
            self.prompts,
            tracks=delegation.reports_events,
            clock=time.monotonic,
            observe=self._observe_delegation,
        )
        self.reader = DelegationReader(
            self.worknote,
            self,
            self.display,
            self.lines,
            display_label=display_label,
            app_wait_seconds=(delegation_settings or AppWaitConfig()).app_wait_seconds,
            client_tool_timeout_seconds=client_tool_timeout_seconds,
            item_text=message_text,
            observe=self._observe_delegation,
            outcome_arrived=self._outcome_arrived,
        )

        self.writer_context = WriterContext(self.layout, self.worknote, self.reader.ownership)

        self.session.on("user_state_changed", self._user_state_changed)
        self.session.on("user_input_transcribed", self._user_input_transcribed)
        self.session.on("agent_false_interruption", self._release_transcript)
        self.session.on("agent_state_changed", lambda _: self._ready.set())
        self.session.on("speech_created", self._speech_created)
        self.session.on("error", self._speech_error)

    async def start(self, room: rtc.Room | None = None, *, record: bool | dict = False) -> None:
        """Start the frontend with a native room or preconfigured session I/O."""
        self.delegation.listen(self.reader)
        await self.session.start(self.agent, room=room if room is not None else NOT_GIVEN, record=record)
        self._presenter = asyncio.create_task(self._present(), name="livekit-frontend-writer")
        self._ready.set()

    async def aclose(self) -> None:
        """Stop queued speech and close the LiveKit session."""
        if self._closed:
            return
        self._closed = True
        self._cancel_speech_check_in()
        self.reader.close()
        for message_id in tuple(self._pending_caller_turns):
            self._discard_caller_turn(message_id)
        tasks = [
            task
            for task in (self._presenter, self._app_turn, self._draft, *self._acknowledgements.values())
            if task is not None
        ]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await self.session.aclose()
        finally:
            try:
                if self._text_routing is not None:
                    await self._text_routing.aclose()
            finally:
                await self.completions.aclose()

    def set_muted(self, muted: bool) -> None:
        """Gate audio at the native session input."""
        self.session.input.set_audio_enabled(not muted)

    async def append_instructions(self, text: str, delegation_id: str | None = None) -> None:
        """Keep the new direction and let the Talker act on it after settling current speech."""
        if not text.strip():
            return
        self._new_input()
        self._instructions.append(text)
        self._invalidate_turn()
        if self._app_turn is not None:
            self._app_turn.cancel()
        self._app_turn = asyncio.create_task(self._reconsider(), name="livekit-frontend-instructions")

    async def _reconsider(self) -> None:
        try:
            await self.session.interrupt()
            if self.session.user_state != "speaking":
                self.session.generate_reply()
        except RuntimeError:
            if not self._closed:
                log.warning("could not apply the LiveKit frontend instruction", exc_info=True)

    async def append_thinking(self, text: str, delegation_id: str | None = None) -> None:
        """Keep application context without starting speech."""
        self._ack_revision += 1
        if text:
            self._remember_note(f"{self.prompts.transcript.context}: {text}")

    async def append_commentary(self, text: str, delegation_id: str | None = None) -> None:
        """Queue an application update for the Writer."""
        self._ack_revision += 1
        if delegation_id is not None:
            self._resume_waiting.discard(delegation_id)
        if text.strip():
            self._new_input()
            self._pending.append(Result(delegation_id or "", "", text))
            self._ready.set()

    def typed(self, text: str) -> None:
        """Record typed application input alongside the voice context."""
        if text:
            self._remember_note(f"{self.prompts.typed_request_label} {text}")

    def _remember_note(self, text: str) -> None:
        self._new_input()
        entry = (next(self.sequence), text)
        self._pending_notes.append(entry)
        remaining = self.memory.context_tokens - message_tokens({"role": "user", "content": text})
        if remaining < 0:
            return
        for index in reversed(range(len(self._notes))):
            remaining -= message_tokens({"role": "user", "content": self._notes[index][1]})
            if remaining < 0:
                del self._notes[: index + 1]
                break
        self._notes.append(entry)

    def _new_input(self) -> None:
        if self._text_routing is not None:
            self._text_routing.cancel_shadow()
        self._input_revision += 1
        self._current_handoffs.clear()

    def frontend_history(self) -> dict:
        """Return the native conversation and its app instructions."""
        return {
            "model": self.completions.model_name,
            "prompt": [{"source": "instructions", "text": self._app_instructions()}],
            "messages": [
                {"role": item.role, "content": item.raw_text_content, "interrupted": item.interrupted}
                for item in self.agent.chat_ctx.items
                if isinstance(item, llm.ChatMessage)
            ],
        }

    def history(self) -> dict:
        """Return public history without private worker and playback identities."""
        return {
            "frontend": self.frontend_history(),
            "backend": {
                "busy": bool(self.worknote.open()),
                "pending": [{"kind": "context", "text": text} for _, text in self._notes],
            },
        }

    def _invalidate_turn(self) -> None:
        self._turn_revision += 1
        if self._draft is not None:
            self._draft.cancel()

    def _user_state_changed(self, event) -> None:
        if event.new_state == "speaking":
            if self._text_routing is not None:
                self._text_routing.cancel_shadow()
            self._ack_revision += 1
            self._invalidate_turn()
        self._ready.set()

    def _user_input_transcribed(self, event) -> None:
        if event.is_final and event.transcript.strip():
            self._transcript_pending = True

    def _release_transcript(self, _event) -> None:
        self._transcript_pending = False
        self._ready.set()

    def caller_committed(self, message_id: str, text: str) -> None:
        """Hold Core dispatch as soon as LiveKit commits the caller's transcript."""
        self._new_input()
        self._writer_waiting.clear()
        self._transcript_pending = False
        self._latest_caller_request = None
        sequence = next(self.sequence)
        self._caller_sequences[message_id] = sequence
        self.caller_turns.append((sequence, text))
        begin = getattr(self.delegation, "begin_caller_turn", None)
        self._pending_caller_turns[message_id] = begin() if callable(begin) else None

    def _discard_caller_turn(self, message_id: str) -> None:
        if message_id in self._pending_caller_turns:
            settle = self._pending_caller_turns.pop(message_id)
            if settle is not None:
                settle(routing_failed=True)
            self._ready.set()

    def _speech_created(self, event) -> None:
        handle = event.speech_handle
        handle.add_done_callback(self._record_playout)
        if event.source == "generate_reply" and handle.input_details.modality == "audio" and self._pending_caller_turns:
            message_id = next(reversed(self._pending_caller_turns))
            handle.add_done_callback(lambda _: self._discard_caller_turn(message_id))

    def _speech_error(self, event: ErrorEvent) -> None:
        failure = event.error
        if not isinstance(failure, tts.TTSError) or failure.recoverable or self._closed:
            return
        handle = self.session.current_speech
        if handle is None or (speech := self._speech.get(handle.id)) is None:
            return
        speech.failure = failure
        if not isinstance(failure.error, APIError) or not failure.error.retryable:
            return
        if speech.earlier_playback is not None and not (
            speech.earlier_playback["audio_started"] and any(self._current(result) for result in speech.results)
        ):
            return
        failure.recoverable = True
        if not handle.interrupted and not handle.done():
            speech.interrupted_by_tts = True
            handle.interrupt(force=True)

    def interrupted_by_tts(self, item_id: str) -> bool:
        """Identify a conversation item cut by recovery on its active speech handle."""
        handle = self.session.current_speech
        if handle is None or (speech := self._speech.get(handle.id)) is None:
            return False
        return speech.interrupted_by_tts and any(item.id == item_id for item in handle.chat_items)

    def _app_instructions(self) -> str:
        return "\n\n".join((self.instructions, *self._instructions))

    def _history_messages(self, history: llm.ChatContext) -> list[dict]:
        """Read native conversation text and remember the caller turns it already contains."""
        return [
            {"role": item.role, "content": text, "sequence": self._caller_sequences.get(item.id)}
            for item in history.items
            if isinstance(item, llm.ChatMessage)
            and item.role in ("user", "assistant")
            and (text := item.raw_text_content)
        ]

    def _fit_history(
        self,
        history: list[dict],
        build: Callable[[list[dict], Sequence[str]], list[dict]],
        *,
        notes: Sequence[tuple[int, str]] = (),
    ) -> list[dict] | None:
        boundaries = [0, *(index for index, row in enumerate(history[1:], 1) if row["role"] == "user")]
        drops = []
        for start, stop in pairwise(boundaries):
            sequence = history[start]["sequence"]
            drops.append((sequence if sequence is not None else -1, stop, 0))
        drops.extend((sequence, 0, index) for index, (sequence, _) in enumerate(notes, 1))
        start = first_note = 0
        for _, next_turn, next_note in [(0, 0, 0), *sorted(drops)]:
            start = max(start, next_turn)
            first_note = max(first_note, next_note)
            messages = build(history[start:], [text for _, text in notes[first_note:]])
            if sum(map(message_tokens, messages)) <= self.memory.context_tokens:
                return messages
        return None

    def _routing_format(self, actions: tuple[str, ...]) -> dict:
        spec = replace(self._routing_spec, actions=actions)
        return {
            "type": "json_schema",
            "json_schema": {"name": "voice_decision", "strict": True, "schema": decision_schema(spec)},
        }

    def _routing_messages(self, history: llm.ChatContext, *, wording: str = "") -> list[dict] | None:
        messages = self._history_messages(history)
        instructions, work = self._app_instructions(), self.worknote.line()
        hold = self.prompts.speech_hold_note if self._held else ""

        def build(retained: list[dict], notes: Sequence[str]) -> list[dict]:
            note = "\n\n".join(filter(None, (hold, *notes)))
            request = self.layout.routing(instructions, work, note, wording=wording)
            if retained and retained[-1]["role"] == "user":
                request = replace(request, latest_turn_start=retained[-1])
            return request.messages(retained)

        return self._fit_history(messages, build, notes=self._notes)

    async def route(self, history: llm.ChatContext) -> AsyncIterator[str]:
        """Route a committed turn and yield only its local speech or acknowledgment."""
        revision = self._turn_revision
        caller_turn_count = len(self._caller_sequences)
        self._routing += 1
        caller_items = [
            item
            for item in history.items
            if isinstance(item, llm.ChatMessage) and item.id in self._pending_caller_turns
        ]
        settlements = [self._pending_caller_turns.pop(item.id) for item in caller_items]
        work_open = bool(self.worknote.open())
        routing_failed = True
        released = ""
        speech = ""
        selected = None
        selected_turn = False
        input_revision = self._input_revision
        snapshot = None

        def work_state() -> tuple:
            return self.worknote.routing_revision(), tuple(self._pending), self._held

        def selection_is_stale() -> bool:
            return (
                selected is not None
                and not released
                and (input_revision != self._input_revision or snapshot != work_state())
            )

        def turn_is_current() -> bool:
            return (
                not self._closed
                and revision == self._turn_revision
                and self.session.user_state != "speaking"
                and (
                    not selected_turn
                    or (
                        caller_turn_count == len(self._caller_sequences)
                        and not self._transcript_pending
                        and not self._pending_caller_turns
                    )
                )
            )

        try:
            try:
                messages = self._routing_messages(history)
                decision = None
                if self._text_routing is not None and caller_items and messages is not None:
                    route_mode = self._text_routing.mode == "route"
                    snapshot = work_state() if route_mode else None
                    transcript_pending = self._transcript_pending
                    decision = await self._route_with_text_decision(caller_items, messages)
                    if (
                        self._closed
                        or revision != self._turn_revision
                        or self.session.user_state == "speaking"
                        or (
                            route_mode
                            and (
                                caller_turn_count != len(self._caller_sequences)
                                or (self._transcript_pending and not transcript_pending)
                            )
                        )
                    ):
                        return
                    work_changed = snapshot is not None and snapshot != work_state()
                    if input_revision != self._input_revision or work_changed:
                        if self._pending_caller_turns:
                            return
                        decision = None
                        work_open = bool(self.worknote.open())
                        messages = self._routing_messages(history)
                response_format = self.routing_format
                if decision is not None and decision.action != "wait":
                    if constrained := self._routing_messages(history, wording=wording_instruction(decision.action)):
                        selected, messages = decision, constrained
                        selected_turn = True
                        if response_format is not None:
                            response_format = self._routing_format((selected.action,))
                    decision = None
                if messages is None:
                    decision = TalkerDecision("speak", self.lines.apology, {"recovery": "context_budget"})
                elif decision is None:
                    loop = asyncio.get_running_loop()
                    deadline = loop.time() + DEFAULT_API_CONNECT_OPTIONS.timeout
                    while True:
                        stale = False
                        try:
                            async with aclosing(
                                self.completions.route(messages, response_format=response_format, held=self._held)
                            ) as reply:
                                while True:
                                    if loop.time() >= deadline:
                                        raise TimeoutError("LiveKit Talker decision timed out")
                                    async with asyncio.timeout_at(deadline):
                                        part = await anext(reply, None)
                                    if part is None:
                                        raise RuntimeError("Talker stream ended without a routing decision")
                                    if not turn_is_current():
                                        return
                                    if stale := selection_is_stale():
                                        break
                                    if isinstance(part, TalkerDecision):
                                        decision = (
                                            apply_worded_route(selected, part, apology=self.lines.apology)
                                            if selected is not None
                                            else part
                                        )
                                        break
                                    if selected is not None and selected.action == "delegate":
                                        continue
                                    if part.startswith(released) and (words := part[len(released) :]) and part.strip():
                                        if self._held:
                                            return
                                        released = part
                                        yield words
                        except Exception:
                            if selected is None:
                                raise
                            log.warning("LiveKit selected Talker wording failed", exc_info=True)
                            decision = apply_worded_route(
                                selected, unusable_decision({}, "incomplete_output"), apology=self.lines.apology
                            )
                        if stale or selection_is_stale():
                            decision = TalkerDecision("speak", self.lines.apology, {"recovery": WORDING_FAILED})
                        if (
                            selected is None
                            or decision.diagnostics.get("recovery") != WORDING_FAILED
                            or released
                            or loop.time() >= deadline
                        ):
                            break
                        if not turn_is_current():
                            return
                        selected, response_format = None, self.routing_format
                        work_open = bool(self.worknote.open())
                        messages = self._routing_messages(history)
                        if messages is None:
                            decision = TalkerDecision("speak", self.lines.apology, {"recovery": "context_budget"})
                            break
            except Exception:
                log.warning("LiveKit Talker failed", exc_info=True)
                decision = (
                    apply_worded_route(selected, unusable_decision({}, "incomplete_output"), apology=self.lines.apology)
                    if selected is not None
                    else after_failure({"recovery": "talker_failed"}, work_open=work_open, holding=self.lines.holding)
                )
            recovery = decision.diagnostics.get("recovery")
            routing_failed = recovery in UNUSABLE or recovery in (
                "context_budget",
                "holding",
                "talker_failed",
                WORDING_FAILED,
            )
            decision = floored(decision, work_open=work_open, holding=self.lines.holding)
            if not turn_is_current():
                routing_failed = True
                return
            if released and (routing_failed or decision.action != "speak" or not decision.speech.startswith(released)):
                routing_failed = True
                return
            if self._text_routing is not None:
                self._text_routing.record_talker(tuple(item.id for item in caller_items), decision)
            hold = speech_hold_change(decision, from_caller=bool(settlements), routing_failed=routing_failed)
            if hold is not None:
                self._set_speech_hold(hold)
            if decision.action == "delegate":
                ack_revision = self._ack_revision
                try:
                    delegation_id = await self._delegate()
                except Exception:
                    log.warning("LiveKit delegation was refused", exc_info=True)
                    routing_failed = True
                    speech = self.lines.refusal if revision == self._turn_revision and not self._held else ""
                else:
                    routing_failed = False
                    if settlements and revision == self._turn_revision:
                        self._latest_caller_request = delegation_id
                    speech = self._acknowledgement(delegation_id, decision.lead_in, ack_revision)
            elif not self._held:
                speech = decision.speech[len(released) :]
        finally:
            for settle in settlements:
                if settle is not None:
                    settle(routing_failed=routing_failed)
            self._routing -= 1
            self._ready.set()
        if speech:
            yield speech

    async def _route_with_text_decision(
        self, caller_items: Sequence[llm.ChatMessage], messages: Sequence[dict]
    ) -> TalkerDecision | None:
        """Classify a stable caller turn under the configured decision mode."""
        text_routing = self._text_routing
        assert text_routing is not None
        caller_turn = "\n".join(item.raw_text_content or "" for item in caller_items).strip()
        if not caller_turn:
            return None

        def current_state() -> tuple[bool, bool, bool]:
            work = bool(self.worknote.open() or self.reader.open or self.reader.requests)
            pending = bool(self._pending or self.worknote.answer_ready() or self.session.agent_state == "speaking")
            return work, pending, self._held

        work_open, pending, held = current_state()
        single_turn = len(caller_items) == 1 and not (self._transcript_pending or self._pending_caller_turns)
        route_mode = text_routing.mode == "route"
        if route_mode and (not single_turn or held):
            return None
        state = routing_state(caller_turn, messages, work_open=work_open, answer_pending=pending, speech_held=held)
        decision = await text_routing.decide(
            state,
            tuple(item.id for item in caller_items),
            idle=single_turn and not (work_open or pending or held),
        )
        if self._transcript_pending or self._pending_caller_turns:
            return None
        if decision is None:
            return None
        current = current_state()
        safely_routed = current == (work_open, pending, held) if route_mode else not any(current)
        if not safely_routed:
            return None
        return decision

    async def _delegate(self) -> str:
        revision = self._input_revision
        caller_turns, playback, pending_notes = self.caller_turns[:], self._playback[:], self._pending_notes[:]
        words = self.prompts.transcript
        costs = {sequence: len(f"{words.caller}: {text}\n") for sequence, text in caller_turns}
        costs.update((sequence, len(text) + 1) for sequence, text in pending_notes if len(text) < MAX_TRANSCRIPT_CHARS)
        optional = {}
        for receipt in playback:
            entries = optional if receipt["playback_state"] == "not_heard" else costs
            entries[receipt["sequence"]] = len(f"{words.agent}: {json.dumps(receipt, ensure_ascii=False)}\n")
        required = {caller_turns[-1][0]} if caller_turns else set()
        latest_audio = next((row for row in reversed(playback) if row["audio_started"]), None)
        if latest_audio is not None:
            required.add(latest_audio["sequence"])
        omitted_result = next((row for row in reversed(playback) if row["playback_state"] == "not_conveyed"), None)
        if omitted_result is not None:
            required.add(omitted_result["sequence"])
        result = next((row for row in reversed(playback) if row["results"] and row["audio_started"]), None)
        kept = retain_handoff_entries(
            costs, required=required, preferred=result["sequence"] if result is not None else None, optional=optional
        )
        notes = [text for sequence, text in pending_notes if sequence in kept]
        notes_complete = len(notes) == len(pending_notes)
        if costs.keys() - kept or not notes_complete:
            notes.insert(0, words.omitted)
        context: CallerContext = {
            "caller_turns": [turn for turn in caller_turns if turn[0] in kept],
            "playback": [row for row in playback if row["sequence"] in kept],
            "notes": notes + [f"{words.instruction}: {t}" for t in self._instructions],
        }
        if self.worknote.answer_ready():
            context["notes"].append(self.prompts.transcript.unheard)
        caller = "\n".join(text for _, text in context["caller_turns"])
        reservation = self.worknote.reserve(caller)
        try:
            delegation_id = await self.delegation.delegate(
                [
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": "\n".join((caller, *context["notes"]))}],
                        CALLER_EXCERPT: caller[-CALLER_EXCERPT_CHARS:],
                        CALLER_CONTEXT: context,
                    }
                ]
            )
        except (Exception, asyncio.CancelledError):
            self.worknote.release(reservation)
            raise
        self.worknote.confirm(reservation, delegation_id)
        self.worknote.remember_request_turns(delegation_id, tuple(context["caller_turns"]))
        self.display.started(delegation_id, caller_turns[-1][1] if caller_turns else "")
        if revision == self._input_revision and notes_complete:
            self._current_handoffs.add(delegation_id)
        if caller_turns:
            self.caller_turns = [turn for turn in self.caller_turns if turn[0] > caller_turns[-1][0]]
        if playback:
            self._playback = [row for row in self._playback if row["sequence"] > playback[-1]["sequence"]]
        if pending_notes:
            last_note = pending_notes[-1][0]
            self._pending_notes = [entry for entry in self._pending_notes if entry[0] > last_note]
        if (
            self.delegation.reports_events
            and delegation_id not in self.reader.ended
            and caller
            and any(item.unfinished and item.resume_after is None for item in self._pending)
        ):
            self._resume_waiting.add(delegation_id)
            self._pending = [
                replace(item, resume_after=delegation_id) if item.unfinished and item.resume_after is None else item
                for item in self._pending
            ]
        return delegation_id

    def _acknowledgement(self, delegation_id: str, text: str, revision: int) -> str:
        if not text.strip():
            return ""

        def applies() -> bool:
            return (
                not self._closed
                and not self._held
                and revision == self._ack_revision
                and self.session.user_state != "speaking"
                and (not self.delegation.reports_events or delegation_id in self.reader.open)
                and all(result.delegation != delegation_id for result in self._pending)
            )

        delay = self.delegation.acknowledgement_delay_ms
        if delay == 0:
            return text if applies() else ""

        async def later() -> None:
            await asyncio.sleep(delay / 1000)
            if not applies():
                return
            try:
                if self.session.agent_state != "listening":
                    await self.session.wait_for_idle()
                if applies():
                    self.session.say(text)
            except (ActivityClosedError, RuntimeError):
                log.debug("LiveKit delayed acknowledgement could not be scheduled", exc_info=True)

        def done(ended: asyncio.Task) -> None:
            if self._acknowledgements.get(delegation_id) is ended:
                del self._acknowledgements[delegation_id]
            if not ended.cancelled() and (error := ended.exception()) is not None:
                log.warning("LiveKit delayed acknowledgement failed", exc_info=error)

        task = asyncio.create_task(later(), name="livekit-delegation-acknowledgement")
        self._acknowledgements[delegation_id] = task
        task.add_done_callback(done)
        return ""

    def _observe_delegation(self, event: str, **fields: object) -> None:
        log.debug("%s %s", event, fields)
        self._ready.set()

    def _outcome_arrived(self, delegation_id: str) -> None:
        if (task := self._acknowledgements.pop(delegation_id, None)) is not None:
            task.cancel()
        if delegation_id not in self.reader.open:
            self.ended(delegation_id)

    def ready(self, result: ReadyResult) -> None:
        """Queue the shared reader's spoken publication for the Writer."""
        key = (result.delegation_id, result.item_id)
        if result.item_id and key in self._publications:
            return
        if result.item_id:
            self._publications.add(key)
        if not result.speak.strip():
            self.worknote.said(result.delegation_id, attribution=result.attribution, item_id=result.item_id)
            return
        self._pending.append(
            Result(
                result.delegation_id,
                result.item_id,
                result.speak,
                result.attribution,
                routing_question=result.routing_question,
                source_outcome=result.source_outcome,
            )
        )
        self._ready.set()

    def notice(self, delegation_id: str | None, text: str) -> None:
        """Queue a notice from the shared delegation lifecycle."""
        self._pending.append(Result(delegation_id or "", "", text, answer=False))
        self._ready.set()

    def ended(self, delegation_id: str) -> None:
        """Release wording held for a delegation that has settled."""
        self._resume_waiting.discard(delegation_id)
        self._ready.set()

    def handed_over(self, delegation_id: str, taker: str) -> None:
        """Follow a verified handover while preserving publication identities."""
        if delegation_id in self._resume_waiting:
            self._resume_waiting.remove(delegation_id)
            self._resume_waiting.add(taker)
            self._pending = [
                replace(item, resume_after=taker) if item.resume_after == delegation_id else item
                for item in self._pending
            ]
        self._ready.set()

    def work_binding(
        self,
        branch_ref: str,
        delegation_id: str,
        *,
        predecessors: tuple[str, ...] = (),
        predecessor_items: tuple[str, ...] = (),
    ) -> None:
        """Recheck the speech queue after the reader updates its bindings."""
        self._ready.set()

    def work_ended(self, branch_ref: str, delegation_id: str) -> None:
        """Settle the branch without ending any of the response's siblings."""
        branch = self.worknote.branches.get(branch_ref)
        if branch is None or branch.id == delegation_id:
            self.worknote.branch_ended(branch_ref)
            self._ready.set()

    def work_notice(self, delegation_id: str, text: str, attribution: Attribution) -> None:
        """Keep a branch notice associated with its actual work."""
        self._pending.append(Result(delegation_id, "", text, attribution, answer=False))
        self._ready.set()

    def _current(self, result: Result) -> bool:
        attribution = result.attribution
        if attribution is None or attribution.committed:
            return True
        if (binding := self.reader.ownership.bindings.get(attribution.branch_ref)) is None:
            return True
        return (attribution.owner_ref, attribution.binding_revision) == (binding.owner_ref, binding.revision)

    def _raw_current(self, result: Result) -> bool:
        """Allow fallback speech only from a known publication whose handoff contains the latest input."""
        return result.delegation in self._current_handoffs and self.worknote.publication_current(
            result.delegation, result.attribution
        )

    @property
    def _held(self) -> bool:
        return self._speech_hold_since is not None

    def _set_speech_hold(self, hold: bool) -> None:
        self._cancel_speech_check_in()
        loop = asyncio.get_running_loop()
        self._speech_hold_since = loop.time() if hold else None
        delay = self.speech_hold.pause_check_in_seconds
        if hold and delay is not None and self.prompts.speech_check_in:
            self._speech_check_in_timer = loop.call_later(delay, self._wake_speech_check_in)

    def _cancel_speech_check_in(self) -> None:
        self._speech_check_in_due = False
        if self._speech_check_in_timer is not None:
            self._speech_check_in_timer.cancel()
            self._speech_check_in_timer = None

    def _wake_speech_check_in(self) -> None:
        self._speech_check_in_timer = None
        if self._held and not self._closed:
            self._speech_check_in_due = True
            self._ready.set()

    def _can_speak(self) -> bool:
        return (
            not self._routing
            and not self._transcript_pending
            and not self._pending_caller_turns
            and not self._closed
            and self.session.user_state != "speaking"
            and self.session.agent_state == "listening"
        )

    def _can_present(self) -> bool:
        return bool(self._pending) and not self._held and self._can_speak()

    async def _speech_check_in(self) -> None:
        since = self._speech_hold_since
        if since is None:
            return
        self._speech_check_in_due = False
        revision = self._turn_revision
        elapsed = int(asyncio.get_running_loop().time() - since)
        request = self.layout.speech_check_in(self._app_instructions(), elapsed)
        history = self._history_messages(self.agent.chat_ctx)
        messages = self._fit_history(history, lambda retained, _: request.messages(retained))
        if messages is None:
            return
        self._draft = asyncio.create_task(self.completions.write(messages))
        try:
            speech = await self._draft
        except asyncio.CancelledError:
            if self._closed or asyncio.current_task().cancelling():
                raise
            return
        except Exception:
            log.warning("LiveKit pause check-in failed", exc_info=True)
            return
        finally:
            self._draft = None
        if (
            speech
            and revision == self._turn_revision
            and since == self._speech_hold_since
            and self._can_speak()
            and (handle := self._schedule_speech(speech)) is not None
        ):
            await handle.wait_for_playout()

    def _writer_messages(
        self, batch: Sequence[Result], earlier: Sequence[Result], history: list[dict], notes: Sequence[str] = ()
    ) -> list[dict]:
        return self.writer_context.messages(batch, earlier, history, notes, application=self._app_instructions())

    def _fit_writer(
        self, batch: list[Result], earlier: list[Result]
    ) -> tuple[list[Result], list[Result], list[dict] | None]:
        history = self._history_messages(self.agent.chat_ctx)
        messages = self._writer_messages(batch, earlier, history, [text for _, text in self._notes])
        if sum(map(message_tokens, messages)) <= self.memory.context_tokens:
            return batch, earlier, messages

        def fits(prefix: tuple[Result, ...]) -> bool:
            background = earlier if len(prefix) == len(batch) else self.writer_context.earlier_for(prefix, earlier)
            rendered = self._writer_messages(prefix, background, history)
            return sum(map(message_tokens, rendered)) <= self.memory.context_tokens

        selected, background = tuple(batch), earlier
        if not self._notes or not fits(selected):
            selected = fit_answer_prefix(
                selected, range(1, len(batch) + 1), fits, earlier_results=self.writer_context.earlier_ready
            )
            background = self.writer_context.earlier_for(selected, earlier)
        messages = self._fit_history(
            history,
            lambda retained, notes: self._writer_messages(selected, background, retained, notes),
            notes=self._notes,
        )
        return list(selected), background, messages

    def _ready_results(self) -> tuple[list[Result], list[Result]]:
        pending = [item for item in self._pending if self._current(item)]
        ready = {item.delegation for item in pending if item.answer and not item.unfinished}
        replaced = self.writer_context.earlier_ready(pending)
        held = held_for_updates(
            pending,
            lambda item: item.ready_result if item.answer else None,
            ownership=self.reader.ownership,
            worknote=self.worknote,
        )

        def blocked(item: Result) -> bool:
            return (
                item in held
                or item in replaced
                or item in self._writer_waiting
                or item.resume_after in self._resume_waiting
                or item.resume_after in ready
            )

        outcome = ready_source_outcome(
            pending,
            self._latest_caller_request,
            result_of=lambda item: item.ready_result if item.answer and not item.unfinished else None,
            blocked=blocked,
        )
        batch = (
            (outcome,)
            if outcome is not None
            else ready_batch(
                pending,
                blocked=blocked,
                individual=lambda item: (
                    not item.worded or bool(item.attribution and item.attribution.individual_playback)
                ),
                scope=lambda item: relay_scope(item.ready_result, self.prompts),
            )
        )
        earlier = [
            item
            for item in pending
            if item in replaced or (item.unfinished and (item.unfinished_group is None or item not in held))
        ]
        return list(batch), self.writer_context.earlier_for(batch, earlier) if batch else []

    def _writer_selected(self, batch: list[Result], earlier: list[Result]) -> bool:
        eligible, context = self._ready_results()
        return eligible[: len(batch)] == batch and self.writer_context.earlier_for(batch, context) == earlier

    def _take_answers(
        self, batch: list[Result], earlier: list[Result], spoken: list[Result], *, drafted: bool
    ) -> list[Result]:
        """Remove the selected results and carry resumed publications through playout."""
        superseded = self.writer_context.earlier_ready((*batch, *earlier), current=batch) if earlier else set()
        resumed = (
            [result for result in earlier if result.unfinished_group is not None and result not in superseded]
            if drafted and spoken
            else []
        )
        if not drafted:
            earlier = [result for result in earlier if result in superseded]
        used = {id(result) for result in (*batch, *earlier)}
        self._pending = [result for result in self._pending if id(result) not in used]
        self._writer_waiting.difference_update((*batch, *earlier))
        self._settle_results([result for result in batch if result not in spoken], not_conveyed=True)
        self._settle_results(
            [result for result in earlier if result not in resumed], not_conveyed=not (drafted and spoken)
        )
        return [*spoken, *resumed]

    async def _present_writer_stream(
        self, batch: list[Result], earlier: list[Result], messages: list[dict], revision: int
    ) -> bool:
        """Present a streamed draft. Return false when the Worker fallback can play."""
        caller_turns = len(self.caller_turns)
        async with aclosing(self.completions.write_stream(messages)) as reply:
            self._draft = asyncio.create_task(anext(reply))
            try:
                first = await self._draft
            except asyncio.CancelledError:
                if self._closed or asyncio.current_task().cancelling():
                    raise
                return True
            except Exception:
                log.warning("LiveKit Writer failed", exc_info=True)
                return False
            finally:
                self._draft = None

            if revision != self._turn_revision or not self._can_present() or not self._writer_selected(batch, earlier):
                return True
            if isinstance(first, TalkerDecision):
                if first.action != "speak":
                    return False
                if first.speech:
                    await self._say_result(first.speech, batch, revision, drafted=True, selection=(batch, earlier))
                else:
                    self._take_answers(batch, earlier, [], drafted=True)
                return True

            speech = Presentation("", batch, None, drafted=True, awaiting_writer=True)

            def applies() -> bool:
                return (
                    not self._closed
                    and not self._held
                    and revision == self._turn_revision
                    and not self._routing
                    and not self._transcript_pending
                    and not self._pending_caller_turns
                    and self.session.user_state != "speaking"
                    and self._writer_selected(batch, earlier)
                )

            async def words() -> AsyncIterator[str]:
                if not applies():
                    return
                speech.text = first
                yield first
                try:
                    async for part in reply:
                        if not applies():
                            return
                        if isinstance(part, TalkerDecision):
                            if part.action == "speak" and part.speech.startswith(speech.text):
                                unspoken = part.speech[len(speech.text) :]
                                speech.text = part.speech
                                speech.awaiting_writer = False
                                speech.results = self._take_answers(batch, earlier, batch, drafted=True)
                                if unspoken:
                                    yield unspoken
                            return
                        speech.text += part
                        yield part
                except Exception:
                    log.warning("LiveKit Writer failed", exc_info=True)

            async with aclosing(words()) as source:
                await self._say_result(source, batch, revision, presentation=speech)

            if not speech.awaiting_writer:
                return True
            if speech.interrupted or (speech.playback and speech.playback["audio_started"]):
                if caller_turns == len(self.caller_turns):
                    self._writer_waiting.update(batch)
                return True
            return (
                revision != self._turn_revision or not self._can_present() or not self._writer_selected(batch, earlier)
            )

    async def _present(self) -> None:
        while not self._closed:
            await self._ready.wait()
            self._ready.clear()
            if self._speech_check_in_due and self._can_speak():
                await self._speech_check_in()
            while self._can_present():
                self._settle_results([result for result in self._pending if not self._current(result)])
                self._pending = [result for result in self._pending if self._current(result)]
                self._writer_waiting.intersection_update(self._pending)
                batch, earlier = self._ready_results()
                if not batch:
                    break
                revision = self._turn_revision
                speech, spoken = "", []
                if batch[0].worded:
                    batch, earlier, messages = self._fit_writer(batch, earlier)
                else:
                    messages = None
                    speech = batch[0].text
                    spoken = batch
                used_draft = False
                streams = any(item.item and not item.unfinished for item in batch) and not any(
                    item.routing_question or (item.attribution and item.attribution.individual_playback)
                    for item in batch
                )
                if messages is not None and streams:
                    if await self._present_writer_stream(batch, earlier, messages, revision):
                        continue
                elif messages is not None:
                    self._draft = asyncio.create_task(self.completions.write(messages))
                    try:
                        if (reply := await self._draft) is not None:
                            speech = reply
                            spoken = batch
                            used_draft = True
                    except asyncio.CancelledError:
                        if self._closed or asyncio.current_task().cancelling():
                            raise
                        break
                    except Exception:
                        log.warning("LiveKit Writer failed", exc_info=True)
                    finally:
                        self._draft = None
                if (
                    revision != self._turn_revision
                    or not self._can_present()
                    or any(not self._current(result) for result in batch)
                ):
                    break
                if messages is not None and not self._writer_selected(batch, earlier):
                    continue
                if batch[0].worded and not used_draft:
                    replaced = self.writer_context.earlier_ready(batch)
                    spoken = [result for result in batch if result not in replaced and self._raw_current(result)]
                    wording = unfinished_wording(spoken)
                    speech = "\n".join(filter(None, (wording.get(result, result.text) for result in spoken))).strip()
                if speech:
                    await self._say_result(speech, spoken, revision, drafted=used_draft, selection=(batch, earlier))
                else:
                    self._take_answers(batch, earlier, [], drafted=used_draft)

    def _schedule_speech(self, text: str | AsyncIterator[str]) -> SpeechHandle | None:
        try:
            return self.session.say(text)
        except Exception:
            log.warning("LiveKit could not schedule speech", exc_info=True)
            return None

    async def _say_result(
        self,
        text: str | AsyncIterator[str],
        results: list[Result],
        revision: int,
        *,
        drafted: bool = False,
        presentation: Presentation | None = None,
        selection: tuple[list[Result], list[Result]] | None = None,
    ) -> None:
        speech = presentation or Presentation(text if isinstance(text, str) else "", results, None, drafted=drafted)
        caller_turn_count = len(self._caller_sequences)
        for retrying in (False, True):
            handle = self._schedule_speech(text)
            if handle is None:
                if speech.earlier_playback is None:
                    self._writer_waiting.update(selection[0] if selection is not None else results)
                elif speech.earlier_playback["audio_started"]:
                    self._settle_results(self._restore_unfinished(speech, speech.text, heard=True, park=True))
                else:
                    self._pending[0:0] = speech.results
                    self._writer_waiting.update(speech.results)
                return
            self._speech[handle.id] = speech
            if selection is not None:
                batch, earlier = selection
                speech.results = self._take_answers(batch, earlier, results, drafted=speech.drafted)
                selection = None
            try:
                await handle.wait_for_playout()
            except asyncio.CancelledError:
                if not isinstance(text, str) and not handle.done():
                    handle.interrupt(force=True)
                    await handle.wait_for_playout()
                raise
            if not speech.remaining or self._closed:
                return
            text = speech.remaining
            if (
                retrying
                or revision != self._turn_revision
                or not self._can_speak()
                or self._held
                or not all(self._current(result) for result in speech.results)
            ):
                heard = bool(speech.playback and speech.playback["audio_started"])
                park = retrying and caller_turn_count == len(self._caller_sequences)
                self._settle_results(self._restore_unfinished(speech, text, heard=heard, park=park))
                self._ready.set()
                return
            speech = Presentation(text, speech.results, speech.playback, drafted=speech.drafted)

    def _settle_results(self, results: Iterable[Result], *, not_conveyed: bool = False) -> None:
        """Release publications after presentation and record known omissions."""
        for result in results:
            if not (result.answer and result.delegation and result.item):
                continue
            if not_conveyed and not result.unfinished:
                self._playback.append(
                    {
                        "sequence": next(self.sequence),
                        "line_id": None,
                        "kind": "result",
                        "playback_state": "not_conveyed",
                        "audio_started": False,
                        "recorded_sentence_prefix": "",
                        "complete_conveyance": False,
                        "delegation_ids": [result.delegation],
                        "work_refs": [result.attribution.branch_ref] if result.attribution else [],
                        "results": [result.evidence()],
                    }
                )
            self.worknote.said(result.delegation, attribution=result.attribution, item_id=result.item)

    def _restore_unfinished(self, speech: Presentation, text: str, *, heard: bool, park: bool = False) -> list[Result]:
        """Restore original publications with the unplayed wording and return stale results to settle."""
        batch = speech.results
        current = [result for result in batch if self._current(result)]
        restored = current
        played = heard or bool(speech.earlier_playback and speech.earlier_playback["audio_started"])
        if len(current) == len(batch) and (played or not speech.drafted):
            if len(current) == 1:
                restored = [replace(current[0], text=text, unfinished=True, resume_after=None, unfinished_group=None)]
            elif current:
                group = UnfinishedWording(text, len(current))
                restored = [
                    replace(result, unfinished=True, resume_after=None, unfinished_group=group) for result in current
                ]
        self._pending[0:0] = restored
        if park:
            self._writer_waiting.update(restored)
        return [result for result in batch if result not in current]

    def _record_playout(self, handle: SpeechHandle) -> None:
        speech = self._speech.pop(handle.id, None)
        recorded = record_playback(
            handle,
            speech,
            self._playback,
            sequence=self.sequence,
            caller_sequence=self.caller_turns[-1][0] if self.caller_turns else None,
        )
        if recorded is None:
            return
        playback, cut = recorded
        batch = speech.results if speech else []
        spoken = playback["recorded_sentence_prefix"]
        failure = speech.failure if speech else None
        if speech and speech.awaiting_writer:
            speech.playback = playback
            speech.interrupted = cut
            return
        if speech and speech.text.startswith(spoken):
            remaining = speech.text[len(spoken) :].strip()
            if remaining and failure and failure.recoverable:
                speech.remaining = remaining
                speech.playback = playback
                return
            if remaining and not failure and handle.interrupted:
                batch = self._restore_unfinished(speech, remaining, heard=bool(spoken))
        earlier = speech.earlier_playback if speech else None
        if speech and batch and not spoken and not (earlier and earlier["audio_started"]):
            if batch == speech.results and all(
                result.answer and result.delegation and result.item and not result.unfinished for result in batch
            ):
                self._playback.pop()
                if earlier is not None and earlier in self._playback:
                    self._playback.remove(earlier)
            self._settle_results(batch, not_conveyed=True)
        else:
            self._settle_results(batch)
        self._ready.set()
