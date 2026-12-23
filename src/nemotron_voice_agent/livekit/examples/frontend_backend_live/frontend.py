# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The LiveKit voice frontend shared by room and Live API sessions."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import count, pairwise
from typing import Any

from livekit import rtc
from livekit.agents import NOT_GIVEN, Agent, AgentSession, APIError, ModelSettings, llm, tts
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS
from livekit.agents.voice import ErrorEvent, SpeechHandle
from livekit.agents.voice.agent_activity import ActivityClosedError
from livekit.plugins import silero
from openai import AsyncOpenAI, omit
from openai.types.chat.chat_completion import Choice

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
    decision_from_output_text,
    decision_schema,
    floored,
    speech_from_output_text,
    speech_hold_change,
)
from nemotron_voice_agent.core.fbl_delegations import DelegationReader, ReadyResult
from nemotron_voice_agent.core.fbl_display import NullDisplay
from nemotron_voice_agent.core.fbl_prompts import Prompts, load_prompts
from nemotron_voice_agent.core.fbl_requests import (
    Layout,
    fit_answer_prefix,
    message_tokens,
    missing_caller_request,
    projected_caller_requests,
    retain_handoff_entries,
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
from nemotron_voice_agent.core.fbl_settings import AppWaitConfig, ContextConfig, SpeechHoldConfig
from nemotron_voice_agent.core.fbl_worknote import WorkNote
from nemotron_voice_agent.core.json_parsing import terminal_json_object
from nemotron_voice_agent.core.work_provenance import Attribution
from nemotron_voice_agent.livekit.examples.generic_assistant.config import AgentConfig
from nemotron_voice_agent.livekit.shared.services import api_key, build_llm, build_stt, build_tts

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Result:
    """One speech publication, with its original identity and any interrupted wording."""

    delegation: str
    item: str
    text: str
    attribution: Attribution | None = None
    unfinished: bool = False
    answer: bool = True
    resume_after: str | None = None
    routing_question: bool = False
    source_outcome: bool = False

    @property
    def ready_result(self) -> ReadyResult:
        """Return this publication in the shared delegation representation."""
        return ReadyResult(
            self.delegation,
            self.item,
            self.text,
            attribution=self.attribution,
            routing_question=self.routing_question,
            source_outcome=self.source_outcome,
        )

    def evidence(self) -> dict:
        """Identify the backend publication without exposing it as spoken text."""
        result = {"delegation_id": self.delegation, "item_id": self.item}
        if self.attribution is not None:
            result["branch_ref"] = self.attribution.branch_ref
            if self.attribution.task_ref is not None:
                result["task_ref"] = self.attribution.task_ref
        return result


@dataclass
class _Presentation:
    text: str
    results: list[Result]
    earlier_playback: dict | None
    failure: tts.TTSError | None = None
    interrupted_by_tts: bool = False
    remaining: str = ""
    playback: dict | None = None


class _Display(NullDisplay):
    """Send screen-only results to the LiveKit client when it has a display."""

    def __init__(self, frontend: Frontend):
        self.frontend = frontend

    def shown(self, delegation_id: str, item: dict) -> None:
        """Forward a ready display item independently of speech."""
        if self.frontend.display is not None:
            self.frontend.display(delegation_id, item)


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
        """Run the Talker once, after LiveKit commits the caller turn."""
        if speech := await self.frontend.route(chat_ctx):
            yield speech


class Frontend:
    """Run the Talker and Writer while LiveKit owns the conversation and audio."""

    def __init__(
        self,
        config: AgentConfig,
        delegation: DelegationPort,
        *,
        instructions: str,
        writer_instructions: str = "",
        preset_routing: str = "",
        voice: str | None = None,
        display: Callable[[str, dict], None] | None = None,
        display_label: str = "delegation_core",
        initial_history: Iterable[Mapping[str, Any]] = (),
        prompts: Prompts | None = None,
        direct_media: bool = False,
        memory: ContextConfig | None = None,
        delegation_settings: AppWaitConfig | None = None,
        speech_hold: SpeechHoldConfig | None = None,
        client_tool_timeout_seconds: float | None = None,
    ):
        """Build the native session. Direct Live media does not have a RoomIO echo canceller to warm up."""
        if config.llm_response_format not in ("json_schema", "none"):
            raise ValueError(f"Unsupported LiveKit Talker response_format: {config.llm_response_format!r}")
        catalog = prompts or load_prompts()
        self.prompts, self.lines = catalog.cascade, catalog.lines
        self.layout = Layout(self.prompts, preset_routing=preset_routing)
        self.memory = memory or ContextConfig()
        self.speech_hold = speech_hold or SpeechHoldConfig()
        self.instructions = instructions or catalog.text("Talker", "generic")
        self.writer_instructions = writer_instructions
        self._llm_client = AsyncOpenAI(
            base_url=config.llm_base_url,
            api_key=api_key(config, "llm") or "local",
            max_retries=0,
        )
        self.model = build_llm(config, client=self._llm_client)
        self.model_name = config.llm_model
        self._llm_options = config.llm_options
        self._llm_extra_body = config.llm_extra_body
        self.tts = build_tts(config, voice)
        self.session = AgentSession(
            vad=silero.VAD.load(),
            stt=build_stt(config),
            llm=self.model,
            tts=self.tts,
            turn_handling={"preemptive_generation": {"enabled": False}},
            aec_warmup_duration=None if direct_media else NOT_GIVEN,
        )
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
        self.display, self.display_label = display, display_label
        hints = self.prompts.call_hints
        spec = CallSpec("talker", ACTIONS, hints.talker, hints.lead_in)
        self.routing_format = (
            {
                "type": "json_schema",
                "json_schema": {"name": "voice_decision", "strict": True, "schema": decision_schema(spec)},
            }
            if config.llm_response_format == "json_schema"
            else None
        )

        self.caller_turns: list[tuple[int, str]] = []
        self._latest_caller_request: str | None = None
        self._transcript_pending = False
        self._pending_caller_turns: dict[str, SettleCallerTurn | None] = {}
        self._caller_sequences: dict[str, int] = {}
        self._playback: list[dict] = []
        self._pending: list[Result] = []
        self._resume_waiting: set[str] = set()
        self._publications: set[tuple[str, str]] = set()
        self._speech: dict[str, _Presentation] = {}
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
            _Display(self),
            self.lines,
            display_label=display_label,
            app_wait_seconds=(delegation_settings or AppWaitConfig()).app_wait_seconds,
            client_tool_timeout_seconds=client_tool_timeout_seconds,
            item_text=message_text,
            observe=self._observe_delegation,
            outcome_arrived=self._outcome_arrived,
        )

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
            await self._llm_client.close()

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
        self._input_revision += 1
        self._current_handoffs.clear()

    def frontend_history(self) -> dict:
        """Return the native conversation and its app instructions."""
        return {
            "model": self.model_name,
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
        if speech.earlier_playback is None and isinstance(failure.error, APIError) and failure.error.retryable:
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

    async def _complete(
        self, messages: list[dict], *, response_format: dict | None = None, max_retries: int = 0
    ) -> Choice | None:
        """Read the provider's finish reason, which LiveKit does not expose on its LLM chunks."""
        client = self._llm_client.with_options(max_retries=max_retries) if max_retries else self._llm_client
        options = {"response_format": response_format} if response_format is not None else {}
        response = await client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            stream=False,
            temperature=self._llm_options.get("temperature", omit),
            top_p=self._llm_options.get("top_p", omit),
            max_completion_tokens=self._llm_options.get("max_tokens", omit),
            extra_body=self._llm_extra_body,
            timeout=DEFAULT_API_CONNECT_OPTIONS.timeout,
            **options,
        )
        if len(response.choices) != 1:
            return None
        return response.choices[0]

    async def _write(self, messages: list[dict]) -> str | None:
        if (choice := await self._complete(messages)) is None:
            return None
        message = choice.message
        decision = speech_from_output_text(
            message.content,
            {},
            finish_reason=choice.finish_reason,
            invalid=bool(message.tool_calls or message.function_call or message.refusal),
        )
        return decision.speech if decision.action == "speak" else None

    async def _decide(self, history: llm.ChatContext) -> TalkerDecision:
        messages = self._history_messages(history)
        instructions, work = self._app_instructions(), self.worknote.line()
        hold = self.prompts.speech_hold_note if self._held else ""

        def build(retained: list[dict], notes: Sequence[str]) -> list[dict]:
            note = "\n\n".join(filter(None, (hold, *notes)))
            request = self.layout.routing(instructions, work, note)
            if retained and retained[-1]["role"] == "user":
                request = replace(request, latest_turn_start=retained[-1])
            return request.messages(retained)

        rendered = self._fit_history(messages, build, notes=self._notes)
        if rendered is None:
            return TalkerDecision("speak", self.lines.apology, {"recovery": "context_budget"})
        choice = await self._complete(
            rendered, response_format=self.routing_format, max_retries=DEFAULT_API_CONNECT_OPTIONS.max_retry
        )
        if choice is None:
            return decision_from_output_text("", {}, finish_reason=None)
        text = choice.message.content or ""
        decision = terminal_json_object(text) or ""
        return decision_from_output_text(decision, {}, finish_reason=choice.finish_reason)

    async def route(self, history: llm.ChatContext) -> str:
        """Route a committed turn and return only its local speech or acknowledgment."""
        revision = self._turn_revision
        self._routing += 1
        settlements = [
            self._pending_caller_turns.pop(item.id)
            for item in history.items
            if isinstance(item, llm.ChatMessage) and item.id in self._pending_caller_turns
        ]
        work_open = bool(self.worknote.open())
        routing_failed = True
        try:
            try:
                decision = await self._decide(history)
            except Exception:
                log.warning("LiveKit Talker failed", exc_info=True)
                decision = after_failure({"recovery": "talker_failed"}, work_open=work_open, holding=self.lines.holding)
            else:
                recovery = decision.diagnostics.get("recovery")
                routing_failed = recovery in UNUSABLE or recovery == "context_budget"
                decision = floored(decision, work_open=work_open, holding=self.lines.holding)
            if revision != self._turn_revision or self.session.user_state == "speaking":
                routing_failed = True
                return ""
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
                    return self.lines.refusal if revision == self._turn_revision and not self._held else ""
                routing_failed = False
                if settlements and revision == self._turn_revision:
                    self._latest_caller_request = delegation_id
                return self._acknowledgement(delegation_id, decision.lead_in, ack_revision)
            return decision.speech if not self._held else ""
        finally:
            for settle in settlements:
                if settle is not None:
                    settle(routing_failed=routing_failed)
            self._routing -= 1
            self._ready.set()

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
            if self.session.agent_state != "listening":
                try:
                    await self.session.wait_for_idle()
                except (ActivityClosedError, RuntimeError):
                    return
            if applies():
                self.session.say(text)

        task = asyncio.create_task(later(), name="livekit-delegation-acknowledgement")
        self._acknowledgements[delegation_id] = task
        task.add_done_callback(lambda _: self._acknowledgements.pop(delegation_id, None))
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
        if attribution is None or (binding := self.reader.ownership.bindings.get(attribution.branch_ref)) is None:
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
        application = "\n\n".join((self.writer_instructions or self.instructions, *self._instructions))
        request = self.layout.speech_check_in(application, elapsed)
        history = self._history_messages(self.agent.chat_ctx)
        messages = self._fit_history(history, lambda retained, _: request.messages(retained))
        if messages is None:
            return
        self._draft = asyncio.create_task(self._write(messages))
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
        if speech and revision == self._turn_revision and since == self._speech_hold_since and self._can_speak():
            await self.session.say(speech).wait_for_playout()

    def _writer_messages(
        self, batch: Sequence[Result], earlier: Sequence[Result], history: list[dict], notes: Sequence[str] = ()
    ) -> list[dict]:
        """Supply the shared Writer layout with native history and scoped backend results."""
        prompts = self.prompts
        first = batch[0]
        scope = relay_scope(first.ready_result, prompts)
        question = scope is RelayScope.ROUTING_QUESTION
        outcome = scope is RelayScope.SOURCE_OUTCOME
        focused = scope is RelayScope.WORK
        parts = self.worknote.request_turns()
        sources = {sequence: source for source, turns in parts.values() for sequence, _ in turns}
        caller = [
            (sources.get(row["sequence"]), row["sequence"], row["content"]) for row in history if row["role"] == "user"
        ]
        related = ""
        pending = ""
        if question:
            related = routing_question_context(
                caller,
                tuple(dict.fromkeys(item.delegation for item in batch if item.delegation)),
                lambda source: self.worknote.result_request(source, None),
                self.worknote.first_request_sequence,
            )
            history = []

        shared = self.worknote.sources_with_other_tasks(tuple(item.attribution for item in batch)) if focused else set()
        if not (question or outcome):
            ready_sources = writer_related_sources(
                (item.ready_result for item in (*batch, *earlier)), self.reader.ownership
            )
            waiting = self.worknote.pending_request_refs() - ready_sources if ready_sources else set()
            projected: list[tuple[str, str]] = []
            recorded = {}
            newest = caller[-1][0] if caller else None
            for source, _, words in caller:
                if source is not None and source in waiting:
                    projected.append((source, words))
                elif source:
                    recorded[source] = "Latest caller request" if source == newest else "Earlier caller request"
            pending = self.worknote.pending_for_reply(
                frozenset((item.delegation, item.item) for item in (*batch, *earlier)),
                recorded_requests=recorded,
                projected_requests=projected_caller_requests(projected, newest),
            )
            excluded = waiting | {source for source, turns in parts.values() if source in shared and len(turns) == 1}
            history = [row for row in history if sources.get(row["sequence"]) not in excluded]

        shown_turns = {row["sequence"] for row in history}
        shown_requests = set()

        def result_text(item: Result) -> str:
            wording = missing_caller_request(
                self.worknote.result_request_part(item.delegation, item.attribution) if not question else None,
                parts,
                shown_requests=shown_requests,
                shown_turns=shown_turns,
                shared_sources=shared,
            )
            return self.layout.result(
                item.text,
                task=self.worknote.result_task_label(item.attribution),
                requests=(wording,) if wording else (),
                source_outcome=item.source_outcome,
            )

        replaced = self._earlier_ready(batch)
        ready = "\n\n".join(result_text(item) for item in batch if not item.unfinished and item not in replaced)
        old = "\n\n".join(
            result_text(item)
            for item in (*batch, *earlier)
            if item in replaced or (item in earlier and not item.unfinished)
        )
        unfinished = "\n\n".join(item.text for item in (*batch, *earlier) if item.unfinished)
        note = self.layout.note(None, related, pending=pending, earlier=old or None)
        if notes:
            application_notes = "\n".join((prompts.runtime_label, *notes))
            note = "\n\n".join(part for part in (application_notes, note) if part)
        application = "\n\n".join((self.writer_instructions or self.instructions, *self._instructions))
        single = len(batch) == 1 and not unfinished
        request = self.layout.relay(
            application,
            ready,
            note,
            interrupted=unfinished,
            has_pending=bool(pending),
            routing_question=question,
            source_outcome=outcome,
            single_task=single and focused and bool(self.worknote.result_task_label(first.attribution)),
            single_answer=single and first.answer,
        )
        return request.messages(history)

    def _earlier_ready(self, batch: Sequence[Result], *, current: Sequence[Result] | None = None) -> set[Result]:
        ownership = self.reader.ownership
        candidates = {item.ready_result: item for item in batch if item.answer}
        newer = (item for item in (batch if current is None else current) if item.answer and not item.unfinished)
        earlier = earlier_results(
            candidates,
            ownership=ownership,
            worknote=self.worknote,
            predecessors=continuation_predecessors(ownership),
            current={item.ready_result for item in newer},
        )
        return {candidates[result] for result in earlier}

    def _earlier_for(self, batch: Sequence[Result], earlier: Sequence[Result]) -> list[Result]:
        sources = {item.delegation for item in batch if item.answer and not item.unfinished}
        replaced = self._earlier_ready((*batch, *earlier), current=batch)
        return [item for item in earlier if item.resume_after in sources or item in replaced]

    def _fit_writer(
        self, batch: list[Result], earlier: list[Result]
    ) -> tuple[list[Result], list[Result], list[dict] | None]:
        history = self._history_messages(self.agent.chat_ctx)
        messages = self._writer_messages(batch, earlier, history, [text for _, text in self._notes])
        if sum(map(message_tokens, messages)) <= self.memory.context_tokens:
            return batch, earlier, messages

        def fits(prefix: tuple[Result, ...]) -> bool:
            background = earlier if len(prefix) == len(batch) else self._earlier_for(prefix, earlier)
            rendered = self._writer_messages(prefix, background, history)
            return sum(map(message_tokens, rendered)) <= self.memory.context_tokens

        selected, background = tuple(batch), earlier
        if not self._notes or not fits(selected):
            selected = fit_answer_prefix(selected, range(1, len(batch) + 1), fits, earlier_results=self._earlier_ready)
            background = self._earlier_for(selected, earlier)
        messages = self._fit_history(
            history,
            lambda retained, notes: self._writer_messages(selected, background, retained, notes),
            notes=self._notes,
        )
        return list(selected), background, messages

    def _ready_results(self) -> tuple[list[Result], list[Result]]:
        pending = [item for item in self._pending if self._current(item)]
        ready = {item.delegation for item in pending if item.answer and not item.unfinished}
        replaced = self._earlier_ready(pending)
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
                    not item.answer or bool(item.attribution and item.attribution.individual_playback)
                ),
                scope=lambda item: relay_scope(item.ready_result, self.prompts),
            )
        )
        earlier = [item for item in pending if item.unfinished or item in replaced]
        return list(batch), self._earlier_for(batch, earlier) if batch else []

    async def _present(self) -> None:
        while not self._closed:
            await self._ready.wait()
            self._ready.clear()
            if self._speech_check_in_due and self._can_speak():
                await self._speech_check_in()
            while self._can_present():
                self._settle_results([result for result in self._pending if not self._current(result)])
                self._pending = [result for result in self._pending if self._current(result)]
                batch, earlier = self._ready_results()
                if not batch:
                    break
                revision = self._turn_revision
                speech, spoken = "", []
                if batch[0].answer:
                    batch, earlier, messages = self._fit_writer(batch, earlier)
                else:
                    messages = None
                    speech = batch[0].text
                    spoken = batch
                used_draft = False
                if messages is not None:
                    self._draft = asyncio.create_task(self._write(messages))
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
                if messages is not None:
                    eligible, context = self._ready_results()
                    if eligible[: len(batch)] != batch or self._earlier_for(batch, context) != earlier:
                        continue
                if batch[0].answer and not used_draft:
                    replaced = self._earlier_ready(batch)
                    spoken = [result for result in batch if result not in replaced and self._raw_current(result)]
                    speech = "\n".join(result.text for result in spoken).strip()
                if earlier and not used_draft:
                    superseded = self._earlier_ready((*batch, *earlier), current=batch)
                    earlier = [result for result in earlier if result in superseded]
                used = {id(result) for result in (*batch, *earlier)}
                self._pending = [result for result in self._pending if id(result) not in used]
                withheld = [item for item in batch if item not in spoken] if speech else batch
                self._settle_results(withheld, not_conveyed=True)
                self._settle_results(earlier, not_conveyed=not (used_draft and speech))
                if speech:
                    await self._say_result(speech, spoken, revision)

    async def _say_result(self, text: str, results: list[Result], revision: int) -> None:
        earlier_playback = None
        for _ in range(2):
            handle = self.session.say(text)
            speech = _Presentation(text, results, earlier_playback)
            self._speech[handle.id] = speech
            await handle.wait_for_playout()
            if not speech.remaining:
                return
            text = speech.remaining
            earlier_playback = speech.playback
            if not all(self._current(result) for result in results):
                self._settle_results(results)
                return
            if revision != self._turn_revision or not self._can_speak() or self._held:
                self._settle_results(self._restore_unfinished(text, results))
                self._ready.set()
                return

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

    def _restore_unfinished(self, text: str, batch: list[Result]) -> list[Result]:
        source = batch[0] if len(batch) == 1 else Result("", "", "")
        self._pending.insert(0, replace(source, text=text, unfinished=True, resume_after=None))
        return batch if len(batch) > 1 else []

    def _record_playout(self, handle: SpeechHandle) -> None:
        speech = self._speech.pop(handle.id, None)
        batch = speech.results if speech else []
        messages = [
            item for item in handle.chat_items if isinstance(item, llm.ChatMessage) and item.role == "assistant"
        ]
        spoken = "\n".join(
            item.text_content
            for item in messages
            if item.text_content and item.metrics.get("started_speaking_at") is not None
        )
        if not spoken and not batch:
            return
        failure = speech.failure if speech else None
        error = failure or handle.exception()
        cut = handle.interrupted or any(item.interrupted for item in messages)
        complete = bool(spoken) and not cut and error is None
        if complete and speech and (earlier := speech.earlier_playback) is not None:
            caller_sequence = self.caller_turns[-1][0] if self.caller_turns else None
            if (
                self._playback
                and self._playback[-1] is earlier
                and (caller_sequence is None or caller_sequence < earlier["sequence"])
            ):
                spoken = " ".join(filter(None, (earlier["recorded_sentence_prefix"], spoken)))
                self._playback.pop()
            elif earlier["recorded_sentence_prefix"]:
                complete = False
        state = "complete" if complete else "interrupted" if spoken and cut else "partial"
        if not spoken:
            state = "not_heard"
        evidence = [batch[0].evidence()] if len(batch) == 1 and batch[0].item else []
        seq = next(self.sequence)
        playback = {
            "sequence": seq,
            "line_id": seq,
            "kind": "result" if batch else "reply",
            "playback_state": state,
            "audio_started": bool(spoken),
            "recorded_sentence_prefix": spoken,
            "complete_conveyance": complete,
            "delegation_ids": list(dict.fromkeys(result.delegation for result in batch if result.delegation)),
            "work_refs": list(
                dict.fromkeys(result.attribution.branch_ref for result in batch if result.attribution is not None)
            ),
            "results": evidence,
        }
        self._playback.append(playback)
        if speech and speech.text.startswith(spoken):
            remaining = speech.text[len(spoken) :].strip()
            if remaining and failure and failure.recoverable:
                speech.remaining = remaining
                speech.playback = playback
                return
            if remaining and not failure and handle.interrupted and all(self._current(result) for result in batch):
                batch = self._restore_unfinished(remaining, batch)
        self._settle_results(batch)
        self._ready.set()
