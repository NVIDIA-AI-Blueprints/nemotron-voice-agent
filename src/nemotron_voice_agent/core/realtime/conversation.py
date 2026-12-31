# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Framework-neutral conversation and response state for Realtime sessions."""

from __future__ import annotations

import asyncio
import uuid
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError

_AUDIO_CLOCK_RATE = 48000


def new_item_id() -> str:
    """Return a Realtime-shaped conversation item id."""
    return f"item_{uuid.uuid4().hex[:12]}"


def new_response_id() -> str:
    """Return a Realtime-shaped response id."""
    return f"resp_{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class ResponseSnapshot:
    """Ids/transcript captured at complete time (safe across async finish)."""

    generation: int
    response_id: str
    item_id: str | None
    transcript: str
    status: str
    audio_done_emitted: bool
    transcript_done_emitted: bool
    output_item_announced: bool = True
    assistant_output_index: int = 0
    function_call_items: tuple[dict, ...] = ()
    assistant_item: AssistantItem | None = field(default=None, repr=False, compare=False)


@dataclass
class AssistantItem:
    """Playback state for a response's assistant item."""

    audio_announced: bool = False
    published: bool = False
    terminal_audio: bool = False
    audio_ticks: int = 0
    cutoff_ms: int | None = None
    transcript_removed: bool = False
    terminal_egress: asyncio.Event | None = field(default=None, repr=False, compare=False)

    @property
    def audio_end_ms(self) -> int:
        """Return the duration successfully sent to the client."""
        return self.audio_ticks // (_AUDIO_CLOCK_RATE // 1000)


@dataclass
class ConversationState:
    """Track active user and assistant items and the response that owns them."""

    user_item_id: str | None = None
    input_audio_samples: int = 0
    input_sample_rate: int = 16000
    user_turn_start_sample: int | None = None
    user_turn_end_sample: int | None = None
    user_turn_stopped: bool = False
    user_item_announced: bool = False
    pending_user_transcript: str | None = None
    assistant_item_id: str | None = None
    response_id: str | None = None
    response_status: str | None = None
    response_requested: bool = False
    response_generation: int = 0
    assistant_transcript: str = ""
    assistant_output_index: int = 0
    output_item_announced: bool = False
    content_part_announced: bool = False
    transcript_done_emitted: bool = False
    audio_done_emitted: bool = False
    item_transcripts: dict[str, str] = field(default_factory=dict)
    item_ids: set[str] = field(default_factory=set)
    assistant_items: dict[str, AssistantItem] = field(default_factory=dict)
    response_items: dict[str, str] = field(default_factory=dict)
    function_call_items: list[dict] = field(default_factory=list)
    assistant_has_responded: bool = False
    applied_interruption_ids: set[int] = field(default_factory=set)
    _applied_interruption_order: deque[int] = field(default_factory=lambda: deque(maxlen=4096))

    announcement_lock: asyncio.Lock = field(default_factory=asyncio.Lock, compare=False, repr=False)
    _audio_write: tuple[str, asyncio.Event] | None = field(default=None, compare=False, repr=False, init=False)

    def open_client_text(self) -> None:
        """Allow user text and explicit responses once welcome completes or is disabled."""
        self.assistant_has_responded = True

    def is_active_generation(self, generation: int) -> bool:
        """Return whether this generation still owns the active response."""
        return self.response_generation == generation and self.response_status == "in_progress"

    def mark_interruption_applied(self, frame_id: int) -> None:
        """Deduplicate a wire cancellation at both transport and observer edges."""
        if frame_id in self.applied_interruption_ids:
            return
        if len(self._applied_interruption_order) == self._applied_interruption_order.maxlen:
            self.applied_interruption_ids.discard(self._applied_interruption_order[0])
        self._applied_interruption_order.append(frame_id)
        self.applied_interruption_ids.add(frame_id)

    def resolve_client_item_id(self, requested: object) -> str:
        """Validate an explicit ID or allocate one for a new client item."""
        item_id = new_item_id() if requested is None else requested
        if not isinstance(item_id, str) or not item_id or item_id in self.item_ids:
            raise RealtimeProtocolError("Invalid or duplicate conversation item ID", "invalid_item", "item.id")
        return item_id

    def begin_user_item(self) -> str:
        """Allocate a user item id for the current turn (idempotent per turn)."""
        if not self.user_item_id:
            self.user_item_id = new_item_id()
            self.item_ids.add(self.user_item_id)
        return self.user_item_id

    def add_input_audio(self, byte_count: int, sample_rate: int) -> None:
        """Advance the received PCM16 mono clock."""
        if byte_count <= 0:
            return
        self.input_sample_rate = max(int(sample_rate), 1)
        self.input_audio_samples += byte_count // 2

    def begin_user_turn(self) -> tuple[str, int]:
        """Start one VAD turn and return ``(item_id, audio_start_ms)``."""
        if self.user_turn_stopped:
            self.clear_user_item()
        item_id = self.begin_user_item()
        if self.user_turn_start_sample is None:
            self.user_turn_start_sample = self.input_audio_samples
            self.user_turn_end_sample = None
            self.user_turn_stopped = False
            self.user_item_announced = False
            self.pending_user_transcript = None
        return item_id, self._input_ms(self.user_turn_start_sample)

    def stop_user_turn(self) -> tuple[str, int]:
        """Stop the active VAD turn and return ``(item_id, audio_end_ms)``."""
        item_id = self.begin_user_item()
        self.user_turn_end_sample = self.input_audio_samples
        self.user_turn_stopped = True
        return item_id, self._input_ms(self.user_turn_end_sample)

    def set_user_transcript(self, transcript: str) -> str:
        """Buffer a final ASR transcript until the VAD stop events are emitted."""
        item_id = self.begin_user_item()
        self.pending_user_transcript = transcript
        return item_id

    def announce_user_item(self) -> bool:
        """Mark the current user item announced; return whether it was new."""
        if self.user_item_announced:
            return False
        self.user_item_announced = True
        return True

    def ready_user_transcript(self) -> tuple[str, str] | None:
        """Return the buffered final transcript after VAD stop, if ready."""
        if not self.user_turn_stopped or self.pending_user_transcript is None:
            return None
        return self.begin_user_item(), self.pending_user_transcript

    def _input_ms(self, samples: int) -> int:
        return int(samples * 1000 / max(self.input_sample_rate, 1))

    def clear_user_item(self) -> None:
        """Clear the active user item after a final transcript."""
        self.user_item_id = None
        self.user_turn_start_sample = None
        self.user_turn_end_sample = None
        self.user_turn_stopped = False
        self.user_item_announced = False
        self.pending_user_transcript = None

    def begin_response(self) -> tuple[str, bool]:
        """Ensure an in-progress response exists.

        Returns:
            ``(response_id, newly_created)``.

        A new response may start while a prior finish sequence is still
        emitting; finish uses :class:`ResponseSnapshot` + generation-guarded
        reset so the new turn is not wiped.
        """
        if self.response_id and self.response_status == "in_progress":
            return self.response_id, False
        self.response_requested = False
        self.response_generation += 1
        self.response_id = new_response_id()
        self.response_status = "in_progress"
        self.assistant_item_id = new_item_id()
        self.item_ids.add(self.assistant_item_id)
        self.assistant_items[self.assistant_item_id] = AssistantItem()
        self.response_items[self.response_id] = self.assistant_item_id
        self.assistant_transcript = ""
        self.assistant_output_index = 0
        self.output_item_announced = False
        self.content_part_announced = False
        self.transcript_done_emitted = False
        self.audio_done_emitted = False
        self.function_call_items = []
        return self.response_id, True

    def request_response(self) -> bool:
        """Reserve a client-triggered response before pipeline output arrives."""
        if self.response_requested or self.response_status == "in_progress":
            return False
        self.response_requested = True
        return True

    def release_response_request(self) -> None:
        """Release an unannounced client response reservation."""
        if self.response_status != "in_progress":
            self.response_requested = False

    def append_assistant_transcript(self, text: str) -> None:
        """Accumulate bot speech transcript for the active response."""
        if not text:
            return
        self.begin_response()
        item = self.assistant_items.get(self.assistant_item_id or "")
        if item is not None and item.transcript_removed:
            return
        self.assistant_transcript += text
        if self.assistant_item_id:
            self.item_transcripts[self.assistant_item_id] = self.assistant_transcript

    def record_audio_sent(self, item_id: str, delta: str, sample_rate: int) -> None:
        """Advance the playback limit by samples successfully written to the socket."""
        item = self.assistant_items.get(item_id)
        if item is not None and item.cutoff_ms is None:
            pcm_bytes = (len(delta) * 3 // 4) - (len(delta) - len(delta.rstrip("=")))
            if pcm_bytes >= 2:
                item.audio_announced = True
            item.audio_ticks += (pcm_bytes // 2) * (_AUDIO_CLOCK_RATE // sample_rate)

    @contextmanager
    def track_audio_write(
        self, item_id: str, delta: str | None = None, sample_rate: int = _AUDIO_CLOCK_RATE
    ) -> Iterator[None]:
        """Track a serialized audio part announcement or PCM write until it succeeds or fails."""
        written = asyncio.Event()
        self._audio_write = (item_id, written)
        try:
            yield
            if delta is None:
                item = self.assistant_items.get(item_id)
                if item is not None:
                    item.audio_announced = True
            else:
                self.record_audio_sent(item_id, delta, sample_rate)
        finally:
            self._audio_write = None
            written.set()

    async def wait_for_playback_offset(self, item_id: str, end_ms: int) -> None:
        """Wait when the client may already have the packet that contains this cutoff."""
        pending = self._audio_write
        item = self.assistant_items.get(item_id)
        if (
            pending is not None
            and pending[0] == item_id
            and item is not None
            and item.cutoff_ms is None
            and (not item.audio_announced or end_ms > item.audio_end_ms)
        ):
            await pending[1].wait()

    def truncate_audio(self, item_id: str, end_ms: int) -> bool:
        """Apply a playback boundary and report whether the unaligned transcript was removed."""
        item = self.assistant_items.get(item_id)
        if item is None or not (item.audio_announced or (item.published and item.terminal_audio)):
            raise RealtimeProtocolError("Unknown assistant audio item", "invalid_truncate", "item_id")
        limit_ms = item.audio_end_ms if item.audio_announced else 0
        if item.cutoff_ms is not None:
            limit_ms = item.cutoff_ms
        if end_ms > limit_ms:
            raise RealtimeProtocolError("audio_end_ms exceeds available audio", "invalid_truncate", "audio_end_ms")
        item.cutoff_ms = end_ms
        active = item_id == self.assistant_item_id and self.response_status == "in_progress"
        if active or end_ms == 0 or end_ms < limit_ms:
            item.transcript_removed = True
        if item.transcript_removed:
            self.item_transcripts.pop(item_id, None)
            if item_id == self.assistant_item_id:
                self.assistant_transcript = ""
        return item.transcript_removed

    async def wait_assistant_item_terminal(self, item_id: str) -> None:
        """Wait for any terminal packets that still describe this assistant item."""
        item = self.assistant_items.get(item_id)
        if item is not None and item.terminal_egress is not None:
            await item.terminal_egress.wait()

    def complete_response(self, status: str = "completed") -> ResponseSnapshot | None:
        """Mark the in-flight response finished and return a wire snapshot.

        Returns ``None`` when there was no in-progress response (caller should
        not emit ``response.done``).
        """
        if not self.response_id or self.response_status != "in_progress":
            return None
        if self.assistant_item_id and self.assistant_transcript:
            self.item_transcripts[self.assistant_item_id] = self.assistant_transcript
        snap = ResponseSnapshot(
            generation=self.response_generation,
            response_id=self.response_id,
            item_id=self.assistant_item_id,
            transcript=self.assistant_transcript,
            status=status,
            audio_done_emitted=self.audio_done_emitted,
            transcript_done_emitted=self.transcript_done_emitted,
            output_item_announced=self.output_item_announced,
            assistant_output_index=self.assistant_output_index,
            function_call_items=tuple(dict(item) for item in self.function_call_items),
            assistant_item=self.assistant_items.get(self.assistant_item_id or ""),
        )
        self.response_status = status
        self.open_client_text()
        return snap

    def reset_response_slot(self, *, generation: int | None = None) -> None:
        """Clear response slot so the next bot turn allocates fresh ids.

        When ``generation`` is set, skip the reset if a newer response already
        owns the slot (finish raced with ``begin_response``).
        """
        if generation is not None and generation != self.response_generation:
            return
        self.response_id = None
        self.response_status = None
        self.response_requested = False
        self.assistant_item_id = None
        self.assistant_transcript = ""
        self.assistant_output_index = 0
        self.output_item_announced = False
        self.content_part_announced = False
        self.transcript_done_emitted = False
        self.audio_done_emitted = False
        self.function_call_items = []
