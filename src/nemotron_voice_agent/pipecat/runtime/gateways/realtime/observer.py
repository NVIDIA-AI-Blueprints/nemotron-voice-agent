# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline observer that emits Realtime transcript / lifecycle events."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    ErrorFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.services.llm_service import LLMService
from pipecat.services.tts_service import TTSService
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.utils.errors import ErrorCategory

from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError
from nemotron_voice_agent.core.realtime.provider_stream import ProviderOutcome
from nemotron_voice_agent.core.realtime.response_outcome import (
    INCOMPLETE_FINISH_REASONS,
    empty_model_output_details,
    failed_model_output_details,
    incomplete_model_output_details,
    provider_error_details,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.conversation import ConversationState
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.events import (
    SERVER_AUDIO_COMMITTED,
    SERVER_INPUT_TRANSCRIPT_COMPLETED,
    SERVER_INPUT_TRANSCRIPT_DELTA,
    SERVER_ITEM_CREATED,
    SERVER_NVIDIA_TOOL_COMPLETED,
    SERVER_NVIDIA_TOOL_STARTED,
    SERVER_OUTPUT_AUDIO_TRANSCRIPT_DELTA,
    SERVER_SPEECH_STARTED,
    SERVER_SPEECH_STOPPED,
    EmitFn,
    emit_with_aliases,
    server_event,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import (
    ASR_SEGMENT_END,
    RealtimeInputGeneration,
    RealtimeSemanticASRResultFrame,
    semantic_stop_id,
    stale_input,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.lifecycle import (
    announce_function_call,
    announce_response,
    announce_response_created,
    finish_response,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.llm import REALTIME_PROVIDER_OUTCOME
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.metrics import (
    RealtimeMetricsAccumulator,
    RealtimeResponseTelemetry,
    _processor_category,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import (
    REALTIME_RESPONSE_OWNER,
    REALTIME_SILENT_RESPONSE,
    speakable,
)

if TYPE_CHECKING:
    from nemotron_voice_agent.core.realtime.lifecycle import SettleToolAnnouncements
    from nemotron_voice_agent.pipecat.runtime.gateways.realtime.client_tools import RealtimeClientTools

_MAX_PENDING_TRANSCRIPTS = 32

_OBSERVED_FRAME_TYPES = (
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    RealtimeSemanticASRResultFrame,
    BotStartedSpeakingFrame,
    TTSTextFrame,
    LLMTextFrame,
    FunctionCallsStartedFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallCancelFrame,
    LLMFullResponseStartFrame,
    LLMFullResponseEndFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    ErrorFrame,
    InterruptionFrame,
)


def _tool_result_runs_llm(frame: FunctionCallResultFrame, *, group_has_pending_siblings: bool = False) -> bool:
    """Return whether the assistant aggregator runs the LLM again for this result."""
    if frame.result is None:
        return False
    if frame.properties is not None and frame.properties.run_llm is not None:
        return bool(frame.properties.run_llm)
    if frame.run_llm is not None:
        return bool(frame.run_llm)
    return not group_has_pending_siblings


@dataclass
class _SynthesisContext:
    """Track native synthesis and its owning response through queued playback."""

    generation: int
    native: bool
    received_audio: bool = False


class RealtimeLifecycleObserver(BaseObserver):
    """Emit OpenAI Realtime–shaped events from Pipecat frame traffic.

    Spoken turns finish on the output transport's re-pushed ``TTSStoppedFrame``
    after queued audio has been serialized. A response that produced no speech
    (for example an empty reply to ``response.create``) finishes when its LLM
    run ends and no tool follow-up is pending. Pipeline barge-in finishes on
    ``InterruptionFrame``. Calls to client tools are published as
    ``function_call`` output items instead of ``nvidia.tool.*`` events.

    Runs and tool calls retain their owner response generation across frame
    edges. Generation zero represents work before any response is announced.
    """

    def __init__(
        self,
        *,
        emit: EmitFn,
        conversation: ConversationState,
        input_generation: RealtimeInputGeneration | None = None,
        client_tools: RealtimeClientTools | None = None,
        flush_output_audio: Callable[[int], Awaitable[None]] | None = None,
        discard_output_audio: Callable[[int], Awaitable[None]] | None = None,
        settle_tool_announcements: SettleToolAnnouncements | None = None,
        reserve_output_reset: Callable[[FramePushed, InterruptionFrame, str], None] | None = None,
        max_frames: int = 4096,
        **kwargs: Any,
    ) -> None:
        """Create an observer bound to shared conversation state + emit callback."""
        super().__init__(**kwargs)
        self._emit_fn = emit
        self._conversation = conversation
        self._input_generation = input_generation
        self._client_tools = client_tools
        self._flush_output_audio = flush_output_audio
        self._discard_output_audio = discard_output_audio
        self._settle_tool_announcements = settle_tool_announcements
        self._reserve_output_reset = reserve_output_reset
        self._processed_frames: set[int] = set()
        self._frame_history: deque[int] = deque(maxlen=max_frames)
        self._processed_metric_frames: set[int] = set()
        self._metric_frame_history: deque[int] = deque(maxlen=max_frames)
        self._bot_transcript_from_tts = False
        self._emitted_function_calls: set[str] = set()
        self._llm_text_buffer = ""
        self._llm_text_generation = 0
        self._audio_drained_generation: int | None = None
        self._tts_contexts: dict[str, _SynthesisContext] = {}
        self._latest_native_tts_context: _SynthesisContext | None = None
        self._tts_failed_generation: int | None = None
        self._metrics = RealtimeMetricsAccumulator()
        self._waiting_for_metrics_scope_after_cancel = False
        self._speech_started_emitted = False
        self._speech_stopped_emitted = False
        self._pending_user_transcripts: dict[str, frozenset[int]] = {}
        self._active_segment_ends: set[int] = set()
        self._input_epoch = 0
        self._awaiting_speech_after_clear = False
        self._run_generations: deque[int] = deque()
        self._tool_calls: dict[str, int] = {}
        self._tool_call_groups: dict[str, str] = {}
        self._server_tool_generation: int | None = None
        self._client_continued_tool_calls: set[str] = set()
        self._followup_generation: int | None = None
        self._failed_generation: int | None = None
        self._provider_terminal: tuple[int, dict[str, Any]] | None = None

    def _clear_frame_dedupe(self) -> None:
        self._processed_frames.clear()
        self._frame_history.clear()

    def _open_generation(self) -> int:
        """Return the in-progress response generation, or 0 when none is open."""
        if self._conversation.response_status == "in_progress":
            return self._conversation.response_generation
        return 0

    def _reset_turn_tracking(self) -> None:
        """Forget LLM runs and tool calls cancelled by an interruption."""
        self._run_generations.clear()
        self._tool_calls.clear()
        self._tool_call_groups.clear()
        self._server_tool_generation = None
        self._client_continued_tool_calls.clear()
        self._emitted_function_calls.clear()
        self._followup_generation = None
        self._failed_generation = None
        self._provider_terminal = None
        self._audio_drained_generation = None
        self._tts_failed_generation = None

    def _remember_metric_frame(self, frame_id: int) -> bool:
        """Deduplicate metric frames without changing lifecycle dedupe state."""
        if frame_id in self._processed_metric_frames:
            return False
        if len(self._metric_frame_history) == self._metric_frame_history.maxlen:
            self._processed_metric_frames.discard(self._metric_frame_history[0])
        self._processed_metric_frames.add(frame_id)
        self._metric_frame_history.append(frame_id)
        return True

    def _remember_frame(self, frame_id: int) -> bool:
        """Return True if this frame id is new and should be handled."""
        if frame_id in self._processed_frames:
            return False
        if len(self._frame_history) == self._frame_history.maxlen:
            self._processed_frames.discard(self._frame_history[0])
        self._processed_frames.add(frame_id)
        self._frame_history.append(frame_id)
        return True

    async def _emit_event(self, event: dict[str, Any]) -> None:
        await emit_with_aliases(self._emit_fn, event)

    async def _emit_transcript_delta(self, text: str) -> None:
        await self._emit_event(
            server_event(
                SERVER_OUTPUT_AUDIO_TRANSCRIPT_DELTA,
                response_id=self._conversation.response_id,
                item_id=self._conversation.assistant_item_id,
                output_index=self._conversation.assistant_output_index,
                content_index=0,
                delta=text,
            )
        )

    def _claim_user_item(self, item_id: str) -> dict[str, Any] | None:
        """Capture the committed user item before the wire write can yield."""
        if not self._conversation.announce_user_item():
            return None
        transcript = self._conversation.pending_user_transcript or ""
        return server_event(
            SERVER_ITEM_CREATED,
            previous_item_id=None,
            item={
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": [{"type": "input_audio", "transcript": transcript}],
            },
        )

    async def _emit_final_transcript(self, item_id: str, transcript: str) -> None:
        await self._emit_event(
            server_event(
                SERVER_INPUT_TRANSCRIPT_COMPLETED,
                item_id=item_id,
                content_index=0,
                transcript=transcript,
            )
        )

    def _take_transcript_item(self, end_id: int | None) -> str | None:
        """Claim the pending item for a provider segment or a semantic turn."""
        for item_id, ends in self._pending_user_transcripts.items():
            if end_id is None or end_id in ends:
                self._pending_user_transcripts.pop(item_id)
                return item_id
        return None

    async def _handle_final_transcript(self, frame: TranscriptionFrame) -> None:
        end_id = frame.metadata.get(ASR_SEGMENT_END)
        transcript = frame.text or ""
        item_id = self._take_transcript_item(end_id)
        if item_id is not None:
            await self._emit_final_transcript(item_id, transcript)
            return
        if not self._awaiting_speech_after_clear and (end_id is None or end_id in self._active_segment_ends):
            self._conversation.set_user_transcript(transcript)

    async def _emit_transcript_failure(self, item_id: str, code: str, message: str) -> None:
        await self._emit_event(
            server_event(
                "conversation.item.input_audio_transcription.failed",
                item_id=item_id,
                content_index=0,
                error={"code": code, "message": message, "type": "server_error"},
            )
        )

    async def on_input_cleared(self) -> None:
        """Close the discarded input stream without affecting assistant playback."""
        self._input_epoch += 1
        self._awaiting_speech_after_clear = True
        self._conversation.clear_user_item()
        self._reset_speech_events()
        self._active_segment_ends.clear()
        if self._model_transcribes_committed_audio:
            return
        pending = tuple(self._pending_user_transcripts)
        self._pending_user_transcripts.clear()
        for item_id in pending:
            await self._emit_transcript_failure(item_id, "input_audio_buffer_cleared", "Input was cleared")

    @property
    def _model_transcribes_committed_audio(self) -> bool:
        return self._input_generation is not None and self._input_generation.model_transcribes_committed_audio

    def _input_audio_ms(self) -> int:
        """Return the current input-audio clock position."""
        return int(self._conversation.input_audio_samples * 1000 / max(self._conversation.input_sample_rate, 1))

    async def _emit_speech_started(self, item_id: str, audio_start_ms: int) -> None:
        if self._speech_started_emitted:
            return
        self._speech_started_emitted = True
        await self._emit_event(
            server_event(
                SERVER_SPEECH_STARTED,
                item_id=item_id,
                audio_start_ms=audio_start_ms,
            )
        )

    async def _emit_speech_stopped(self, item_id: str, audio_end_ms: int) -> None:
        if not self._speech_started_emitted or self._speech_stopped_emitted:
            return
        self._speech_stopped_emitted = True
        await self._emit_event(
            server_event(
                SERVER_SPEECH_STOPPED,
                item_id=item_id,
                audio_end_ms=audio_end_ms,
            )
        )

    def _reset_speech_events(self) -> None:
        self._speech_started_emitted = False
        self._speech_stopped_emitted = False

    def take_response_telemetry(self) -> RealtimeResponseTelemetry:
        """Snapshot passively collected metrics for the next ``response.done``."""
        try:
            return self._metrics.finish()
        except Exception:
            logger.exception("Realtime metrics snapshot failed; emitting response without telemetry")
            self._metrics.clear()
            return RealtimeResponseTelemetry()

    def on_response_cancelled(self) -> str:
        """Invalidate buffered LLM text for a cancelled turn; return drained text."""
        text = self._llm_text_buffer
        self._llm_text_buffer = ""
        self._llm_text_generation = 0
        self._bot_transcript_from_tts = False
        self._waiting_for_metrics_scope_after_cancel = True
        self._reset_turn_tracking()
        return text

    def shutdown(self) -> None:
        """Clear buffers on transport / session teardown."""
        self._llm_text_buffer = ""
        self._llm_text_generation = 0
        self._metrics.clear()
        self._waiting_for_metrics_scope_after_cancel = False
        self._processed_metric_frames.clear()
        self._metric_frame_history.clear()
        self._reset_speech_events()
        self._pending_user_transcripts.clear()
        self._active_segment_ends.clear()
        self._clear_frame_dedupe()
        self._reset_turn_tracking()
        self._tts_contexts.clear()
        self._latest_native_tts_context = None

    async def on_push_frame(self, data: FramePushed) -> None:
        """Map relevant frames to Realtime server events.

        ``InterruptionFrame`` is handled in either direction (barge-in often
        travels upstream). Other lifecycle frames are downstream-only. A nonfatal
        provider failure with a recorded outcome settles on its owning LLM end frame.

        Pipecat sends the TTS stop twice. Consume its frame ID when the output
        transport forwards it after draining the audio queue.
        """
        frame = data.frame
        if isinstance(frame, ErrorFrame):
            owner = frame.metadata.get(REALTIME_RESPONSE_OWNER)
            if owner is not None and not self._owns_response(owner):
                return
            if not self._remember_frame(frame.id):
                return
            if isinstance(frame.processor, TTSService) and not frame.fatal:
                context = self._latest_native_tts_context
                if context is not None and self._conversation.is_active_generation(context.generation):
                    self._tts_failed_generation = context.generation
                return
            outcome = frame.metadata.get(REALTIME_PROVIDER_OUTCOME)
            if isinstance(outcome, ProviderOutcome) and outcome.failure is not None:
                if frame.fatal:
                    await self._finish_response(
                        status="failed",
                        status_details=failed_model_output_details(outcome.failure.code, str(outcome.failure)),
                    )
                return
            generation = self._conversation.response_generation
            try:
                await self._emit_event(
                    RealtimeProtocolError(
                        "A Realtime pipeline service failed.", "pipeline_error", error_type="server_error"
                    ).to_event()
                )
                if self._conversation.response_generation != generation:
                    return
                if frame.fatal:
                    if self._conversation.response_requested:
                        await announce_response_created(self._conversation, self._emit_fn)
                    await self._finish_response(status="failed")
                else:
                    if not isinstance(outcome, ProviderOutcome) and self._is_completion_failure(frame):
                        self._failed_generation = self._run_generations[0]
                    self._conversation.release_response_request()
            except Exception:
                logger.exception("RealtimeLifecycleObserver failed while handling pipeline error")
            return

        if isinstance(frame, InterruptionFrame):
            boundary_id = min(frame.id, frame.broadcast_sibling_id or frame.id)
            if not self._remember_frame(boundary_id) or frame.id in self._conversation.applied_interruption_ids:
                return
            generation = self._conversation.response_generation
            response_id = self._conversation.response_id
            try:
                if (
                    self._reserve_output_reset is not None
                    and data.direction == FrameDirection.DOWNSTREAM
                    and response_id is not None
                    and self._conversation.is_active_generation(generation)
                ):
                    self._reserve_output_reset(data, frame, response_id)
                await self._finish_response(status="cancelled")
                if self._conversation.response_generation == generation:
                    self._reset_turn_tracking()
            except Exception:
                logger.exception("RealtimeLifecycleObserver failed while handling interruption")
            return

        if isinstance(frame, TTSStoppedFrame) and not isinstance(data.source, BaseOutputTransport):
            return

        if data.direction != FrameDirection.DOWNSTREAM and not (
            self._model_transcribes_committed_audio
            and isinstance(frame, TranscriptionFrame)
            and ASR_SEGMENT_END in frame.metadata
        ):
            return
        if isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame)) and (
            (owner := frame.metadata.get(REALTIME_RESPONSE_OWNER)) is not None and not self._owns_response(owner)
        ):
            return
        if isinstance(frame, TTSAudioRawFrame) and isinstance(data.source, TTSService):
            context = self._tts_contexts.get(frame.context_id or "")
            if context is not None and frame.audio:
                context.received_audio = True
            return
        if isinstance(frame, (MetricsFrame, RTVIServerMessageFrame)):
            if self._remember_metric_frame(frame.id):
                try:
                    if self._waiting_for_metrics_scope_after_cancel:
                        response_started = (
                            self._conversation.response_requested or self._conversation.response_status == "in_progress"
                        )
                        new_asr_started = isinstance(frame, MetricsFrame) and any(
                            isinstance(item, TTFBMetricsData) and _processor_category(item.processor) == "asr"
                            for item in frame.data
                        )
                        if not response_started and not new_asr_started:
                            return
                        self._metrics.clear()
                        self._waiting_for_metrics_scope_after_cancel = False
                    self._metrics.consume(frame)
                except Exception:
                    logger.exception("Realtime metrics collection failed; ignoring metric frame")
            return
        if not isinstance(frame, _OBSERVED_FRAME_TYPES):
            return
        if isinstance(frame, LLMFullResponseEndFrame):
            if (
                isinstance(data.source, LLMService)
                and REALTIME_PROVIDER_OUTCOME not in frame.metadata
                and self._run_generations
                and self._native_run_has_no_output(self._run_generations[0])
            ):
                frame.metadata.setdefault(REALTIME_RESPONSE_OWNER, self._conversation.response_id)
            if not isinstance(data.destination, BaseOutputTransport) and self._awaiting_synthesis_disposition(frame):
                return
        if not self._remember_frame(frame.id):
            return

        try:
            if isinstance(frame, TTSStartedFrame):
                self._track_tts_start(frame, native=isinstance(data.source, TTSService))
            else:
                await self._handle_frame(frame)
        except Exception:
            logger.exception("RealtimeLifecycleObserver failed while handling frame")

    def _awaiting_synthesis_disposition(self, frame: LLMFullResponseEndFrame) -> bool:
        """Give downstream speech and silence decisions time to settle a no-item reply."""
        if frame.skip_tts:
            return False
        outcome = frame.metadata.get(REALTIME_PROVIDER_OUTCOME)
        if not isinstance(outcome, ProviderOutcome):
            return bool(
                frame.metadata.get(REALTIME_RESPONSE_OWNER)
                and self._run_generations
                and self._native_run_has_no_output(self._run_generations[0])
            )
        return (
            outcome.finished
            and outcome.failure is None
            and outcome.finish_reason == "stop"
            and outcome.saw_text
            and not outcome.saw_tool
            and not self._conversation.output_item_announced
        )

    def _native_run_has_no_output(self, generation: int) -> bool:
        """Check an owned native run for speech or tool output."""
        return bool(
            generation
            and self._conversation.is_active_generation(generation)
            and not self._conversation.output_item_announced
            and not self._conversation.function_call_items
            and self._server_tool_generation != generation
        )

    def _track_tts_start(self, frame: TTSStartedFrame, *, native: bool) -> None:
        """Remember the source context before the output transport plays it."""
        if not frame.context_id:
            return
        context = self._tts_contexts.get(frame.context_id)
        generation = self._open_generation()
        if not generation:
            if native:
                self._latest_native_tts_context = context
            return
        if context is not None and context.generation != generation:
            return
        if context is None and len(self._tts_contexts) == self._frame_history.maxlen:
            self._tts_contexts.pop(next(iter(self._tts_contexts)))
        context = _SynthesisContext(generation, native)
        self._tts_contexts[frame.context_id] = context
        if native:
            self._latest_native_tts_context = context
        self._audio_drained_generation = None

    async def _handle_frame(self, frame: Frame) -> None:
        if stale_input(frame):
            return
        owner = frame.metadata.get(REALTIME_RESPONSE_OWNER)
        if owner is not None and not self._owns_response(owner):
            return

        semantic_results = self._input_generation is not None and self._input_generation.semantic_turn_results
        model_transcribes = self._model_transcribes_committed_audio

        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._awaiting_speech_after_clear = False
            if self._speech_stopped_emitted:
                self._reset_speech_events()
            item_id, audio_start_ms = self._conversation.begin_user_turn()
            await self._emit_speech_started(item_id, audio_start_ms)
            return

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            if not self._speech_started_emitted:
                return
            self._active_segment_ends.add(frame.id)
            item_id = self._conversation.begin_user_item()
            await self._emit_speech_stopped(item_id, self._input_audio_ms())
            return

        if isinstance(frame, UserStartedSpeakingFrame):
            self._awaiting_speech_after_clear = False
            item_id, audio_start_ms = self._conversation.begin_user_turn()
            await self._emit_speech_started(item_id, audio_start_ms)
            return

        if isinstance(frame, UserStoppedSpeakingFrame):
            if self._awaiting_speech_after_clear:
                return
            epoch = self._input_epoch
            item_id, audio_end_ms = self._conversation.stop_user_turn()
            await self._emit_speech_stopped(item_id, audio_end_ms)
            if epoch != self._input_epoch:
                return
            item = self._claim_user_item(item_id)
            committed_transcript = self._conversation.pending_user_transcript
            await self._emit_event(
                server_event(
                    SERVER_AUDIO_COMMITTED,
                    item_id=item_id,
                    previous_item_id=None,
                )
            )
            if item is not None:
                await self._emit_event(item)
            cleared = epoch != self._input_epoch
            transcript = committed_transcript if cleared else self._conversation.pending_user_transcript
            segment_ends = (
                frozenset({semantic_stop_id(frame)})
                if semantic_results or model_transcribes
                else frozenset(self._active_segment_ends)
            )
            if not cleared:
                self._active_segment_ends.clear()
                self._conversation.clear_user_item()
                self._reset_speech_events()
            if transcript is not None:
                await self._emit_final_transcript(item_id, transcript)
            elif cleared and not model_transcribes:
                await self._emit_transcript_failure(item_id, "input_audio_buffer_cleared", "Input was cleared")
            else:
                self._pending_user_transcripts[item_id] = segment_ends
                if len(self._pending_user_transcripts) > _MAX_PENDING_TRANSCRIPTS:
                    oldest = next(iter(self._pending_user_transcripts))
                    self._pending_user_transcripts.pop(oldest)
                    await self._emit_transcript_failure(
                        oldest,
                        "transcription_timeout",
                        "The provider did not return a final transcript for this turn",
                    )
            return

        if isinstance(frame, InterimTranscriptionFrame):
            if self._conversation.user_turn_start_sample is None or self._conversation.user_turn_stopped:
                return
            item_id = self._conversation.begin_user_item()
            await self._emit_event(
                server_event(
                    SERVER_INPUT_TRANSCRIPT_DELTA,
                    item_id=item_id,
                    content_index=0,
                    delta=frame.text or "",
                )
            )
            return

        if isinstance(frame, TranscriptionFrame):
            if not semantic_results and (not model_transcribes or ASR_SEGMENT_END in frame.metadata):
                await self._handle_final_transcript(frame)
            return

        if isinstance(frame, RealtimeSemanticASRResultFrame):
            item_id = self._take_transcript_item(frame.turn_stop_id)
            if item_id is not None:
                if frame.transcript:
                    await self._emit_final_transcript(item_id, frame.transcript)
                else:
                    await self._emit_transcript_failure(
                        item_id, "transcription_failed", "No final transcript was available for this turn"
                    )
            return

        if isinstance(frame, BotStartedSpeakingFrame):
            context = self._latest_native_tts_context
            generation = context.generation if owner is None and context is not None else None
            if generation is not None and not self._conversation.is_active_generation(generation):
                return
            response_id, created = await self._ensure_response_announced(generation=generation)
            if created and self._conversation.response_id == response_id:
                self._bot_transcript_from_tts = False
                self._llm_text_buffer = ""
                self._llm_text_generation = 0
            return

        if isinstance(frame, TTSTextFrame):
            context = self._tts_contexts.get(frame.context_id) if frame.context_id else None
            generation = context.generation if context is not None else None
            if generation is not None and not self._conversation.is_active_generation(generation):
                return
            text = frame.text or ""
            if not text:
                return
            if speakable(text):
                response_id, _ = await self._ensure_response_announced(generation=generation)
                if self._conversation.response_id != response_id or not self._open_generation():
                    return
            elif not self._conversation.output_item_announced or self._conversation.response_status != "in_progress":
                return
            previous = self._conversation.assistant_transcript
            if (
                previous
                and not frame.includes_inter_frame_spaces
                and not previous[-1].isspace()
                and not text[0].isspace()
            ):
                text = f" {text}"
            self._conversation.append_assistant_transcript(text)
            self._bot_transcript_from_tts = True
            self._llm_text_buffer = ""
            self._llm_text_generation = 0
            await self._emit_transcript_delta(text)
            return

        if isinstance(frame, LLMTextFrame):
            text = frame.text or ""
            if not text:
                return
            if speakable(text):
                response_id, _ = await self._ensure_response_announced()
                if self._conversation.response_id != response_id or not self._open_generation():
                    return
                self._audio_drained_generation = None
            elif self._conversation.response_status != "in_progress":
                return
            self._llm_text_buffer += text
            self._llm_text_generation = self._conversation.response_generation
            return

        if isinstance(frame, LLMFullResponseStartFrame):
            generation = self._open_generation()
            self._run_generations.append(generation)
            if self._followup_generation == generation:
                self._followup_generation = None
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            if self._run_generations:
                generation = self._run_generations.popleft()
            else:
                generation = self._open_generation() if frame.skip_tts is True else 0
            outcome = frame.metadata.get(REALTIME_PROVIDER_OUTCOME)
            if (
                not generation
                and owner is not None
                and isinstance(outcome, ProviderOutcome)
                and outcome.finish_reason in INCOMPLETE_FINISH_REASONS
            ):
                generation = self._open_generation()
            if generation and isinstance(outcome, ProviderOutcome):
                if outcome.finished or outcome.failure is not None:
                    self._record_provider_outcome(generation, outcome, skip_tts=frame.skip_tts is True)
            elif (
                owner is not None
                and not (frame.skip_tts or frame.metadata.get(REALTIME_SILENT_RESPONSE))
                and self._native_run_has_no_output(generation)
            ):
                self._provider_terminal = generation, empty_model_output_details()
            await self._settle_generation(generation, skip_tts=frame.skip_tts is True)
            return

        if isinstance(frame, FunctionCallsStartedFrame):
            calls = frame.function_calls or ()
            client_continues = any(self._client_tool_name(call.function_name) is not None for call in calls)
            for call in calls:
                if owner is not None and not self._owns_response(owner):
                    return
                function_name = call.function_name or ""
                if self._client_tool_name(function_name) is not None:
                    await self._emit_client_function_call(
                        tool_call_id=call.tool_call_id or "",
                        function_name=function_name,
                        arguments=call.arguments,
                        owner=owner,
                    )
                    continue
                self._track_tool_call(call.tool_call_id, frame.group_id)
                if client_continues:
                    self._client_continued_tool_calls.add(call.tool_call_id)
                await self._emit_server_tool_started(
                    tool_call_id=call.tool_call_id or "",
                    function_name=function_name,
                    arguments=call.arguments,
                )
            return

        if isinstance(frame, FunctionCallInProgressFrame):
            if self._client_tool_name(frame.function_name or "") is not None:
                return
            self._track_tool_call(frame.tool_call_id, frame.group_id)
            await self._emit_server_tool_started(
                tool_call_id=frame.tool_call_id or "",
                function_name=frame.function_name or "",
                arguments=frame.arguments,
            )
            return

        if isinstance(frame, FunctionCallCancelFrame):
            runs_llm = frame.run_llm and not self._group_has_pending_siblings(frame.tool_call_id)
            await self._settle_tool_call(frame.tool_call_id, runs_llm=runs_llm)
            return

        if isinstance(frame, FunctionCallResultFrame):
            if self._client_tool_name(frame.function_name or "") is not None:
                return
            await self._emit_event(
                server_event(
                    SERVER_NVIDIA_TOOL_COMPLETED,
                    tool_call_id=frame.tool_call_id or "",
                    name=frame.function_name or "",
                    arguments=frame.arguments,
                    result=frame.result,
                )
            )
            if frame.properties is not None and not frame.properties.is_final:
                return
            await self._settle_tool_call(
                frame.tool_call_id or "",
                runs_llm=_tool_result_runs_llm(
                    frame, group_has_pending_siblings=self._group_has_pending_siblings(frame.tool_call_id)
                ),
            )
            return

        if isinstance(frame, TTSStoppedFrame):
            generation = self._open_generation()
            context = self._tts_contexts.get(frame.context_id) if frame.context_id else None
            if generation and (context is None or context.generation == generation):
                if context is not None and context.native and not context.received_audio:
                    self._tts_failed_generation = generation
                self._audio_drained_generation = generation
                await self._settle_generation(generation)
            return

    def _client_tool_name(self, function_name: str) -> str | None:
        """Return the client tool name behind a provider function name, if any."""
        if self._client_tools is None or not function_name:
            return None
        return self._client_tools.public_name(function_name)

    def _owns_response(self, response_id: str) -> bool:
        return self._conversation.response_id == response_id and bool(self._open_generation())

    async def _emit_client_function_call(
        self, *, tool_call_id: str, function_name: str, arguments: Any, owner: str | None = None
    ) -> None:
        if self._client_tools is None or not tool_call_id or tool_call_id in self._emitted_function_calls:
            return
        response_id = owner
        if response_id is None:
            response_id, _ = await announce_response_created(self._conversation, self._emit_fn)
        if not self._owns_response(response_id):
            return
        name = self._client_tool_name(function_name) or function_name
        if self._settle_tool_announcements is None and not self._client_tools.call_emitted(
            call_id=tool_call_id, name=name, response_id=response_id
        ):
            return
        self._emitted_function_calls.add(tool_call_id)
        arguments_json = arguments if isinstance(arguments, str) else json.dumps(arguments or {}, default=str)
        self._bind_run_to_response()

        async def publish(event: dict[str, Any]) -> None:
            if self._settle_tool_announcements is not None:
                event = {**event, REALTIME_RESPONSE_OWNER: response_id}
            await self._emit_fn(event)

        await announce_function_call(
            self._conversation,
            publish,
            call_id=tool_call_id,
            name=name,
            arguments=arguments_json or "{}",
            response_id=response_id,
        )

    def _bind_run_to_response(self) -> None:
        """Bind an automatic run once it has published its first output."""
        generation = self._open_generation()
        if self._run_generations and self._run_generations[-1] == 0:
            self._run_generations[-1] = generation
        for call_id, owner in self._tool_calls.items():
            if owner == 0:
                self._tool_calls[call_id] = generation
        if self._server_tool_generation == 0:
            self._server_tool_generation = generation

    def _track_tool_call(self, tool_call_id: str, group_id: str | None) -> None:
        if tool_call_id:
            generation = self._open_generation()
            if self._tool_calls.setdefault(tool_call_id, generation) == generation:
                self._server_tool_generation = generation
            if group_id:
                self._tool_call_groups[tool_call_id] = group_id

    def _group_has_pending_siblings(self, tool_call_id: str) -> bool:
        group_id = self._tool_call_groups.get(tool_call_id)
        return group_id is not None and any(
            call_id != tool_call_id and group == group_id for call_id, group in self._tool_call_groups.items()
        )

    def _is_completion_failure(self, frame: ErrorFrame) -> bool:
        """Return whether ``frame`` reports a failed LLM completion (not a tool error)."""
        return (
            bool(self._run_generations)
            and isinstance(frame.processor, LLMService)
            and (
                frame.category != ErrorCategory.APPLICATION
                or (
                    not self._conversation.output_item_announced
                    and self._run_generations[0] not in self._tool_calls.values()
                )
            )
        )

    async def _settle_tool_call(self, tool_call_id: str, *, runs_llm: bool) -> None:
        """Account for a tool call that finished or was cancelled."""
        generation = self._tool_calls.pop(tool_call_id, None)
        self._tool_call_groups.pop(tool_call_id, None)
        client_continues = tool_call_id in self._client_continued_tool_calls
        self._client_continued_tool_calls.discard(tool_call_id)
        self._emitted_function_calls.discard(tool_call_id)
        if generation is None:
            return
        if runs_llm and not client_continues:
            self._followup_generation = generation
            return
        await self._settle_generation(generation)

    async def _settle_generation(self, generation: int, *, skip_tts: bool = False) -> None:
        """React to the end of an LLM run or tool round owned by ``generation``.

        A response with an announced assistant item finishes on
        ``TTSStoppedFrame``. One without an item (nothing speakable yet) has no
        audio to wait for, so it finishes once its own LLM runs and tool calls
        are done and no tool follow-up run is due.
        """
        if (
            generation in self._run_generations
            or generation in self._tool_calls.values()
            or self._followup_generation == generation
        ):
            return
        if not generation or not self._conversation.is_active_generation(generation):
            return
        if self._conversation.output_item_announced and not (skip_tts or self._audio_drained_generation == generation):
            return
        if self._failed_generation == generation:
            await self._finish_response(status="failed")
            return
        terminal = self._provider_terminal
        details = terminal[1] if terminal is not None and terminal[0] == generation else None
        if self._tts_failed_generation == generation and (details is None or details["type"] != "failed"):
            details = provider_error_details()
        if (
            details is not None
            and details.get("error", {}).get("code") == "empty_llm_response"
            and (self._conversation.output_item_announced or self._conversation.function_call_items)
        ):
            details = None
        await self._finish_response(status=details["type"] if details else "completed", status_details=details)

    def _record_provider_outcome(self, generation: int, outcome: ProviderOutcome, *, skip_tts: bool) -> None:
        self._provider_terminal = None
        if outcome.failure is not None:
            self._provider_terminal = (
                generation,
                failed_model_output_details(outcome.failure.code, str(outcome.failure)),
            )
        elif outcome.finish_reason in INCOMPLETE_FINISH_REASONS:
            self._provider_terminal = generation, incomplete_model_output_details(outcome.finish_reason)
        elif not (skip_tts or outcome.saw_tool or self._conversation.output_item_announced):
            self._provider_terminal = generation, empty_model_output_details()

    async def _ensure_response_announced(self, *, generation: int | None = None) -> tuple[str, bool]:
        if generation is None:
            generation = self._open_generation() or None
        response_id, created = await announce_response(self._conversation, self._emit_fn, generation=generation)
        if self._conversation.response_id == response_id and self._open_generation():
            self._bind_run_to_response()
        return response_id, created

    async def _emit_server_tool_started(
        self,
        *,
        tool_call_id: str,
        function_name: str,
        arguments: Any,
    ) -> None:
        call_id = tool_call_id or ""
        if call_id and call_id in self._emitted_function_calls:
            return
        if call_id:
            self._emitted_function_calls.add(call_id)
        await self._emit_event(
            server_event(
                SERVER_NVIDIA_TOOL_STARTED,
                tool_call_id=call_id,
                name=str(function_name or ""),
                arguments=arguments if arguments is not None else {},
            )
        )

    async def _finish_response(self, *, status: str, status_details: dict[str, Any] | None = None) -> None:
        generation = self._open_generation()
        if not generation:
            self._llm_text_buffer = ""
            self._llm_text_generation = 0
            self._bot_transcript_from_tts = False
            return

        if (
            not self._bot_transcript_from_tts
            and self._llm_text_generation == generation
            and self._llm_text_buffer
            and not self._conversation.assistant_transcript
            and self._conversation.output_item_announced
        ):
            buffer = self._llm_text_buffer
            self._conversation.append_assistant_transcript(buffer)
            await self._emit_transcript_delta(buffer)
            if not self._conversation.is_active_generation(generation):
                return

        drained_synthesis_failure = (
            status == "failed"
            and self._tts_failed_generation == generation
            and self._audio_drained_generation == generation
        )
        settle_audio = (
            self._flush_output_audio
            if status in {"completed", "incomplete"} or drained_synthesis_failure
            else self._discard_output_audio
        )
        if settle_audio is not None:
            try:
                await settle_audio(generation)
            except Exception:
                logger.exception("Realtime output audio settlement failed")
            if not self._conversation.is_active_generation(generation):
                return

        response_id = self._conversation.response_id or ""
        for item in self._conversation.function_call_items:
            self._emitted_function_calls.discard(item["call_id"])
        self._bot_transcript_from_tts = False
        self._llm_text_buffer = ""
        self._llm_text_generation = 0
        finished_calls = [call_id for call_id, owner in self._tool_calls.items() if owner == generation]
        for call_id in finished_calls:
            self._tool_calls.pop(call_id, None)
            self._tool_call_groups.pop(call_id, None)
            self._client_continued_tool_calls.discard(call_id)
            self._emitted_function_calls.discard(call_id)
        if self._followup_generation == generation:
            self._followup_generation = None
        if self._failed_generation == generation:
            self._failed_generation = None
        if self._provider_terminal is not None and self._provider_terminal[0] == generation:
            self._provider_terminal = None
        if self._server_tool_generation == generation:
            self._server_tool_generation = None
        if self._audio_drained_generation == generation:
            self._audio_drained_generation = None
        if self._tts_failed_generation == generation:
            self._tts_failed_generation = None
        await finish_response(
            self._conversation,
            self._emit_fn,
            status=status,
            telemetry=self.take_response_telemetry(),
            status_details=status_details,
            settle_tool_announcements=self._settle_tool_announcements,
        )
        if self._client_tools is not None:
            await self._client_tools.response_finished(response_id=response_id, status=status)
