# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipecat FrameSerializer for OpenAI Realtime–shaped JSON WebSocket frames."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from loguru import logger
from pipecat.audio.utils import create_file_resampler, pcm_to_wav
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    OutputAudioRawFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.services.nvidia.tts import NvidiaTTSSettings

from nemotron_voice_agent.core.realtime.commands import (
    audio_truncate,
    decode_pcm_audio,
    function_call_output,
    item_to_append,
    parse_message_item,
    response_cancel_id,
    validate_response_create,
)
from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError, parse_client_event
from nemotron_voice_agent.core.realtime.settings import parse_parallel_tool_calls, parse_reasoning_events
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.audio import (
    DEFAULT_CLIENT_PCM_RATE,
    MAX_PENDING_INPUT_BYTES,
    PIPELINE_PCM_RATE,
    AudioResampler,
    canonicalize_session_pcm,
    encode_base64_audio,
    extract_client_input_format_type,
    extract_client_output_pcm_rate,
    extract_client_pcm_rate,
    validate_session_audio_config,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.client_tools import (
    RealtimeClientTools,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.conversation import ConversationState
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.events import (
    CLIENT_AUDIO_APPEND,
    CLIENT_AUDIO_CLEAR,
    CLIENT_AUDIO_COMMIT,
    CLIENT_ITEM_CREATE,
    CLIENT_ITEM_TRUNCATE,
    CLIENT_RESPONSE_CANCEL,
    CLIENT_RESPONSE_CREATE,
    CLIENT_SESSION_UPDATE,
    SERVER_AUDIO_CLEARED,
    SERVER_ITEM_CREATED,
    SERVER_OUTPUT_AUDIO_DELTA,
    SERVER_SESSION_UPDATED,
    EmitFn,
    emit_with_aliases,
    error_event,
    server_event,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import (
    RealtimeInputClearFrame,
    RealtimeInputGeneration,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.lifecycle import (
    announce_response,
    announce_response_created,
    finish_response,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.metrics import RealtimeResponseTelemetry
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.session import (
    live_session_patch,
    merge_session_patch,
    nvidia_public_view,
    unsupported_live_session_fields,
    validate_input_transcription,
    validate_server_vad,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.voice import resolve_realtime_tts_voice

if TYPE_CHECKING:
    from nemotron_voice_agent.core.realtime.lifecycle import SettleToolAnnouncements
    from nemotron_voice_agent.pipecat.runtime.gateways.realtime.history import RealtimeAssistantAggregator

CancelHook = Callable[[], str]
TelemetryHook = Callable[[], RealtimeResponseTelemetry]

_OUTPUT_RESET_DRAINED = "nva_realtime_output_reset_drained"

_CLIENT_TOOL_CONTEXT_TIMEOUT_SECS = 5.0
OUTPUT_PCM_RATE_FIELD = "_nva_output_pcm_rate"


class RealtimeFrameSerializer(FrameSerializer):
    """Convert Realtime JSON events ↔ Pipecat frames on ``FastAPIWebsocketTransport``.

    Extra server events go through :meth:`set_emit` (Pipecat returns one
    ``serialize()`` value per outbound frame). Transcript lifecycle is owned by
    :class:`gateways.realtime.observer.RealtimeLifecycleObserver`.
    """

    def __init__(
        self,
        *,
        session_view: dict[str, Any] | None = None,
        runtime_config: dict[str, Any] | None = None,
        conversation: ConversationState | None = None,
        params: FrameSerializer.InputParams | None = None,
    ) -> None:
        """Create a serializer bound to the current Realtime session view."""
        super().__init__(params or FrameSerializer.InputParams())
        self._session_view: dict[str, Any] = dict(session_view or {})
        self._runtime_config: dict[str, Any] = dict(runtime_config or {})
        self._conversation = conversation or ConversationState()
        self._resampler = AudioResampler()
        self._input_generation = RealtimeInputGeneration()
        self._pipeline_rate = PIPELINE_PCM_RATE
        self._client_in_rate = extract_client_pcm_rate(self._session_view)
        self._client_out_rate = extract_client_output_pcm_rate(self._session_view)
        self._emit: EmitFn | None = None
        self._on_response_cancel: CancelHook | None = None
        self._take_response_telemetry: TelemetryHook | None = None
        self._client_tools: RealtimeClientTools | None = None
        self._on_protocol_failure: Callable[[], Awaitable[None]] | None = None
        self.settle_tool_announcements: SettleToolAnnouncements | None = None
        self._assistant_history: RealtimeAssistantAggregator | None = None
        self._on_input_clear: Callable[[], Awaitable[None]] | None = None
        self._bytes_since_commit = 0
        self._downlink_lock = asyncio.Lock()
        self._pending_output_resets: dict[int, str] = {}
        self._output_ready = asyncio.Event()
        self._output_ready.set()
        self._output_closed = False

    @property
    def conversation(self) -> ConversationState:
        """Shared conversation / response id state for the observer."""
        return self._conversation

    @property
    def input_generation(self) -> RealtimeInputGeneration:
        """Return the stream generation shared by this session's Pipecat input path."""
        return self._input_generation

    @property
    def emit(self) -> EmitFn | None:
        """Registered Realtime event emit callback, if any."""
        return self._emit

    @property
    def reasoning_events_enabled(self) -> bool:
        """Return the summary opt-in negotiated before pipeline startup."""
        return parse_reasoning_events(self._session_view)

    @property
    def resetting_response(self) -> str | None:
        """Return an owner for old playback while an output fence is queued."""
        return next(iter(self._pending_output_resets.values()), None)

    def has_output_reset(self, frame_id: int) -> bool:
        """Return whether the interruption still needs to drain native playback."""
        return frame_id in self._pending_output_resets

    def reserve_output_reset(self, frame: InterruptionFrame, response_id: str) -> None:
        """Fence audio until the native sender retires this interruption."""
        if not self._output_closed and not frame.metadata.get(_OUTPUT_RESET_DRAINED):
            self._pending_output_resets.setdefault(frame.id, response_id)
            self._output_ready.clear()

    def finish_output_reset(self, frame: InterruptionFrame) -> None:
        """Open playback when the native output sender reaches the last active fence."""
        frame.metadata[_OUTPUT_RESET_DRAINED] = True
        self._pending_output_resets.pop(frame.id, None)
        if not self._pending_output_resets:
            self._output_ready.set()

    def close_output(self) -> None:
        """Release provider admission waits when the transport disconnects."""
        self._output_closed = True
        self._pending_output_resets.clear()
        self._output_ready.set()

    def set_emit(self, emit: EmitFn) -> None:
        """Register async callback used to send Realtime JSON events on the WS."""
        self._emit = emit

    def set_on_response_cancel(self, hook: CancelHook | None) -> None:
        """Register a sync hook that drains observer state on ``response.cancel``."""
        self._on_response_cancel = hook

    def set_client_tools(self, client_tools: RealtimeClientTools | None) -> None:
        """Register the session's client tools, which receive ``function_call_output`` items."""
        self._client_tools = client_tools

    def set_assistant_history(self, history: RealtimeAssistantAggregator) -> None:
        """Enable playback edits through the native assistant history owner."""
        self._assistant_history = history

    def record_audio_sent(self, item_id: str, delta: str, sample_rate: int) -> None:
        """Record successfully written audio at the rate used to encode the packet."""
        self._conversation.record_audio_sent(item_id, delta, sample_rate)

    def set_on_protocol_failure(self, callback: Callable[[], Awaitable[None]]) -> None:
        """Close the session if the model context can no longer be used safely."""
        self._on_protocol_failure = callback

    def set_on_input_clear(self, callback: Callable[[], Awaitable[None]]) -> None:
        """Invalidate input-side lifecycle state at the wire clear boundary."""
        self._on_input_clear = callback

    def set_response_telemetry_provider(self, hook: TelemetryHook | None) -> None:
        """Register an optional passive telemetry snapshot provider."""
        self._take_response_telemetry = hook

    def update_session_view(self, session_view: dict[str, Any]) -> None:
        """Refresh voice settings and reset resamplers when PCM rates change."""
        prev_in = self._client_in_rate
        prev_out = self._client_out_rate
        self._session_view = dict(session_view or {})
        self._client_in_rate = extract_client_pcm_rate(self._session_view)
        self._client_out_rate = extract_client_output_pcm_rate(self._session_view)
        if prev_in != self._client_in_rate or prev_out != self._client_out_rate:
            self._resampler.reset()
            logger.info(
                f"Realtime PCM rates changed in={prev_in}->{self._client_in_rate} "
                f"out={prev_out}->{self._client_out_rate}; resampler reset"
            )

    async def _emit_event(self, event: dict[str, Any]) -> None:
        if self._emit is None:
            logger.warning(f"Realtime emit not configured; dropping event type={event.get('type')}")
            return
        await emit_with_aliases(self._emit, event)

    async def setup(self, setup: FrameProcessorSetup) -> None:
        """Capture the pipeline sample rate from Pipecat's setup context."""
        await super().setup(setup)
        if setup.audio_in_sample_rate:
            self._pipeline_rate = int(setup.audio_in_sample_rate)
        elif setup.audio_out_sample_rate:
            self._pipeline_rate = int(setup.audio_out_sample_rate)

    async def serialize(self, frame: Frame) -> str | bytes | None:
        """Serialize outbound audio frames to Realtime JSON text."""
        if self.should_ignore_frame(frame):
            return None
        if isinstance(frame, OutputAudioRawFrame):
            return await self._serialize_output_audio(frame)
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        """Deserialize an inbound WebSocket message to a Pipecat frame."""
        try:
            message = parse_client_event(data)
        except RealtimeProtocolError as exc:
            await self._emit_event(exc.to_event())
            return None
        event_type = message["type"]
        echo_id = message.get("event_id")

        if event_type == CLIENT_AUDIO_APPEND:
            return await self._deserialize_append(message, echo_id)

        if event_type == CLIENT_AUDIO_COMMIT:
            return await self._deserialize_commit(echo_id)

        if event_type == CLIENT_AUDIO_CLEAR:
            return await self._deserialize_clear()

        if event_type == CLIENT_SESSION_UPDATE:
            return await self._deserialize_session_update(message, echo_id)

        if event_type == CLIENT_RESPONSE_CREATE:
            if not self._conversation.assistant_has_responded:
                logger.info("Rejecting response.create during welcome-message window")
                await self._emit_event(
                    error_event(
                        "response.create is not accepted before the first assistant response",
                        code="response_create_rejected_pre_intro",
                        event_id=echo_id,
                        param="type",
                    )
                )
                return None
            try:
                validate_response_create(message)
            except RealtimeProtocolError as exc:
                await self._emit_event(exc.with_event_id(echo_id).to_event())
                return None
            if self._emit is None:
                logger.warning("Realtime emit not configured; rejecting response.create")
                return None
            response_active = (
                self._conversation.response_requested or self._conversation.response_status == "in_progress"
            )
            if not response_active and not await self._client_tool_outputs_ready(echo_id):
                return None
            if not response_active and self._conversation.request_response():
                response_id, created = await announce_response_created(self._conversation, self._emit)
                if created:
                    run = LLMRunFrame()
                    run.metadata[REALTIME_RESPONSE_OWNER] = response_id
                    return run
            await self._emit_event(
                error_event(
                    "A response is already in progress",
                    code="conversation_already_has_active_response",
                    event_id=echo_id,
                    param="type",
                )
            )
            return None

        if event_type == CLIENT_RESPONSE_CANCEL:
            try:
                response_id = response_cancel_id(message)
            except RealtimeProtocolError as exc:
                await self._emit_event(exc.with_event_id(echo_id).to_event())
                return None
            active_id = self._conversation.response_id
            if self._conversation.response_status != "in_progress" or not active_id:
                await self._emit_event(
                    error_event(
                        "Cancellation failed: no active response found.",
                        code="response_cancel_not_active",
                        event_id=echo_id,
                    )
                )
                return None
            if response_id is not None and response_id != active_id:
                await self._emit_event(
                    error_event(
                        "response_id does not match the active response",
                        code="invalid_value",
                        event_id=echo_id,
                        param="response_id",
                    )
                )
                return None
            return await self._cancel_active_response(active_id)

        if event_type == CLIENT_ITEM_TRUNCATE:
            return await self._deserialize_truncate(message, echo_id)

        if event_type == CLIENT_ITEM_CREATE:
            return await self._deserialize_item_create(message, echo_id)

        await self._emit_event(
            error_event(
                f"Event type '{event_type}' is not supported in v1",
                code="unsupported_event",
                event_id=echo_id,
                param="type",
            )
        )
        return None

    async def _deserialize_session_update(self, message: dict[str, Any], echo_id: str | None) -> Frame | None:
        """Apply live settings and accept echoes of unchanged startup fields."""
        session_patch = message.get("session")
        if not isinstance(session_patch, dict):
            await self._emit_event(
                error_event(
                    "session.update requires a session object",
                    code="invalid_session",
                    event_id=echo_id,
                    param="session",
                )
            )
            return None

        try:
            parse_reasoning_events(session_patch)
            validate_session_audio_config(session_patch)
            validate_input_transcription(session_patch)
            validate_server_vad(session_patch)
            if "parallel_tool_calls" in session_patch:
                parse_parallel_tool_calls(session_patch["parallel_tool_calls"])
        except RealtimeProtocolError as exc:
            exc.event_id = echo_id
            await self._emit_event(exc.to_event())
            return None
        except ValueError as exc:
            await self._emit_event(error_event(str(exc), code="invalid_session", event_id=echo_id, param="session"))
            return None

        unsupported = unsupported_live_session_fields(session_patch, self._session_view)
        if unsupported:
            fields = ", ".join(unsupported)
            await self._emit_event(
                error_event(
                    f"Post-handoff session.update cannot apply [{fields}]; "
                    "reconnect to change instructions/tools/temperature/nvidia. "
                    "Live: voice, audio format/rate, and transcription selector only; "
                    "turn detection is immutable",
                    code="unsupported_live_session_update",
                    event_id=echo_id,
                    param="session",
                )
            )
            return None

        patch = live_session_patch(session_patch)
        if "input_audio_format" in patch or "output_audio_format" in patch:
            audio_patch = dict(patch.get("audio") or {})
            if "input_audio_format" in patch:
                input_patch = dict(audio_patch.get("input") or {})
                input_patch["format"] = patch.pop("input_audio_format")
                audio_patch["input"] = input_patch
            if "output_audio_format" in patch:
                output_patch = dict(audio_patch.get("output") or {})
                output_patch["format"] = patch.pop("output_audio_format")
                audio_patch["output"] = output_patch
            patch["audio"] = audio_patch

        view = merge_session_patch(self._session_view, patch)
        canonicalize_session_pcm(view, self._session_view)
        rate_change = None
        if extract_client_pcm_rate(view) != self._client_in_rate:
            rate_change = "session.audio.input.format.rate"
        elif extract_client_output_pcm_rate(view) != self._client_out_rate:
            rate_change = "session.audio.output.format.rate"
        if await self._reject_active_rate_change(rate_change, echo_id):
            return None

        voice = ""
        if isinstance(patch.get("voice"), str):
            voice = patch["voice"].strip()
        audio = patch.get("audio")
        if isinstance(audio, dict):
            output = audio.get("output")
            if isinstance(output, dict) and isinstance(output.get("voice"), str):
                voice = output["voice"].strip()
        if voice:
            nvidia = self._runtime_config
            voice_config = {
                "tts_voice_id": voice,
                "tts_server": nvidia.get("tts_server", ""),
                "tts_function_id": nvidia.get("tts_function_id", ""),
                "tts_model": nvidia.get("tts_model", ""),
            }
            voice = await asyncio.to_thread(resolve_realtime_tts_voice, voice_config, voice_was_set=True) or voice
            if await self._reject_active_rate_change(rate_change, echo_id):
                return None
            self._runtime_config["tts_voice_id"] = voice
            audio = dict(view.get("audio") or {})
            output = dict(audio.get("output") or {})
            output["voice"] = voice
            audio["output"] = output
            view["audio"] = audio
            view["voice"] = voice
        nvidia = view.get("nvidia")
        if isinstance(nvidia, dict):
            view["nvidia"] = nvidia_public_view(nvidia)
        self.update_session_view(view)
        await self._emit_event(server_event(SERVER_SESSION_UPDATED, session=dict(self._session_view)))

        if voice:
            return TTSUpdateSettingsFrame(delta=NvidiaTTSSettings(voice=voice))
        return None

    async def _reject_active_rate_change(self, param: str | None, echo_id: str | None) -> bool:
        """Reject a rate change while audio may still use the current configuration."""
        if param is None or self._conversation.response_status != "in_progress":
            return False
        await self._emit_event(
            error_event(
                "Wait for the current response before changing PCM rates",
                code="invalid_session",
                event_id=echo_id,
                param=param,
            )
        )
        return True

    async def _deserialize_truncate(self, message: dict[str, Any], echo_id: str | None) -> Frame | None:
        try:
            item_id, end_ms = audio_truncate(message)
            history = self._assistant_history
            await self._conversation.wait_for_playback_offset(item_id, end_ms)
            if history is not None:
                history.check_item(item_id)
            remove_transcript = self._conversation.truncate_audio(item_id, end_ms)
            if history is not None and remove_transcript:
                history.discard_unheard(item_id)
        except RealtimeProtocolError as exc:
            await self._emit_event(exc.with_event_id(echo_id).to_event())
            return None

        interruption = None
        active_response = self._conversation.response_id
        active_item = (
            self._conversation.response_status == "in_progress" and item_id == self._conversation.assistant_item_id
        )
        if active_response and active_item:
            interruption = await self._cancel_active_response(active_response)
        await self._conversation.wait_assistant_item_terminal(item_id)
        await self._emit_event(
            server_event("conversation.item.truncated", item_id=item_id, content_index=0, audio_end_ms=end_ms)
        )
        return interruption

    async def _deserialize_commit(self, echo_id: str | None) -> Frame | None:
        if self._bytes_since_commit <= 0:
            await self._emit_event(
                error_event(
                    "input_audio_buffer is empty; append audio before commit",
                    code="input_audio_buffer_commit_empty",
                    event_id=echo_id,
                )
            )
            return None

        self._bytes_since_commit = 0
        return None

    async def _deserialize_clear(self) -> Frame:
        self._input_generation.current += 1
        self._bytes_since_commit = 0
        self._resampler.reset_uplink()
        if self._on_input_clear is not None:
            await self._on_input_clear()
        else:
            self._conversation.clear_user_item()
        await self._emit_event(server_event(SERVER_AUDIO_CLEARED))
        return self._input_generation.stamp(RealtimeInputClearFrame(self._input_generation))

    async def _deserialize_append(self, message: dict[str, Any], echo_id: str | None) -> Frame | None:
        fmt = extract_client_input_format_type(self._session_view)
        if fmt != "audio/pcm":
            await self._emit_event(
                error_event(
                    f"v1 supports audio/pcm only (got {fmt})",
                    code="unsupported_audio_format",
                    event_id=echo_id,
                    param="session.audio.input.format.type",
                )
            )
            return None

        try:
            raw = decode_pcm_audio(message.get("audio"))
        except RealtimeProtocolError as exc:
            await self._emit_event(exc.with_event_id(echo_id).to_event())
            return None
        generation = self._input_generation.current
        try:
            pcm = await self._resampler.to_pipeline(
                raw,
                self._client_in_rate or DEFAULT_CLIENT_PCM_RATE,
                pipeline_rate=self._pipeline_rate,
            )
        except ValueError as exc:
            await self._emit_event(error_event(str(exc), code="invalid_audio", event_id=echo_id, param="audio"))
            return None

        if not pcm or generation != self._input_generation.current:
            return None

        if len(pcm) > MAX_PENDING_INPUT_BYTES:
            await self._emit_event(
                error_event(
                    "input_audio_buffer.append decoded audio exceeds max size",
                    code="input_buffer_overflow",
                    event_id=echo_id,
                    param="audio",
                )
            )
            return None

        self._bytes_since_commit += len(pcm)
        self._conversation.add_input_audio(len(pcm), self._pipeline_rate)
        return self._input_generation.stamp(
            InputAudioRawFrame(audio=pcm, sample_rate=self._pipeline_rate, num_channels=1), generation
        )

    async def _deserialize_item_create(self, message: dict[str, Any], echo_id: str | None) -> Frame | None:
        try:
            item = item_to_append(message)
        except RealtimeProtocolError as exc:
            await self._emit_event(exc.with_event_id(echo_id).to_event())
            return None

        item_type = item.get("type") or "message"
        if item_type == "function_call_output":
            return await self._deserialize_function_call_output(item, echo_id)

        try:
            history = parse_message_item(item, allow_audio=self._input_generation.model_transcribes_committed_audio)
        except RealtimeProtocolError as exc:
            await self._emit_event(exc.with_event_id(echo_id).to_event())
            return None

        if not self._conversation.assistant_has_responded:
            await self._emit_event(
                error_event(
                    "Client history is not accepted before the first assistant response",
                    code="item_rejected_pre_intro",
                    event_id=echo_id,
                    param="item",
                )
            )
            return None

        try:
            item_id = self._conversation.resolve_client_item_id(item.get("id"))
            content: str | list[dict[str, Any]]
            if isinstance(history.content, bytes):
                pcm = await create_file_resampler().resample(history.content, self._client_in_rate, self._pipeline_rate)
                if not pcm:
                    raise RealtimeProtocolError(
                        "Audio history must contain samples", "invalid_audio", "item.content[0].audio"
                    )
                wav = encode_base64_audio(pcm_to_wav(pcm, self._pipeline_rate))
                content = [{"type": "input_audio", "input_audio": {"data": wav, "format": "wav"}}]
            else:
                content = history.content
        except RealtimeProtocolError as exc:
            await self._emit_event(exc.with_event_id(echo_id).to_event())
            return None
        append = LLMMessagesAppendFrame(
            messages=[{"role": history.role, "content": content}],
            run_llm=False,
        )
        append.interruptible = False
        self._conversation.item_ids.add(item_id)
        await self._emit_event(
            server_event(
                SERVER_ITEM_CREATED,
                previous_item_id=None,
                item={"id": item_id, **history.wire_item()},
            )
        )
        return append

    async def _deserialize_function_call_output(self, item: dict[str, Any], echo_id: str | None) -> Frame | None:
        if self._client_tools is None:
            await self._emit_event(
                error_event(
                    "function_call_output requires client tools registered through session.tools",
                    code="unsupported_item",
                    event_id=echo_id,
                    param="item.type",
                )
            )
            return None
        try:
            call_id, output = function_call_output(item)
            item_id = self._conversation.resolve_client_item_id(item.get("id"))
            await self._client_tools.stage_output(call_id=call_id, output=output)
        except RealtimeProtocolError as exc:
            await self._emit_event(exc.with_event_id(echo_id).to_event())
            return None
        self._conversation.item_ids.add(item_id)
        await self._emit_event(
            server_event(
                SERVER_ITEM_CREATED,
                previous_item_id=None,
                item={
                    "id": item_id,
                    "object": "realtime.item",
                    "type": "function_call_output",
                    "status": "completed",
                    "call_id": call_id,
                    "output": output,
                },
            )
        )
        return None

    async def admit_tool_turn(
        self, speculative: bool, response_id: str | None = None, *, generation: int | None = None
    ) -> tuple[bool, str | None]:
        """Check native inference at model entry, after any request-time context copies."""
        if not await self._wait_output_reset(response_id):
            return False, None
        if generation is not None and generation != self._conversation.response_generation:
            return False, None
        try:
            if self._client_tools is None or self._client_tools.outputs_applied():
                if speculative or self._emit is None:
                    return True, None
                if response_id is not None:
                    return True, response_id
                response_id, created = await announce_response_created(self._conversation, self._emit)
                if not created:
                    return False, None
                active = await self._wait_output_reset(response_id)
                return active, response_id
            missing = self._client_tools.calls_missing_output()
            detail = (
                f"function_call_output is still missing for call_id {missing[0]}"
                if missing
                else "The previous client tool results have not reached the conversation"
            )
            raise RealtimeProtocolError(detail, "tool_output_pending", "type")
        except RealtimeProtocolError as exc:
            await self._emit_event(exc.to_event())
            if exc.error_type == "server_error" and self._on_protocol_failure is not None:
                await self._on_protocol_failure()
            return False, None

    async def _wait_output_reset(self, response_id: str | None) -> bool:
        """Wait at provider entry while the native sender is retiring old PCM."""
        while self._pending_output_resets:
            if response_id is not None and self._conversation.response_id != response_id:
                return False
            await self._output_ready.wait()
        return not self._output_closed and (
            response_id is None
            or self._conversation.response_id == response_id
            and self._conversation.response_status == "in_progress"
        )

    async def _client_tool_outputs_ready(self, echo_id: str | None) -> bool:
        """Admit ``response.create`` only once every client tool output is in the LLM context."""
        if self._client_tools is None:
            return True
        missing = self._client_tools.calls_missing_output()
        if missing:
            await self._emit_event(
                error_event(
                    f"function_call_output is still missing for call_id {missing[0]}",
                    code="tool_output_pending",
                    event_id=echo_id,
                    param="type",
                )
            )
            return False
        try:
            await self._client_tools.wait_outputs_applied(timeout=_CLIENT_TOOL_CONTEXT_TIMEOUT_SECS)
        except RealtimeProtocolError as exc:
            await self._emit_event(exc.with_event_id(echo_id).to_event())
            if exc.error_type == "server_error" and self._on_protocol_failure is not None:
                await self._on_protocol_failure()
            return False
        return True

    async def _serialize_output_audio(self, frame: OutputAudioRawFrame) -> None:
        generation = self._conversation.response_generation
        if not frame.audio or not self._can_emit_output(generation):
            return
        async with self._downlink_lock:
            if not self._can_emit_output(generation):
                return
            sample_rate = self._client_out_rate or DEFAULT_CLIENT_PCM_RATE
            try:
                pcm = await self._resampler.from_pipeline(
                    frame.audio,
                    sample_rate,
                    pipeline_rate=self._pipeline_rate,
                )
            except ValueError as exc:
                logger.warning(f"Realtime output resample failed: {exc}")
                return
        await self._emit_output_audio(pcm, generation, sample_rate)

    async def flush_output_audio(self, generation: int) -> None:
        """Emit the downlink resampler tail before this response completes."""
        async with self._downlink_lock:
            if not self._can_emit_output(generation):
                return
            sample_rate = self._client_out_rate or DEFAULT_CLIENT_PCM_RATE
            pcm = await self._resampler.flush_downlink()
        await self._emit_output_audio(pcm, generation, sample_rate)

    async def discard_output_audio(self, generation: int) -> None:
        """Drop the unfinished tail of the interrupted response."""
        async with self._downlink_lock:
            if self._conversation.is_active_generation(generation):
                await self._resampler.reset_downlink()

    async def _emit_output_audio(self, pcm: bytes, generation: int, sample_rate: int) -> None:
        if not pcm or self._emit is None or not self._can_emit_output(generation):
            return
        response_id, _created = await announce_response(self._conversation, self._emit, generation=generation)
        if not self._can_emit_output(generation):
            return
        await self._emit_event(
            server_event(
                SERVER_OUTPUT_AUDIO_DELTA,
                response_id=response_id,
                item_id=self._conversation.assistant_item_id,
                output_index=self._conversation.assistant_output_index,
                content_index=0,
                delta=encode_base64_audio(pcm),
                **{OUTPUT_PCM_RATE_FIELD: sample_rate},
            )
        )

    def _can_emit_output(self, generation: int) -> bool:
        return (
            not self._output_closed
            and not self._pending_output_resets
            and self._conversation.is_active_generation(generation)
        )

    async def _cancel_active_response(self, response_id: str) -> InterruptionFrame | None:
        """Reserve an output reset before settling the cancelled response on the wire.

        The interruption reaches the observer after wire settlement and must
        not cancel a later response.
        """
        frame = InterruptionFrame()
        self.reserve_output_reset(frame, response_id)
        finished = False
        try:
            finished = await self._emit_cancelled_response()
            if finished:
                self._conversation.mark_interruption_applied(frame.id)
                return frame
            return None
        finally:
            if not finished:
                self.finish_output_reset(frame)

    async def _emit_cancelled_response(self, *, status_if_active: str = "cancelled") -> bool:
        """Drain observer text before finishing so late synthesis events cannot revive the turn."""
        if self._emit is None:
            return False
        generation = self._conversation.response_generation
        response_id = self._conversation.response_id or ""
        await self.discard_output_audio(generation)
        if not self._conversation.is_active_generation(generation):
            return False
        buffered = self._on_response_cancel() if self._on_response_cancel is not None else ""
        if buffered and not self._conversation.assistant_transcript:
            self._conversation.append_assistant_transcript(buffered)
        telemetry = self._take_response_telemetry() if self._take_response_telemetry is not None else None
        finished = await finish_response(
            self._conversation,
            self._emit,
            status=status_if_active,
            telemetry=telemetry,
            settle_tool_announcements=self.settle_tool_announcements,
        )
        if finished and self._client_tools is not None:
            await self._client_tools.response_finished(response_id=response_id, status=status_if_active)
        return finished
