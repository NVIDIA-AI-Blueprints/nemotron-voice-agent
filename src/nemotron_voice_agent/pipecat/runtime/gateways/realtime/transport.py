# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Realtime transport factory (FastAPI WS + RealtimeFrameSerializer)."""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    ControlFrame,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.services.tts_service import TTSService
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from nemotron_voice_agent.core.realtime.events import (
    REASONING_EVENTS,
    SERVER_FUNCTION_CALL_ARGUMENTS_DONE,
    ConversationItemOrder,
    prefers_beta_dialect,
    reasoning_event,
    socket_events,
)
from nemotron_voice_agent.core.realtime.lifecycle import (
    ANNOUNCEMENT_WRITE_TIMEOUT,
    AnnouncementReceipts,
    is_audio_part_announcement,
    track_assistant_announcement,
)
from nemotron_voice_agent.core.realtime.tool_calls import client_tool_timeout_secs
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.client_tools import RealtimeClientTools
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.events import (
    BETA_EVENT_ALIASES,
    SERVER_OUTPUT_AUDIO_DELTA,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.history import RealtimeAssistantAggregator
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import (
    RealtimeInputClearFrame,
    bind_user_input,
    stale_input,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.llm import EmitReasoning, TurnAdmission
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.native_terminal import (
    DeferredRealtimeSpeech,
    SpeechAdmission,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.observer import RealtimeLifecycleObserver
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.serializer import (
    OUTPUT_PCM_RATE_FIELD,
    RealtimeFrameSerializer,
)
from nemotron_voice_agent.pipecat.runtime.utils import parse_env_int

if TYPE_CHECKING:
    from collections.abc import Callable

    from pipecat.processors.aggregators.llm_context import LLMContext

    from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import RealtimeInputGeneration

_MAX_SYNTHESIS_OWNERS = 512


@dataclass
class _OutputResetFrame(ControlFrame):
    """Marks that the native audio sender has passed an interrupted response."""

    interruption: InterruptionFrame


def create_realtime_transport(
    websocket: WebSocket,
    *,
    session_view: dict[str, Any] | None = None,
    runtime_config: dict[str, Any] | None = None,
) -> FastAPIWebsocketTransport:
    """Build a FastAPI WebSocket transport that speaks Realtime JSON."""
    serializer = RealtimeFrameSerializer(
        session_view=session_view,
        runtime_config=runtime_config,
    )
    emit_lock = asyncio.Lock()
    item_order = ConversationItemOrder()
    tool_announcements: dict[str, dict[tuple[str, str], str | None]] = {}
    socket_failed = False
    beta_event_names = prefers_beta_dialect(websocket.headers)
    response_events = REASONING_EVENTS | {SERVER_OUTPUT_AUDIO_DELTA, BETA_EVENT_ALIASES[SERVER_OUTPUT_AUDIO_DELTA]}

    async def _emit(event: dict[str, Any]) -> None:
        event_type = event.get("type")
        sample_rate = None
        tool_response_id = None
        if OUTPUT_PCM_RATE_FIELD in event or REALTIME_RESPONSE_OWNER in event:
            event = dict(event)
            sample_rate = event.pop(OUTPUT_PCM_RATE_FIELD, None)
            tool_response_id = event.pop(REALTIME_RESPONSE_OWNER, None)
        events = socket_events(event, beta=beta_event_names)
        if not events:
            return
        audio_part = is_audio_part_announcement(event)
        try:
            async with emit_lock:
                if socket_failed:
                    return
                if tool_response_id is not None and (
                    serializer.conversation.response_status != "in_progress"
                    or serializer.conversation.response_id != tool_response_id
                ):
                    return
                if event_type in response_events and (
                    serializer.resetting_response is not None
                    or serializer.conversation.response_status != "in_progress"
                    or event.get("response_id") != serializer.conversation.response_id
                ):
                    return
                if (
                    tool_response_id is not None
                    and event_type == SERVER_FUNCTION_CALL_ARGUMENTS_DONE
                    and client_tools is not None
                    and not client_tools.call_emitted(
                        call_id=event["call_id"], name=event["name"], response_id=tool_response_id
                    )
                ):
                    return
                write = (
                    serializer.conversation.track_audio_write(event["item_id"], event["delta"], sample_rate)
                    if sample_rate is not None
                    else track_assistant_announcement(serializer.conversation, event)
                )
                deadline = (
                    asyncio.timeout(ANNOUNCEMENT_WRITE_TIMEOUT)
                    if tool_response_id is not None or audio_part
                    else contextlib.nullcontext()
                )
                with write:
                    async with deadline:
                        for packet in events:
                            with item_order.sending(packet) as payload:
                                await websocket.send_text(json.dumps(payload, default=str))
                if socket_failed:
                    return
                if tool_response_id is not None:
                    item_id = event.get("item_id") or event.get("item", {}).get("id")
                    if item_id:
                        receipts = tool_announcements.setdefault(tool_response_id, {})
                        receipts[(item_id, event_type)] = event.get("delta")
                if event_type == SERVER_FUNCTION_CALL_ARGUMENTS_DONE and client_tools is not None:
                    client_tools.call_delivery_confirmed(event["call_id"])
        except (RuntimeError, WebSocketDisconnect, TimeoutError) as exc:
            if tool_response_id is not None or (audio_part and isinstance(exc, TimeoutError)):
                await _close_after_announcement_write_failure()
            elif isinstance(exc, TimeoutError):
                raise
            logger.debug(f"Realtime emit skipped; websocket closed: {exc}")

    async def _settle_tool_announcements(response_id: str) -> AnnouncementReceipts | None:
        """Collect the retired response's successful tool sends under the writer lock."""
        try:
            async with asyncio.timeout(ANNOUNCEMENT_WRITE_TIMEOUT), emit_lock:
                if socket_failed:
                    return None
                return tool_announcements.pop(response_id, {})
        except TimeoutError:
            await _close_after_announcement_write_failure()
            return None

    async def _close_after_announcement_write_failure() -> None:
        """Close when an in-flight announcement cannot be confirmed."""
        nonlocal socket_failed
        if socket_failed:
            return
        socket_failed = True
        tool_announcements.clear()
        serializer.close_output()
        if client_tools is not None:
            client_tools.shutdown()
        with contextlib.suppress(RuntimeError, WebSocketDisconnect, TimeoutError):
            async with asyncio.timeout(ANNOUNCEMENT_WRITE_TIMEOUT):
                await websocket.close(code=1011, reason="Realtime announcement delivery is unavailable")

    async def _close_after_protocol_failure() -> None:
        with contextlib.suppress(RuntimeError, WebSocketDisconnect):
            await websocket.close(code=1011, reason="Realtime tool context is unavailable")

    serializer.set_emit(_emit)
    serializer.settle_tool_announcements = _settle_tool_announcements
    serializer.set_on_protocol_failure(_close_after_protocol_failure)

    tools = (session_view or {}).get("tools")
    client_tools = (
        RealtimeClientTools(
            tools,
            scope_id=str((session_view or {}).get("id") or id(websocket)),
            output_timeout_secs=client_tool_timeout_secs(),
            conversation=serializer.conversation,
        )
        if isinstance(tools, list) and tools
        else None
    )
    serializer.set_client_tools(client_tools)

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_enabled=True,
            audio_out_sample_rate=16000,
            audio_out_10ms_chunks=parse_env_int("AUDIO_OUT_10MS_CHUNKS", 10),
            add_wav_header=False,
            serializer=serializer,
        ),
    )
    transport._realtime_serializer = serializer  # type: ignore[attr-defined]
    transport._realtime_client_tools = client_tools  # type: ignore[attr-defined]

    @transport.input().event_handler("on_before_push_frame")
    async def _clear_queued_audio(input_transport, frame) -> None:
        if isinstance(frame, RealtimeInputClearFrame) and not stale_input(frame):
            await input_transport._cancel_audio_task()
            input_transport._create_audio_task()

    @transport.event_handler("on_client_disconnected")
    async def _shutdown_realtime_on_disconnect(_transport, _client) -> None:  # noqa: ARG001
        shutdown_realtime_transport(transport)

    return transport


def _bind_output(transport: Any, serializer: RealtimeFrameSerializer) -> None:
    output = transport.output()

    @output.event_handler("on_before_process_frame")
    async def _discard_retired_audio(_output_transport, frame) -> None:
        if (
            isinstance(frame, OutputAudioRawFrame)
            and (owner := frame.metadata.get(REALTIME_RESPONSE_OWNER)) is not None
        ):
            state = serializer.conversation
            if owner != state.response_id or state.response_status != "in_progress":
                frame.audio = b""
                frame.num_frames = 0

    @output.event_handler("on_before_push_frame")
    async def _track_output_owner(_output_transport, frame) -> None:
        if isinstance(frame, _OutputResetFrame):
            serializer.finish_output_reset(frame.interruption)
        elif isinstance(frame, BotStartedSpeakingFrame):
            state = serializer.conversation
            owner = serializer.resetting_response
            if owner is None and state.response_status == "in_progress":
                owner = state.response_id
            if owner is not None:
                frame.metadata.setdefault(REALTIME_RESPONSE_OWNER, owner)

    @output.event_handler("on_after_process_frame")
    async def _queue_output_reset(output_transport, frame) -> None:
        if isinstance(frame, InterruptionFrame) and (
            serializer.has_output_reset(frame.id) or serializer.conversation.response_status == "in_progress"
        ):
            marker = _OutputResetFrame(frame)
            marker.interruptible = False
            marker.transport_destination = frame.transport_destination
            await output_transport._handle_frame(marker)


def realtime_lifecycle_observer(transport: Any) -> BaseObserver | None:
    """Return a Realtime lifecycle observer when ``transport`` is Realtime-backed."""
    existing = getattr(transport, "_realtime_observer", None)
    if isinstance(existing, RealtimeLifecycleObserver):
        return existing
    serializer = getattr(transport, "_realtime_serializer", None)
    if not isinstance(serializer, RealtimeFrameSerializer) or serializer.emit is None:
        return None
    _bind_output(transport, serializer)

    def reserve_output_reset(data: FramePushed, frame: InterruptionFrame, response_id: str) -> None:
        """Reserve only on a downstream path to this session's native output."""
        output = transport.output()
        processor = data.source
        while processor is not None and processor is not output:
            processor = processor.next
        if processor is output:
            serializer.reserve_output_reset(frame, response_id)

    observer = RealtimeLifecycleObserver(
        emit=serializer.emit,
        conversation=serializer.conversation,
        input_generation=serializer.input_generation,
        client_tools=realtime_client_tools(transport),
        flush_output_audio=serializer.flush_output_audio,
        discard_output_audio=serializer.discard_output_audio,
        settle_tool_announcements=serializer.settle_tool_announcements,
        reserve_output_reset=reserve_output_reset,
    )
    serializer.set_on_response_cancel(observer.on_response_cancelled)
    serializer.set_on_input_clear(observer.on_input_cleared)
    serializer.set_response_telemetry_provider(observer.take_response_telemetry)
    transport._realtime_observer = observer  # type: ignore[attr-defined]
    return observer


def realtime_client_tools(transport: Any) -> RealtimeClientTools | None:
    """Return the session's client tools when the client registered any."""
    client_tools = getattr(transport, "_realtime_client_tools", None)
    return client_tools if isinstance(client_tools, RealtimeClientTools) else None


def bind_realtime_synthesis(transport: Any, tts: TTSService) -> None:
    """Carry an admitted response into the native synthesis context before output is queued.

    Pipecat can reuse the active synthesis context while it still plays an older turn.
    The context keeps its original response ID while that audio is still playing.
    """
    if not isinstance(tts, TTSService) or not isinstance(
        getattr(transport, "_realtime_serializer", None), RealtimeFrameSerializer
    ):
        return

    owners: dict[str, str] = {}

    def remember_synthesis_owner(service: TTSService, frame: LLMFullResponseStartFrame | LLMTextFrame) -> None:
        owner = frame.metadata.get(REALTIME_RESPONSE_OWNER)
        context_id = service._turn_context_id
        if not owner or not context_id:
            return
        if context_id not in owners and len(owners) == _MAX_SYNTHESIS_OWNERS:
            del owners[next(iter(owners))]
        owners.setdefault(context_id, owner)

    @tts.event_handler("on_after_process_frame")
    async def _remember_synthesis_start(service, frame) -> None:
        if isinstance(frame, LLMFullResponseStartFrame) and not frame.skip_tts:
            remember_synthesis_owner(service, frame)

    @tts.event_handler("on_before_process_frame")
    async def _remember_deferred_speech(service, frame) -> None:
        if isinstance(frame, LLMTextFrame) and not frame.skip_tts:
            remember_synthesis_owner(service, frame)

    @tts.event_handler("on_before_push_frame")
    async def _stamp_synthesis_owner(_service, frame) -> None:
        if isinstance(frame, (TTSStartedFrame, TTSTextFrame, TTSAudioRawFrame, TTSStoppedFrame)) and (
            owner := owners.get(frame.context_id)
        ):
            frame.metadata.setdefault(REALTIME_RESPONSE_OWNER, owner)


def realtime_input_generation(transport: Any) -> RealtimeInputGeneration | None:
    """Return the input generation shared by the Realtime transport and its processors."""
    serializer = getattr(transport, "_realtime_serializer", None)
    return serializer.input_generation if isinstance(serializer, RealtimeFrameSerializer) else None


def realtime_welcome_mute(transport: Any) -> Callable[[], bool] | None:
    """Return the Realtime mute predicate for the initial assistant response."""
    serializer = getattr(transport, "_realtime_serializer", None)
    if isinstance(serializer, RealtimeFrameSerializer):
        return lambda: not serializer.conversation.assistant_has_responded
    return None


def open_realtime_client_text(transport: Any) -> None:
    """Open the Realtime client input gate when there is no welcome response."""
    serializer = getattr(transport, "_realtime_serializer", None)
    if isinstance(serializer, RealtimeFrameSerializer):
        serializer.conversation.open_client_text()


def bind_realtime_user_input(
    transport: Any,
    user_aggregator: LLMUserAggregator,
    *,
    streaming_asr: bool,
    model_transcribes_committed_audio: bool = False,
) -> None:
    """Connect the cascade user aggregator to its Realtime audio input boundary."""
    clock = realtime_input_generation(transport)
    if clock is not None:
        clock.model_transcribes_committed_audio = model_transcribes_committed_audio
        bind_user_input(user_aggregator, clock, streaming_asr=streaming_asr)


def realtime_assistant_aggregator(
    transport: Any, context: LLMContext, *, playback_history: bool = True
) -> RealtimeAssistantAggregator | None:
    """Preserve Realtime tool ownership and opt eligible cascades into playback edits."""
    serializer = getattr(transport, "_realtime_serializer", None)
    if not isinstance(serializer, RealtimeFrameSerializer):
        return None
    aggregator = RealtimeAssistantAggregator(context, serializer.conversation, playback_history=playback_history)
    if playback_history:
        serializer.set_assistant_history(aggregator)
    return aggregator


def realtime_tool_turn_gate(transport: Any) -> TurnAdmission | None:
    """Return provider-entry handling for the Pipecat Realtime transport."""
    serializer = getattr(transport, "_realtime_serializer", None)
    return serializer.admit_tool_turn if isinstance(serializer, RealtimeFrameSerializer) else None


def realtime_reasoning_sink(transport: Any) -> EmitReasoning | None:
    """Return a response-owned summary emitter when the client opted in."""
    serializer = getattr(transport, "_realtime_serializer", None)
    if not isinstance(serializer, RealtimeFrameSerializer) or not serializer.reasoning_events_enabled:
        return None
    emit = serializer.emit
    if emit is None:
        return None

    async def emit_summary(response_id: str, reasoning_id: str, delta: str | None) -> None:
        await emit(reasoning_event(response_id, reasoning_id, delta))

    return emit_summary


def realtime_deferred_speech(transport: Any) -> DeferredRealtimeSpeech | None:
    """Bind a model turn before speech without opening a response for a silent run."""
    serializer = getattr(transport, "_realtime_serializer", None)
    if not isinstance(serializer, RealtimeFrameSerializer):
        return None

    def defer(response_id: str | None) -> SpeechAdmission:
        generation = serializer.conversation.response_generation

        async def admit() -> tuple[bool, str | None]:
            return await serializer.admit_tool_turn(False, response_id, generation=generation)

        return admit

    return DeferredRealtimeSpeech(defer)


def shutdown_realtime_transport(transport: Any) -> None:
    """Cancel deferred Realtime observer work on session teardown."""
    serializer = getattr(transport, "_realtime_serializer", None)
    if isinstance(serializer, RealtimeFrameSerializer):
        serializer.close_output()
    observer = getattr(transport, "_realtime_observer", None)
    if isinstance(observer, RealtimeLifecycleObserver):
        observer.shutdown()
    client_tools = realtime_client_tools(transport)
    if client_tools is not None:
        client_tools.shutdown()
