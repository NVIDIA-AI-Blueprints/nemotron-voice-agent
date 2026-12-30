# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Realtime WebSocket session driven by a runtime adapter."""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import uuid
from collections.abc import Awaitable, Callable
from contextlib import nullcontext, suppress
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from loguru import logger

from nemotron_voice_agent.core.realtime.adapter import RealtimeAdapter, ResponseRequest
from nemotron_voice_agent.core.realtime.commands import (
    MAX_AUDIO_BYTES,
    audio_truncate,
    decode_pcm_audio,
    function_call_output,
    item_to_append,
    parse_message_item,
    response_cancel_id,
    validate_response_create,
)
from nemotron_voice_agent.core.realtime.conversation import ConversationState
from nemotron_voice_agent.core.realtime.events import (
    BETA_EVENT_ALIASES,
    REASONING_EVENTS,
    SERVER_ERROR,
    SERVER_FUNCTION_CALL_ARGUMENTS_DONE,
    ConversationItemOrder,
    emit_with_aliases,
    prefers_beta_dialect,
    reasoning_event,
    server_event,
    socket_events,
)
from nemotron_voice_agent.core.realtime.lifecycle import (
    ANNOUNCEMENT_WRITE_TIMEOUT as _ANNOUNCEMENT_WRITE_TIMEOUT,
)
from nemotron_voice_agent.core.realtime.lifecycle import (
    announce_function_call,
    announce_response,
    announce_response_created,
    emit_finish_from_snapshot,
    finish_response,
    is_audio_part_announcement,
    track_assistant_announcement,
)
from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError, parse_client_event
from nemotron_voice_agent.core.realtime.provider_stream import ProviderFailure
from nemotron_voice_agent.core.realtime.response_outcome import (
    empty_model_output_details,
    failed_model_output_details,
    incomplete_model_output_details,
    provider_error_details,
)
from nemotron_voice_agent.core.realtime.settings import DEFAULT_REALTIME_MODEL, REASONING_EVENTS_PARAM, RealtimeSettings
from nemotron_voice_agent.core.realtime.tool_calls import ClientToolCalls
from nemotron_voice_agent.core.realtime.websocket import receive_client_message

_MAX_EVENT_BYTES = 4 * 1024 * 1024
_MAX_PENDING_EVENTS = 32
_SESSION_UPDATE_TIMEOUT = 60
_MAX_REJECTED_UPDATES = 32
_RESPONSE_DELTA_EVENTS = REASONING_EVENTS | {
    "response.output_audio.delta",
    "response.output_audio_transcript.delta",
    "response.output_text.delta",
}
_AUDIO_CLOCK_RATE = 48000


def realtime_socket_dialect(websocket: WebSocket) -> tuple[str | None, bool]:
    """Negotiate the public protocol token without reflecting credentials."""
    offered = (token.strip() for token in websocket.headers.get("sec-websocket-protocol", "").split(","))
    tokens = {token for token in offered if token}
    subprotocol = "realtime" if "realtime" in tokens else None
    return subprotocol, prefers_beta_dialect(websocket.headers)


class _Output:
    """Apply output deltas to one generation and its model context."""

    def __init__(self, session: _Session, generation: int, response_id: str, item_id: str, modality: str) -> None:
        self.session = session
        self.generation = generation
        self.response_id = response_id
        self.item_id = item_id
        self.modality = modality
        self.assistant: dict[str, Any] = {"role": "assistant", "content": None}
        self.tool_ids: set[str] = set()
        self.reserved_tool_ids: set[str] = set()
        self.announcements: dict[tuple[str, str], str | None] = {}
        self.announcement_write: tuple[dict[str, Any], asyncio.Task[None]] | None = None
        self.finish_reason: str | None = None
        self.speech_delivery_failed = False

    def provider_finished(self, reason: str) -> None:
        """Save the native provider's stop reason for the terminal wire event."""
        self.finish_reason = reason

    def speech_failed(self) -> None:
        """Flag text that cannot be aligned with successfully sent speech."""
        self.speech_delivery_failed = True

    async def text(self, delta: str) -> None:
        """Emit a text delta or a transcript for the current response."""
        if not delta or not self.session.state.is_active_generation(self.generation):
            return
        await self._announce()
        if not self.session.state.is_active_generation(self.generation):
            return
        self.session.state.append_assistant_transcript(delta)
        self.assistant["content"] = (self.assistant["content"] or "") + delta
        kind = "response.output_text.delta" if self.modality == "text" else "response.output_audio_transcript.delta"
        await self._emit_delta(kind, delta)

    async def audio(self, pcm: bytes) -> None:
        """Emit audio for the current generation."""
        if not pcm or self.modality == "text" or not self.session.state.is_active_generation(self.generation):
            return
        await self._announce()
        if self.session.state.is_active_generation(self.generation):
            await self._emit_delta("response.output_audio.delta", base64.b64encode(pcm).decode("ascii"))

    async def reasoning_summary(self, reasoning_id: str, delta: str | None) -> None:
        """Send a summary independently of media and model context."""
        if self.session.settings.reasoning_events:
            await self.session.emit(reasoning_event(self.response_id, reasoning_id, delta))

    async def function_call(self, call_id: str, name: str, arguments: str) -> None:
        """Publish a registered function and retain its owning response in context."""
        if not self.session.state.is_active_generation(self.generation) or call_id in self.reserved_tool_ids:
            return
        if self.session.settings.tool_choice == "none":
            raise ProviderFailure("provider_tool_policy_violation", "The model requested a disabled tool.")
        if self.session.settings.parallel_tool_calls is False and self.reserved_tool_ids:
            raise ProviderFailure(
                "provider_tool_policy_violation", "The model requested multiple tools in a serial round."
            )
        if name not in self.session.tool_names or not call_id:
            raise RealtimeProtocolError("Model requested an unavailable function", "invalid_tool_call")
        self.session.tools.reserve_call(call_id, name, self.response_id)
        self.reserved_tool_ids.add(call_id)
        await announce_function_call(
            self.session.state,
            self._emit_announcement,
            call_id=call_id,
            name=name,
            arguments=arguments,
            response_id=self.response_id,
        )

    async def _emit_announcement(self, event: dict[str, Any]) -> None:
        task = asyncio.create_task(self.session.emit(event, announcement=self))
        self.announcement_write = (event, task)
        await asyncio.shield(task)
        self.announcement_write = None

    def announcement_sent(self, event: dict[str, Any]) -> None:
        """Record successful control egress and attach a delivered tool to the response."""
        item_id = event.get("item_id") or event.get("item", {}).get("id")
        if item_id:
            self.announcements[(item_id, event["type"])] = event.get("delta")
        if event["type"] != SERVER_FUNCTION_CALL_ARGUMENTS_DONE or event["call_id"] in self.tool_ids:
            return
        call_id, name = event["call_id"], event["name"]
        self.session.tools.call_delivery_confirmed(call_id)
        self.tool_ids.add(call_id)
        self.assistant.setdefault("tool_calls", []).append(
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": event["arguments"]}}
        )
        task = asyncio.create_task(self.session.apply_tool_output(self.assistant, call_id, name))
        self.session.tool_tasks.add(task)
        task.add_done_callback(self.session.tool_tasks.discard)

    def confirm_tool_delivery(self, call_id: str) -> None:
        """Treat an accepted output as evidence that the matching arguments reached the client."""
        if self.announcement_write is not None:
            event, task = self.announcement_write
            if event["type"] == SERVER_FUNCTION_CALL_ARGUMENTS_DONE and event["call_id"] == call_id:
                self.announcement_sent(event)
                if not self.session.state.is_active_generation(self.generation):
                    task.cancel()

    async def settle_announcement(self) -> bool:
        """Wait for a started announcement to resolve before publishing final metadata."""
        if self.announcement_write is None:
            return True
        event, task = self.announcement_write
        if event["type"] == SERVER_FUNCTION_CALL_ARGUMENTS_DONE and event["call_id"] in self.tool_ids:
            task.cancel()
        done, _ = await asyncio.wait({task}, timeout=_ANNOUNCEMENT_WRITE_TIMEOUT)
        if not done:
            return False
        self.announcement_write = None
        if not task.cancelled() and task.exception() is None:
            return True
        return event["type"] == SERVER_FUNCTION_CALL_ARGUMENTS_DONE and event["call_id"] in self.tool_ids

    def discard_unpublished_tools(self) -> None:
        """Release calls that could not be matched to a delivered publication."""
        for call_id in self.reserved_tool_ids - self.tool_ids:
            self.session.tools.discard_unpublished_call(call_id)

    async def _announce(self) -> None:
        await announce_response(
            self.session.state, self._emit_announcement, modality=self.modality, generation=self.generation
        )

    async def _emit_delta(self, kind: str, delta: str) -> None:
        state = self.session.state
        await emit_with_aliases(
            self.session.emit,
            server_event(
                kind,
                response_id=self.response_id,
                item_id=state.assistant_item_id,
                output_index=state.assistant_output_index,
                content_index=0,
                delta=delta,
            ),
        )


class _Session:
    """Own protocol state and ordering independently of model and media APIs."""

    def __init__(
        self,
        socket: WebSocket,
        adapter_factory: Callable[[], RealtimeAdapter],
        *,
        beta: bool,
        tool_timeout_secs: float,
    ) -> None:
        self.socket = socket
        self.beta = beta
        self.adapter_factory = adapter_factory
        self.adapter: RealtimeAdapter | None = None
        self.id = f"sess_{uuid.uuid4().hex}"
        self.settings = RealtimeSettings()
        self.state = ConversationState()
        self.tools = ClientToolCalls(output_timeout_secs=tool_timeout_secs)
        self.tool_names: set[str] = set()
        self.messages: list[dict[str, Any]] = []
        self.assistant_history: dict[str, dict[str, Any]] = {}
        self.tool_tasks: set[asyncio.Task[None]] = set()
        self.response_task: asyncio.Task[None] | None = None
        self.output: _Output | None = None
        self.write_lock = asyncio.Lock()
        self._item_order = ConversationItemOrder()
        self.turn_lock = asyncio.Lock()
        self.buffered_audio = 0
        self.socket_failed = False
        self._terminal_finished = asyncio.Event()

    async def emit(self, event: dict[str, Any], *, announcement: _Output | None = None) -> None:
        """Serialize packets in order and drop audio queued for an invalidated response."""
        packets = socket_events(event, beta=self.beta)
        if not packets:
            return
        event_type = event["type"]
        async with self.write_lock:
            if self.socket_failed and event_type != SERVER_ERROR:
                return
            if announcement is not None and not self.state.is_active_generation(announcement.generation):
                return
            canonical = next((key for key, alias in BETA_EVENT_ALIASES.items() if event_type == alias), event_type)
            if canonical in _RESPONSE_DELTA_EVENTS and (
                self.state.response_status != "in_progress" or event.get("response_id") != self.state.response_id
            ):
                return
            if announcement is not None and event_type == SERVER_FUNCTION_CALL_ARGUMENTS_DONE:
                self.tools.call_emitted(
                    call_id=event["call_id"], name=event["name"], response_id=announcement.response_id
                )
            audio_write = (
                self.state.track_audio_write(event["item_id"], event["delta"], self.settings.output_rate)
                if canonical == "response.output_audio.delta"
                else track_assistant_announcement(self.state, event)
            )
            deadline = (
                asyncio.timeout(_ANNOUNCEMENT_WRITE_TIMEOUT) if is_audio_part_announcement(event) else nullcontext()
            )
            with audio_write:
                async with deadline:
                    for packet in packets:
                        with self._item_order.sending(packet) as payload:
                            await self.socket.send_text(json.dumps(payload, ensure_ascii=True))
            if announcement is not None:
                announcement.announcement_sent(event)

    def public(self) -> dict[str, Any]:
        """Return the negotiated session snapshot."""
        config = self.settings
        audio = config.public_audio()
        public = {
            "id": self.id,
            "object": "realtime.session",
            "type": "realtime",
            "model": DEFAULT_REALTIME_MODEL,
            "instructions": config.instructions,
            "audio": audio,
            "output_modalities": [config.modality],
            "tools": config.tools,
            "tool_choice": config.tool_choice,
            "max_output_tokens": config.max_output_tokens or "inf",
        }
        if config.temperature is not None:
            public["temperature"] = config.temperature
        if config.reasoning_events:
            public["nvidia"] = {"reasoning_events": True}
        if config.parallel_tool_calls is not None:
            public["parallel_tool_calls"] = config.parallel_tool_calls
        if self.beta:
            public.update(
                modalities=["audio", "text"] if config.modality == "audio" else ["text"],
                max_response_output_tokens=public["max_output_tokens"],
                input_audio_format="pcm16",
                output_audio_format="pcm16",
                input_audio_transcription=audio["input"]["transcription"],
                turn_detection=audio["input"]["turn_detection"],
                voice=config.voice or None,
            )
        return public

    async def dispatch(self, message: dict[str, Any]) -> None:
        """Run a validated event against this session."""
        kind = message["type"]
        if kind == "session.update":
            await self._update(message.get("session"))
            return
        adapter = self.adapter
        if adapter is None:
            raise RealtimeProtocolError("Send session.update before starting a turn", "unsupported_event", "type")
        if kind == "conversation.item.create":
            await self._create_item(item_to_append(message))
        elif kind == "response.create":
            validate_response_create(message)
            await self._create_response()
        elif kind == "response.cancel":
            await self._cancel(response_cancel_id(message))
        elif kind == "conversation.item.truncate":
            await self._truncate(message)
        elif kind == "input_audio_buffer.append":
            pcm = decode_pcm_audio(message.get("audio"))
            if not self.settings.server_vad and self.buffered_audio + len(pcm) > MAX_AUDIO_BYTES:
                raise RealtimeProtocolError("Input audio buffer is full", "input_buffer_overflow", "audio")
            self.buffered_audio += len(pcm)
            rate_factor = _AUDIO_CLOCK_RATE // self.settings.input_rate
            self.state.add_input_audio(len(pcm) * rate_factor, _AUDIO_CLOCK_RATE)
            await adapter.feed_audio(pcm)
        elif kind == "input_audio_buffer.clear":
            await adapter.clear_audio()
            self.buffered_audio = 0
            self.state.clear_user_item()
            await self.emit(server_event("input_audio_buffer.cleared"))
        elif kind == "input_audio_buffer.commit":
            if self.settings.server_vad:
                raise RealtimeProtocolError(
                    "Disable server VAD to commit audio manually", "unsupported_audio_commit", "type"
                )
            if self.buffered_audio == 0:
                raise RealtimeProtocolError("Input audio buffer is empty", "input_audio_buffer_commit_empty")
            transcript = await adapter.commit_audio()
            await self._publish_audio_item(transcript)
        else:
            raise RealtimeProtocolError(f"Unsupported event {kind}", "unsupported_event", "type")

    async def _update(self, patch: object) -> None:
        if not isinstance(patch, dict):
            raise RealtimeProtocolError("session.update requires a session object", "invalid_session", "session")
        async with self.turn_lock:
            candidate = self.settings.updated(patch)
            if self.adapter is None:
                adapter = self.adapter_factory()
                try:
                    async with asyncio.timeout(30):
                        await adapter.start(candidate, self)
                except (Exception, asyncio.CancelledError) as exc:
                    try:
                        await adapter.close()
                    except Exception as cleanup_error:
                        logger.warning("Realtime startup cleanup failed ({})", type(cleanup_error).__name__)
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    raise RealtimeProtocolError("Realtime services are not ready", "services_not_ready") from exc
                self.adapter = adapter
            elif candidate != self.settings:
                if candidate.reasoning_events != self.settings.reasoning_events:
                    raise RealtimeProtocolError(
                        "Reconnect to change reasoning events",
                        "unsupported_live_session_update",
                        REASONING_EVENTS_PARAM,
                    )
                if self.state.response_status == "in_progress":
                    raise RealtimeProtocolError(
                        "Wait for the current response before updating the session", "invalid_session"
                    )
                if candidate.tools != self.settings.tools:
                    raise RealtimeProtocolError(
                        "Reconnect to change session tools", "unsupported_live_session_update", "session.tools"
                    )
                await self.adapter.update(candidate)
                if candidate.input_rate != self.settings.input_rate or candidate.server_vad != self.settings.server_vad:
                    self.buffered_audio = 0
                    self.state.clear_user_item()
            self.settings = candidate
            self.tool_names = {tool["name"] for tool in candidate.tools}
            await self.emit(server_event("session.updated", session=self.public()))

    async def _create_item(self, item: dict[str, Any]) -> None:
        item_id = self.state.resolve_client_item_id(item.get("id"))
        if item.get("type") == "function_call_output":
            call_id, output = function_call_output(item)
            self.tools.stage_output(call_id=call_id, output=output)
            if self.output is not None:
                self.output.confirm_tool_delivery(call_id)
            wire = {"type": "function_call_output", "call_id": call_id, "output": output}
        else:
            message = parse_message_item(item)
            self.messages.append({"role": message.role, "content": message.content})
            wire = message.wire_item()
        self.state.item_ids.add(item_id)
        await self._publish_item(item_id, wire)

    async def _publish_item(self, item_id: str, wire: dict[str, Any]) -> None:
        await self.emit(
            server_event(
                "conversation.item.created",
                previous_item_id=None,
                item={"id": item_id, "object": "realtime.item", "status": "completed", **wire},
            )
        )

    async def _create_response(self, *, automatic: bool = False) -> None:
        async with self.turn_lock:
            if automatic and not (self.settings.server_vad and self.settings.auto_response):
                return
            if self.state.response_status == "in_progress":
                raise RealtimeProtocolError(
                    "A response is already in progress", "conversation_already_has_active_response"
                )
            if self.response_task is not None and not self.response_task.done():
                await self.response_task
            missing = self.tools.calls_missing_output()
            if missing:
                raise RealtimeProtocolError(f"Tool output is missing for {missing[0]}", "tool_output_pending")
            await self.tools.wait_outputs_applied(timeout=5)
            settings = self.settings
            messages = copy.deepcopy(self.messages)
            if settings.instructions:
                messages.insert(0, {"role": "system", "content": settings.instructions})
            request = ResponseRequest(
                messages=messages,
                tools=settings.tools,
                tool_choice=settings.tool_choice,
                modality=settings.modality,
                temperature=settings.temperature,
                max_output_tokens=settings.max_output_tokens,
                parallel_tool_calls=settings.parallel_tool_calls,
                reasoning_events=settings.reasoning_events,
            )
            response_id, _ = await announce_response_created(self.state, self.emit)
            item_id = self.state.response_items[response_id]
            output = _Output(self, self.state.response_generation, response_id, item_id, settings.modality)
            self.output = output
            self.assistant_history[item_id] = output.assistant
            self.messages.append(output.assistant)
            self.response_task = asyncio.create_task(self._generate(request, output))

    async def _generate(self, request: ResponseRequest, output: _Output) -> None:
        status = "completed"
        status_details = None
        try:
            assert self.adapter is not None
            await self.adapter.generate(request, output)
        except asyncio.CancelledError:
            return
        except ProviderFailure as exc:
            status = "failed"
            status_details = failed_model_output_details(exc.code, str(exc))
        except Exception as exc:
            logger.warning("Realtime provider response failed ({})", type(exc).__name__)
            status = "failed"
            status_details = provider_error_details()
        if not self.state.is_active_generation(output.generation):
            return
        if not await output.settle_announcement():
            await self._abort_announcement_write(output)
            return
        output.discard_unpublished_tools()
        if status == "completed":
            if output.finish_reason in ("length", "content_filter"):
                status = "incomplete"
                status_details = incomplete_model_output_details(output.finish_reason)
            elif not (
                (output.assistant["content"] or "").strip()
                or output.tool_ids
                or self.state.assistant_items[output.item_id].audio_ticks
            ):
                status = "failed"
                status_details = empty_model_output_details()
        if (
            status == "failed"
            and output.modality == "audio"
            and (output.speech_delivery_failed or not self.state.assistant_items[output.item_id].audio_ticks)
        ):
            output.assistant["content"] = None
        self._remove_empty_output(output)
        try:
            await finish_response(
                self.state,
                self.emit,
                status=status,
                modality=output.modality,
                status_details=status_details,
                announcements=output.announcements,
            )
        except (RuntimeError, WebSocketDisconnect):
            logger.debug("Realtime socket closed while delivering response.done")
        finally:
            self.tools.response_finished(response_id=output.response_id, status=status)

    def _remove_empty_output(self, output: _Output) -> None:
        if output.assistant["content"] is None and not output.tool_ids:
            self.messages[:] = [item for item in self.messages if item is not output.assistant]

    async def apply_tool_output(self, assistant: dict[str, Any], call_id: str, name: str) -> None:
        """Put the matching tool result beside its own assistant call in model context."""
        result = await self.tools.wait_for_result(call_id=call_id, name=name)
        for index, message in enumerate(self.messages):
            if message is assistant:
                after = index + 1
                paired_ids = {call["id"] for call in assistant["tool_calls"]}
                while after < len(self.messages) and self.messages[after].get("tool_call_id") in paired_ids:
                    after += 1
                self.messages.insert(after, {"role": "tool", "tool_call_id": call_id, "content": result})
                self.tools.mark_result_applied(call_id)
                return
        self.tools.mark_result_applied(call_id, applied=False)

    async def _cancel(
        self, response_id: str | None = None, *, idle_ok: bool = False, before_done: dict[str, Any] | None = None
    ) -> None:
        async with self.turn_lock:
            output = self.output
            if output is None or not self.state.is_active_generation(output.generation):
                if before_done is not None:
                    await self.emit(before_done)
                if idle_ok:
                    return
                raise RealtimeProtocolError("No response is active", "response_cancel_not_active")
            if response_id is not None and response_id != output.response_id:
                raise RealtimeProtocolError(
                    "Response ID does not match the active response", "invalid_value", "response_id"
                )
            await self._cancel_active(output, before_done=before_done)

    async def _cancel_active(self, output: _Output, *, before_done: dict[str, Any] | None = None) -> None:
        snap = self.state.complete_response("cancelled")
        assert snap is not None
        task = self.response_task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert self.adapter is not None
        try:
            await self.adapter.interrupt()
            if not await output.settle_announcement():
                await self._abort_announcement_write(output)
                return
            output.discard_unpublished_tools()
            if output.modality == "audio":
                output.assistant["content"] = None
            self._remove_empty_output(output)
            if before_done is not None:
                await self.emit(before_done)
            await emit_finish_from_snapshot(
                snap, self.emit, modality=output.modality, announcements=output.announcements
            )
        finally:
            self.tools.response_finished(response_id=output.response_id, status="cancelled")
            self.state.reset_response_slot(generation=output.generation)

    async def _abort_announcement_write(self, output: _Output) -> None:
        """Close when the socket cannot confirm delivery of response metadata."""
        self.socket_failed = True
        if output.announcement_write is not None:
            _, task = output.announcement_write
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        try:
            with suppress(RuntimeError, WebSocketDisconnect, TimeoutError):
                async with asyncio.timeout(_ANNOUNCEMENT_WRITE_TIMEOUT):
                    await self.socket.close(code=1011)
        finally:
            self._terminal_finished.set()

    async def _truncate(self, message: dict[str, Any]) -> None:
        item_id, end_ms = audio_truncate(message)
        await self.state.wait_for_playback_offset(item_id, end_ms)
        async with self.turn_lock:
            remove_transcript = self.state.truncate_audio(item_id, end_ms)
            output = self.output
            if output is not None and output.item_id == item_id and self.state.is_active_generation(output.generation):
                await self._cancel_active(output)
            elif remove_transcript:
                assistant = self.assistant_history[item_id]
                assistant["content"] = None
                if not assistant.get("tool_calls"):
                    self.messages[:] = [entry for entry in self.messages if entry is not assistant]
            await self.state.wait_assistant_item_terminal(item_id)
            await self.emit(
                server_event("conversation.item.truncated", item_id=item_id, content_index=0, audio_end_ms=end_ms)
            )

    async def speech_started(self, offset_ms: int | None = None) -> None:
        """Interrupt promptly and publish native VAD start before terminal response events."""
        item_id, audio_start_ms = self.state.begin_user_turn()
        if offset_ms is not None:
            audio_start_ms = offset_ms
        started = server_event("input_audio_buffer.speech_started", item_id=item_id, audio_start_ms=audio_start_ms)
        if self.settings.interrupt_response:
            await self._cancel(idle_ok=True, before_done=started)
        else:
            await self.emit(started)

    async def speech_stopped(self, offset_ms: int | None = None) -> None:
        """Publish native VAD stop for the pending input item."""
        item_id, audio_end_ms = self.state.stop_user_turn()
        if offset_ms is not None:
            audio_end_ms = offset_ms
        await self.emit(server_event("input_audio_buffer.speech_stopped", item_id=item_id, audio_end_ms=audio_end_ms))

    async def transcript(self, text: str) -> None:
        """Publish a committed audio turn and start an automatic response when enabled."""
        await self._publish_audio_item(text)
        if text.strip():
            try:
                await self._create_response(automatic=True)
            except RealtimeProtocolError as exc:
                await self.reject(exc)

    async def _publish_audio_item(self, text: str) -> None:
        item_id = self.state.begin_user_item()
        self.state.clear_user_item()
        self.buffered_audio = 0
        self.state.item_ids.add(item_id)
        if text.strip():
            self.messages.append({"role": "user", "content": text})
        await self.emit(server_event("input_audio_buffer.committed", item_id=item_id, previous_item_id=None))
        await self._publish_item(
            item_id,
            {"type": "message", "role": "user", "content": [{"type": "input_audio", "transcript": text}]},
        )
        await self.emit(
            server_event(
                "conversation.item.input_audio_transcription.completed",
                item_id=item_id,
                content_index=0,
                transcript=text,
            )
        )

    async def failed(self) -> None:
        """Close the public session if the native runtime cannot continue."""
        await self.reject(
            RealtimeProtocolError(
                "Realtime runtime stopped. Reconnect to start a new session.",
                "runtime_error",
                error_type="server_error",
            )
        )

    async def reject(self, error: RealtimeProtocolError) -> None:
        """Report a protocol error and close the connection on a terminal error."""
        if self.socket_failed:
            return
        terminal = error.error_type == "server_error"
        self.socket_failed = terminal
        try:
            await self.emit(error.to_event())
            if terminal:
                await self.socket.close(code=1011)
        finally:
            if terminal:
                self._terminal_finished.set()

    async def run(self) -> None:
        """Keep reading peer disconnects while one ordered command is in flight."""
        inbox: asyncio.Queue[str | bytes] = asyncio.Queue(maxsize=_MAX_PENDING_EVENTS)
        queued_size = 0

        async def read() -> int | None:
            nonlocal queued_size
            try:
                while True:
                    raw = await receive_client_message(self.socket)
                    size = len(raw)
                    if size > _MAX_EVENT_BYTES:
                        return 1009
                    if inbox.full() or queued_size + size > _MAX_EVENT_BYTES:
                        await asyncio.sleep(0)
                        if inbox.full() or queued_size + size > _MAX_EVENT_BYTES:
                            return 1013
                    inbox.put_nowait(raw)
                    queued_size += size
            except WebSocketDisconnect:
                return None

        async def next_message() -> str | bytes:
            nonlocal queued_size
            raw = await inbox.get()
            queued_size -= len(raw)
            return raw

        dispatcher = asyncio.create_task(self._dispatch_messages(next_message))
        reader = asyncio.create_task(read())
        terminal = asyncio.create_task(self._terminal_finished.wait())
        tasks = (dispatcher, reader, terminal)
        close_code = None
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if reader in done:
                close_code = reader.result()
            if dispatcher in done:
                dispatcher.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if close_code is not None:
                with suppress(WebSocketDisconnect, RuntimeError):
                    await self.socket.close(code=close_code)

    async def _dispatch_messages(self, next_message: Callable[[], Awaitable[str | bytes]]) -> None:
        await self.emit(server_event("session.created", session=self.public()))
        startup_deadline = asyncio.get_running_loop().time() + _SESSION_UPDATE_TIMEOUT
        rejected = 0
        while not self.socket_failed:
            try:
                deadline = startup_deadline if self.adapter is None else None
                async with asyncio.timeout_at(deadline):
                    raw = await next_message()
            except TimeoutError:
                await self.socket.close(code=1008, reason="session.update timeout")
                return
            if self.socket_failed:
                break
            event_id = None
            try:
                event = parse_client_event(raw)
                event_id = event.get("event_id")
                await self.dispatch(event)
            except RealtimeProtocolError as exc:
                await self.reject(exc.with_event_id(event_id or exc.event_id))
            except ValueError:
                await self.emit(
                    RealtimeProtocolError(
                        "Invalid Realtime session value", "invalid_session", "session", event_id
                    ).to_event()
                )
            except WebSocketDisconnect:
                raise
            except Exception as exc:
                logger.warning("Realtime runtime could not process a client event ({})", type(exc).__name__)
                await self.reject(
                    RealtimeProtocolError(
                        "Realtime runtime failed. Reconnect to start a new session.",
                        "runtime_error",
                        event_id=event_id,
                        error_type="server_error",
                    )
                )
            if self.adapter is None:
                rejected += 1
                if rejected >= _MAX_REJECTED_UPDATES:
                    await self.socket.close(code=1008, reason="too many rejected events")
                    return
        await self._terminal_finished.wait()

    async def close(self) -> None:
        """Cancel background operations and close the runtime."""
        self.tools.shutdown()
        tasks = {*self.tool_tasks}
        if self.response_task is not None:
            tasks.add(self.response_task)
        if self.output is not None and self.output.announcement_write is not None:
            tasks.add(self.output.announcement_write[1])
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.adapter is not None:
            await self.adapter.close()


def create_realtime_router(
    adapter_factory: Callable[[], RealtimeAdapter], *, tool_timeout_secs: float = 120
) -> APIRouter:
    """Mount a Realtime endpoint that uses the provided per-session runtime adapter."""
    router = APIRouter()

    @router.websocket("/v1/realtime")
    async def websocket_session(socket: WebSocket) -> None:
        subprotocol, beta = realtime_socket_dialect(socket)
        await socket.accept(subprotocol=subprotocol)
        session = _Session(socket, adapter_factory, beta=beta, tool_timeout_secs=tool_timeout_secs)
        try:
            await session.run()
        except WebSocketDisconnect:
            pass
        finally:
            await session.close()

    return router
