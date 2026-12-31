# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenAI Realtime–shaped event helpers for the v1 WebSocket shim."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from loguru import logger

from nemotron_voice_agent.core.realtime.protocol import ga_item_events
from nemotron_voice_agent.core.realtime.protocol import server_event as server_event

EmitFn = Callable[[dict[str, Any]], Awaitable[None]]

CLIENT_SESSION_UPDATE = "session.update"
CLIENT_AUDIO_APPEND = "input_audio_buffer.append"
CLIENT_AUDIO_COMMIT = "input_audio_buffer.commit"
CLIENT_AUDIO_CLEAR = "input_audio_buffer.clear"
CLIENT_RESPONSE_CREATE = "response.create"
CLIENT_RESPONSE_CANCEL = "response.cancel"
CLIENT_ITEM_CREATE = "conversation.item.create"
CLIENT_ITEM_TRUNCATE = "conversation.item.truncate"

SERVER_SESSION_CREATED = "session.created"
SERVER_SESSION_UPDATED = "session.updated"
SERVER_ERROR = "error"
SERVER_SPEECH_STARTED = "input_audio_buffer.speech_started"
SERVER_SPEECH_STOPPED = "input_audio_buffer.speech_stopped"
SERVER_AUDIO_COMMITTED = "input_audio_buffer.committed"
SERVER_AUDIO_CLEARED = "input_audio_buffer.cleared"
SERVER_ITEM_CREATED = "conversation.item.created"
SERVER_ITEM_ADDED = "conversation.item.added"
SERVER_ITEM_DONE = "conversation.item.done"
SERVER_INPUT_TRANSCRIPT_DELTA = "conversation.item.input_audio_transcription.delta"
SERVER_INPUT_TRANSCRIPT_COMPLETED = "conversation.item.input_audio_transcription.completed"
SERVER_RESPONSE_CREATED = "response.created"
SERVER_RESPONSE_DONE = "response.done"
SERVER_OUTPUT_ITEM_ADDED = "response.output_item.added"
SERVER_OUTPUT_ITEM_DONE = "response.output_item.done"
SERVER_CONTENT_PART_ADDED = "response.content_part.added"
SERVER_CONTENT_PART_DONE = "response.content_part.done"
SERVER_OUTPUT_AUDIO_DELTA = "response.output_audio.delta"
SERVER_OUTPUT_AUDIO_DONE = "response.output_audio.done"
SERVER_OUTPUT_AUDIO_TRANSCRIPT_DELTA = "response.output_audio_transcript.delta"
SERVER_OUTPUT_AUDIO_TRANSCRIPT_DONE = "response.output_audio_transcript.done"
SERVER_OUTPUT_TEXT_DELTA = "response.output_text.delta"
SERVER_OUTPUT_TEXT_DONE = "response.output_text.done"
SERVER_FUNCTION_CALL_ARGUMENTS_DELTA = "response.function_call_arguments.delta"
SERVER_FUNCTION_CALL_ARGUMENTS_DONE = "response.function_call_arguments.done"
SERVER_NVIDIA_TOOL_STARTED = "nvidia.tool.started"
SERVER_NVIDIA_TOOL_COMPLETED = "nvidia.tool.completed"
SERVER_NVIDIA_REASONING_DELTA = "nvidia.reasoning.delta"
SERVER_NVIDIA_REASONING_DONE = "nvidia.reasoning.done"
REASONING_EVENTS = frozenset({SERVER_NVIDIA_REASONING_DELTA, SERVER_NVIDIA_REASONING_DONE})

BETA_EVENT_ALIASES: dict[str, str] = {
    SERVER_OUTPUT_AUDIO_DELTA: "response.audio.delta",
    SERVER_OUTPUT_AUDIO_DONE: "response.audio.done",
    SERVER_OUTPUT_AUDIO_TRANSCRIPT_DELTA: "response.audio_transcript.delta",
    SERVER_OUTPUT_AUDIO_TRANSCRIPT_DONE: "response.audio_transcript.done",
    SERVER_OUTPUT_TEXT_DELTA: "response.text.delta",
    SERVER_OUTPUT_TEXT_DONE: "response.text.done",
}
_BETA_ITEM_PART_TYPES = {"output_audio": "audio", "output_text": "text"}


class ConversationItemOrder:
    """Track the predecessors of items sent through one ordered socket writer."""

    def __init__(self) -> None:
        """Start a conversation with no published items."""
        self._last_item_id: str | None = None
        self._pending: dict[str, str | None] = {}

    @contextmanager
    def sending(self, event: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Add the predecessor and record publication only after a successful write."""
        kind = event["type"]
        if kind == SERVER_AUDIO_COMMITTED:
            item_id = event["item_id"]
        elif kind in (SERVER_ITEM_ADDED, SERVER_ITEM_CREATED, SERVER_ITEM_DONE):
            item_id = event["item"]["id"]
        else:
            yield event
            return

        if kind == SERVER_ITEM_DONE:
            if item_id not in self._pending:
                yield event
                return
            yield {**event, "previous_item_id": self._pending[item_id]}
            del self._pending[item_id]
            return

        previous = self._pending.get(item_id, self._last_item_id)
        yield {**event, "previous_item_id": previous}
        if item_id not in self._pending:
            self._last_item_id = item_id
        if kind == SERVER_ITEM_CREATED:
            self._pending.pop(item_id, None)
        else:
            self._pending[item_id] = previous


def reasoning_event(response_id: str, reasoning_id: str, delta: str | None) -> dict[str, Any]:
    """Publish a displayable summary fragment or its successful stream boundary."""
    fields = {"response_id": response_id, "reasoning_id": reasoning_id}
    if delta is None:
        return server_event(SERVER_NVIDIA_REASONING_DONE, **fields)
    return server_event(SERVER_NVIDIA_REASONING_DELTA, delta=delta, **fields)


def new_event_id() -> str:
    """Return a unique server/client event id."""
    return f"evt_{uuid.uuid4().hex}"


def response_created_body(response_id: str) -> dict[str, Any]:
    """Shape for ``response.created``; ``output`` must be a list for client SDKs."""
    return {
        "id": response_id,
        "object": "realtime.response",
        "status": "in_progress",
        "output": [],
    }


def with_beta_aliases(event: dict[str, Any]) -> list[dict[str, Any]]:
    """Return ``[event]`` plus a pre-GA alias when the GA/legacy pair differs."""
    events = [event]
    alias_type = BETA_EVENT_ALIASES.get(str(event.get("type") or ""))
    if alias_type:
        alias = dict(event)
        alias["type"] = alias_type
        alias["event_id"] = new_event_id()
        events.append(alias)
    return events


async def emit_with_aliases(emit: EmitFn, event: dict[str, Any]) -> None:
    """Send ``event`` and any pre-GA alias via ``emit``."""
    for payload in with_beta_aliases(event):
        await emit(payload)


def prefers_beta_dialect(headers: Mapping[str, str]) -> bool:
    """Return whether a client requested the legacy Realtime WebSocket dialect."""
    tokens = headers.get("sec-websocket-protocol", "").split(",")
    return headers.get("openai-beta", "").strip().lower() == "realtime=v1" or any(
        token.strip() == "openai-beta.realtime-v1" for token in tokens
    )


def _beta_item(item: dict[str, Any]) -> dict[str, Any]:
    content = item.get("content")
    if not content:
        return item
    return {
        **item,
        "content": [
            {**part, "type": _BETA_ITEM_PART_TYPES[part["type"]]} if part.get("type") in _BETA_ITEM_PART_TYPES else part
            for part in content
        ],
    }


def socket_events(event: dict[str, Any], *, beta: bool) -> tuple[dict[str, Any], ...]:
    """Select one Realtime dialect for an already serialized event."""
    event_type = event["type"]
    if beta:
        if event_type in BETA_EVENT_ALIASES or event_type == SERVER_ITEM_DONE:
            return ()
        if "item" in event:
            return ({**event, "item": _beta_item(event["item"])},)
        if event_type == SERVER_RESPONSE_DONE:
            response = event["response"]
            return ({**event, "response": {**response, "output": [_beta_item(item) for item in response["output"]]}},)
        return (event,)
    return () if event_type in BETA_EVENT_ALIASES.values() else ga_item_events(event)


def error_event(
    message: str,
    *,
    code: str | None = None,
    event_id: str | None = None,
    param: str | None = None,
) -> dict[str, Any]:
    """Build a Realtime-shaped ``error`` event."""
    err: dict[str, Any] = {
        "type": "invalid_request_error",
        "message": message,
    }
    if code:
        err["code"] = code
    if param:
        err["param"] = param
    if event_id:
        err["event_id"] = event_id
    logger.info("Realtime error event code={}", code or "-")
    return server_event(SERVER_ERROR, error=err)
