# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared announce / finish sequences for Realtime responses."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from nemotron_voice_agent.core.realtime.conversation import (
    ConversationState,
    ResponseSnapshot,
    new_item_id,
)
from nemotron_voice_agent.core.realtime.events import (
    SERVER_CONTENT_PART_ADDED,
    SERVER_CONTENT_PART_DONE,
    SERVER_FUNCTION_CALL_ARGUMENTS_DELTA,
    SERVER_FUNCTION_CALL_ARGUMENTS_DONE,
    SERVER_ITEM_ADDED,
    SERVER_ITEM_CREATED,
    SERVER_ITEM_DONE,
    SERVER_OUTPUT_AUDIO_DONE,
    SERVER_OUTPUT_AUDIO_TRANSCRIPT_DONE,
    SERVER_OUTPUT_ITEM_ADDED,
    SERVER_OUTPUT_ITEM_DONE,
    SERVER_OUTPUT_TEXT_DONE,
    SERVER_RESPONSE_CREATED,
    SERVER_RESPONSE_DONE,
    EmitFn,
    emit_with_aliases,
    response_created_body,
    server_event,
)

ANNOUNCEMENT_WRITE_TIMEOUT = 3
AnnouncementReceipts = Mapping[tuple[str, str], str | None]
SettleToolAnnouncements = Callable[[str], Awaitable[AnnouncementReceipts | None]]


@dataclass(frozen=True, slots=True)
class RealtimeResponseTelemetry:
    """Standard usage and metadata supplied by a runtime."""

    usage: dict[str, Any] | None = None
    metadata: dict[str, str] | None = None


async def announce_response_created(conversation: ConversationState, emit: EmitFn) -> tuple[str, bool]:
    """Ensure ``response.created`` is on the wire without announcing an output item.

    Returns ``(response_id, newly_created)``.
    """
    async with conversation.announcement_lock:
        return await _announce_response_created(conversation, emit)


def is_audio_part_announcement(event: dict[str, Any]) -> bool:
    """Identify the event that makes an assistant item's audio part available."""
    return event["type"] == SERVER_CONTENT_PART_ADDED and event["part"]["type"] == "audio"


@contextmanager
def track_assistant_announcement(conversation: ConversationState, event: dict[str, Any]) -> Iterator[None]:
    """Record assistant item and audio part publication after a successful socket write."""
    if is_audio_part_announcement(event):
        with conversation.track_audio_write(event["item_id"]):
            yield
        return
    yield
    if event["type"] in (
        SERVER_ITEM_CREATED,
        SERVER_ITEM_ADDED,
        SERVER_OUTPUT_ITEM_ADDED,
        SERVER_OUTPUT_ITEM_DONE,
        SERVER_ITEM_DONE,
    ):
        item = conversation.assistant_items.get(event["item"]["id"])
        if item is not None:
            item.published = True


async def _announce_response_created(conversation: ConversationState, emit: EmitFn) -> tuple[str, bool]:
    response_id, created = conversation.begin_response()
    if created:
        await emit_with_aliases(
            emit,
            server_event(
                SERVER_RESPONSE_CREATED,
                response=response_created_body(response_id),
            ),
        )
    return response_id, created


async def announce_response(
    conversation: ConversationState, emit: EmitFn, *, modality: str = "audio", generation: int | None = None
) -> tuple[str, bool]:
    """Ensure ``response.created`` + assistant item / content_part are on the wire.

    Returns ``(response_id, newly_created)`` or ``("", False)`` if the given generation is no longer active.
    """
    async with conversation.announcement_lock:
        if generation is not None and not conversation.is_active_generation(generation):
            return "", False
        return await _announce_response(conversation, emit, modality=modality)


async def _announce_response(conversation: ConversationState, emit: EmitFn, *, modality: str) -> tuple[str, bool]:
    response_id, created = await _announce_response_created(conversation, emit)
    generation = conversation.response_generation
    if conversation.response_id != response_id or not conversation.is_active_generation(generation):
        return response_id, created
    item_id = conversation.assistant_item_id
    if not conversation.output_item_announced:
        conversation.output_item_announced = True
        conversation.assistant_output_index = len(conversation.function_call_items)
        assistant_item = {
            "id": item_id,
            "object": "realtime.item",
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [],
        }
        await emit_with_aliases(
            emit,
            server_event(SERVER_ITEM_CREATED, previous_item_id=None, item=assistant_item),
        )
        if not conversation.is_active_generation(generation):
            return response_id, created
        await emit_with_aliases(
            emit,
            server_event(
                SERVER_OUTPUT_ITEM_ADDED,
                response_id=response_id,
                output_index=conversation.assistant_output_index,
                item=assistant_item,
            ),
        )
    if conversation.is_active_generation(generation) and not conversation.content_part_announced:
        conversation.content_part_announced = True
        await emit_with_aliases(
            emit,
            server_event(
                SERVER_CONTENT_PART_ADDED,
                response_id=response_id,
                item_id=item_id,
                output_index=conversation.assistant_output_index,
                content_index=0,
                part={"type": "text", "text": ""} if modality == "text" else {"type": "audio", "transcript": ""},
            ),
        )
    return response_id, created


async def announce_function_call(
    conversation: ConversationState,
    emit: EmitFn,
    *,
    call_id: str,
    name: str,
    arguments: str,
    response_id: str | None = None,
) -> None:
    """Publish one client tool call as a completed ``function_call`` output item.

    The item is recorded on the active response so ``response.done`` lists it.
    """
    async with conversation.announcement_lock:
        if response_id is not None and (
            conversation.response_id != response_id or conversation.response_status != "in_progress"
        ):
            return
        await _announce_function_call(conversation, emit, call_id=call_id, name=name, arguments=arguments)


async def _announce_function_call(
    conversation: ConversationState, emit: EmitFn, *, call_id: str, name: str, arguments: str
) -> None:
    response_id, _created = await _announce_response_created(conversation, emit)
    generation = conversation.response_generation
    if conversation.response_id != response_id or not conversation.is_active_generation(generation):
        return
    item_id = new_item_id()
    conversation.item_ids.add(item_id)
    output_index = len(conversation.function_call_items) + int(conversation.output_item_announced)
    item = {
        "id": item_id,
        "object": "realtime.item",
        "type": "function_call",
        "status": "completed",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }
    pending_item = {**item, "status": "in_progress", "arguments": ""}
    tracked_item = dict(pending_item)
    conversation.function_call_items.append(tracked_item)
    events = (
        server_event(SERVER_ITEM_CREATED, previous_item_id=None, item=pending_item),
        server_event(
            SERVER_OUTPUT_ITEM_ADDED,
            response_id=response_id,
            output_index=output_index,
            item=pending_item,
        ),
        server_event(
            SERVER_FUNCTION_CALL_ARGUMENTS_DELTA,
            response_id=response_id,
            item_id=item_id,
            output_index=output_index,
            call_id=call_id,
            delta=arguments,
        ),
        server_event(
            SERVER_FUNCTION_CALL_ARGUMENTS_DONE,
            response_id=response_id,
            item_id=item_id,
            output_index=output_index,
            call_id=call_id,
            name=name,
            arguments=arguments,
        ),
        server_event(SERVER_OUTPUT_ITEM_DONE, response_id=response_id, output_index=output_index, item=item),
        server_event(SERVER_ITEM_DONE, item=item),
    )
    for event in events:
        if not conversation.is_active_generation(generation):
            return
        if event["type"] == SERVER_OUTPUT_ITEM_DONE:
            tracked_item.update(item)
        await emit_with_aliases(emit, event)
        if event["type"] == SERVER_FUNCTION_CALL_ARGUMENTS_DELTA:
            tracked_item["arguments"] = arguments


async def finish_response(
    conversation: ConversationState,
    emit: EmitFn,
    *,
    status: str,
    telemetry: RealtimeResponseTelemetry | None = None,
    modality: str = "audio",
    status_details: dict[str, Any] | None = None,
    announcements: AnnouncementReceipts | None = None,
    settle_tool_announcements: SettleToolAnnouncements | None = None,
) -> bool:
    """Complete the in-flight response, emit the done sequence, then reset the slot.

    Uses a :class:`ResponseSnapshot` so concurrent ``begin_response`` during the
    await chain cannot corrupt the events being emitted, and ``reset`` is a no-op
    if a newer generation already owns the slot.

    Returns ``True`` when a finish sequence was emitted.
    """
    snap = conversation.complete_response(status)
    if snap is None:
        return False
    emitted = await emit_finish_from_snapshot(
        snap,
        emit,
        telemetry=telemetry,
        modality=modality,
        status_details=status_details,
        announcements=announcements,
        settle_tool_announcements=settle_tool_announcements,
    )
    conversation.reset_response_slot(generation=snap.generation)
    return emitted


async def emit_finish_from_snapshot(
    snap: ResponseSnapshot,
    emit: EmitFn,
    *,
    telemetry: RealtimeResponseTelemetry | None = None,
    modality: str = "audio",
    status_details: dict[str, Any] | None = None,
    announcements: AnnouncementReceipts | None = None,
    settle_tool_announcements: SettleToolAnnouncements | None = None,
) -> bool:
    """Finish a snapshot, using egress receipts if cancellation stopped an announcement.

    Publishing an audio item ID allows the client to report zero playback before any
    audio arrives. Cancellation uses ``cancelled`` for the response and ``incomplete``
    for its unfinished assistant item.
    """
    item = snap.assistant_item
    terminal_egress = asyncio.Event() if item is not None else None
    if item is not None:
        item.terminal_egress = terminal_egress
    try:
        tool_announcements = announcements
        if settle_tool_announcements is not None and snap.function_call_items:
            tool_announcements = await settle_tool_announcements(snap.response_id)
            if tool_announcements is None:
                return False
        await _emit_finish_events(
            snap,
            emit,
            telemetry=telemetry,
            modality=modality,
            status_details=status_details,
            announcements=announcements,
            tool_announcements=tool_announcements,
        )
        return True
    finally:
        if terminal_egress is not None:
            terminal_egress.set()
        if item is not None:
            item.terminal_egress = None


async def _emit_finish_events(
    snap: ResponseSnapshot,
    emit: EmitFn,
    *,
    telemetry: RealtimeResponseTelemetry | None,
    modality: str,
    status_details: dict[str, Any] | None,
    announcements: AnnouncementReceipts | None,
    tool_announcements: AnnouncementReceipts | None,
) -> None:
    response_id = snap.response_id
    output = []
    for index, item in enumerate(snap.function_call_items):
        item_id = item["id"]
        if tool_announcements is None:
            created = added = True
            arguments_done = output_done = item_done = item["status"] != "in_progress"
        else:
            created = (item_id, SERVER_ITEM_CREATED) in tool_announcements
            added = (item_id, SERVER_OUTPUT_ITEM_ADDED) in tool_announcements
            arguments_done = (item_id, SERVER_FUNCTION_CALL_ARGUMENTS_DONE) in tool_announcements
            output_done = (item_id, SERVER_OUTPUT_ITEM_DONE) in tool_announcements
            item_done = (item_id, SERVER_ITEM_DONE) in tool_announcements
            arguments = tool_announcements.get((item_id, SERVER_FUNCTION_CALL_ARGUMENTS_DELTA))
            if arguments is not None:
                item = {**item, "arguments": arguments}
        item = {**item, "status": "completed" if arguments_done else "incomplete"}
        if added and not output_done:
            output_index = index + int(snap.output_item_announced and index >= snap.assistant_output_index)
            await emit_with_aliases(
                emit,
                server_event(SERVER_OUTPUT_ITEM_DONE, response_id=response_id, output_index=output_index, item=item),
            )
        if created and not item_done:
            await emit_with_aliases(emit, server_event(SERVER_ITEM_DONE, item=item))
        if added:
            output.append(item)

    item_id = snap.item_id
    if announcements is None:
        created = added = content_added = snap.output_item_announced
    else:
        created = (item_id, SERVER_ITEM_CREATED) in announcements
        added = (item_id, SERVER_OUTPUT_ITEM_ADDED) in announcements
        content_added = (item_id, SERVER_CONTENT_PART_ADDED) in announcements
    if not (created or added):
        await _emit_response_done(emit, snap, output, telemetry, status_details)
        return

    if modality == "audio" and snap.assistant_item is not None:
        snap.assistant_item.terminal_audio = True

    transcript = snap.transcript
    output_index = snap.assistant_output_index
    item_status = "completed" if snap.status == "completed" else "incomplete"

    if content_added and modality == "audio" and not snap.audio_done_emitted:
        await emit_with_aliases(
            emit,
            server_event(
                SERVER_OUTPUT_AUDIO_DONE,
                response_id=response_id,
                item_id=item_id,
                output_index=output_index,
                content_index=0,
            ),
        )
    if content_added and not snap.transcript_done_emitted:
        await emit_with_aliases(
            emit,
            server_event(
                SERVER_OUTPUT_TEXT_DONE if modality == "text" else SERVER_OUTPUT_AUDIO_TRANSCRIPT_DONE,
                response_id=response_id,
                item_id=item_id,
                output_index=output_index,
                content_index=0,
                **({"text": transcript} if modality == "text" else {"transcript": transcript}),
            ),
        )
    if content_added:
        await emit_with_aliases(
            emit,
            server_event(
                SERVER_CONTENT_PART_DONE,
                response_id=response_id,
                item_id=item_id,
                output_index=output_index,
                content_index=0,
                part=(
                    {"type": "text", "text": transcript}
                    if modality == "text"
                    else {"type": "audio", "transcript": transcript}
                ),
            ),
        )
    item = {
        "id": item_id,
        "object": "realtime.item",
        "type": "message",
        "role": "assistant",
        "status": item_status,
        "content": []
        if not content_added
        else [
            {"type": "output_text", "text": transcript}
            if modality == "text"
            else {"type": "output_audio", "transcript": transcript}
        ],
    }
    if added:
        await emit_with_aliases(
            emit,
            server_event(
                SERVER_OUTPUT_ITEM_DONE,
                response_id=response_id,
                output_index=output_index,
                item=item,
            ),
        )
        output.insert(output_index, item)
    if created:
        await emit_with_aliases(emit, server_event(SERVER_ITEM_DONE, item=item))
    await _emit_response_done(emit, snap, output, telemetry, status_details)


async def _emit_response_done(
    emit: EmitFn,
    snap: ResponseSnapshot,
    output: list[dict[str, Any]],
    telemetry: RealtimeResponseTelemetry | None,
    status_details: dict[str, Any] | None,
) -> None:
    response = {"object": "realtime.response", "id": snap.response_id, "status": snap.status, "output": output}
    if status_details is not None:
        response["status_details"] = status_details
    if telemetry is not None:
        if telemetry.usage is not None:
            response["usage"] = telemetry.usage
        if telemetry.metadata is not None:
            response["metadata"] = telemetry.metadata
    await emit_with_aliases(
        emit,
        server_event(
            SERVER_RESPONSE_DONE,
            response=response,
        ),
    )
