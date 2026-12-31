# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stock OpenAI Realtime client checks shared by the framework route tests."""

from __future__ import annotations

import asyncio
import base64
import json
import socket
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from openai import AsyncOpenAI
from openai.resources.realtime.realtime import AsyncRealtimeConnection
from openai.types.realtime import SessionUpdatedEvent
from websockets.asyncio.client import ClientConnection, connect

EVENT_TIMEOUT = 10
TOOL_NAME = "get_order_status"
TOOL_ARGUMENTS = {"order_id": "A-1001"}
TOOL = {
    "type": "function",
    "name": TOOL_NAME,
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}},
}
_USER_TEXT = "Where is A-1001?"
_TOOL_OUTPUT = ' {"status": "shipped", "eta": "", "name": "雪"}\n'


@asynccontextmanager
async def loopback_server(app: Any) -> AsyncIterator[int]:
    """Serve an ASGI application on an isolated loopback listener."""
    uvicorn_server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        serving = asyncio.create_task(uvicorn_server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(EVENT_TIMEOUT):
                while not uvicorn_server.started:
                    if serving.done():
                        serving.result()
                        raise AssertionError("Uvicorn exited before starting")
                    await asyncio.sleep(0.01)
            yield port
        finally:
            uvicorn_server.should_exit = True
            await asyncio.wait_for(serving, timeout=EVENT_TIMEOUT)


@asynccontextmanager
async def realtime_sdk_connection(
    app: Any, *, extra_headers: dict[str, str] | None = None
) -> AsyncIterator[AsyncRealtimeConnection]:
    """Connect to a loopback application through the public Realtime SDK."""
    async with (
        loopback_server(app) as port,
        AsyncOpenAI(api_key="test", websocket_base_url=f"ws://127.0.0.1:{port}/v1") as client,
        client.realtime.connect(
            model="nvidia/nemotron-voice-agent", extra_headers=extra_headers or {}, max_retries=0
        ) as connection,
    ):
        yield connection


@asynccontextmanager
async def realtime_raw_connection(app: Any) -> AsyncIterator[ClientConnection]:
    """Connect to the same gateway through the low-level WebSocket transport."""
    async with loopback_server(app) as port, connect(f"ws://127.0.0.1:{port}/v1/realtime") as connection:
        yield connection


async def assert_client_message_encoding(connection: ClientConnection) -> None:
    """Check UTF-8 JSON and safe recovery from malformed bytes at both session phases."""

    async def receive() -> dict[str, Any]:
        return json.loads(await connection.recv())

    async with asyncio.timeout(EVENT_TIMEOUT):
        assert (await receive())["type"] == "session.created"
        await connection.send(b"\xff")
        assert (await receive())["error"]["code"] == "invalid_frame"
        await connection.send(b'{"type":"session.update","session":{"type":"realtime"}}')
        assert (await receive())["type"] == "session.updated"

        await connection.send(b"\xff")
        assert (await receive())["error"]["code"] == "invalid_frame"
        content = [{"type": "input_text", "text": "Résumé"}]
        await connection.send(
            json.dumps(
                {"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": content}},
                ensure_ascii=False,
            ).encode()
        )
        assert (await receive())["type"] == "conversation.item.added"
        done = await receive()
        assert done["type"] == "conversation.item.done"
        assert done["item"]["content"] == content


async def receive_until(
    connection: AsyncRealtimeConnection, event_type: str, *, raw: bool = False
) -> list[dict[str, Any]]:
    """Collect decoded SDK events up to the requested one and surface unexpected errors."""
    events = []
    async with asyncio.timeout(EVENT_TIMEOUT):
        while not events or events[-1]["type"] != event_type:
            if raw:
                event = json.loads(await connection.recv_bytes())
            else:
                received = await connection.recv()
                event = received if isinstance(received, dict) else received.model_dump(exclude_unset=True)
            if event["type"] == "error" and event_type != "error":
                raise AssertionError(event)
            events.append(event)
    return events


async def assert_transcription_selector_validation(connection: AsyncRealtimeConnection) -> None:
    """Reject malformed selectors before publication and retry on the same socket."""
    await receive_until(connection, "session.created", raw=True)
    nested_param = "session.audio.input.transcription"

    async def reject(event_id: str, session: dict[str, Any], param: str) -> None:
        await connection.send({"type": "session.update", "event_id": event_id, "session": session})
        events = await receive_until(connection, "error", raw=True)
        assert [event["type"] for event in events] == ["error"]
        error = events[-1]["error"]
        assert (error["code"], error["event_id"], error["param"]) == ("invalid_session", event_id, param)

    for name, value in (
        ("model", 7),
        ("language", 7),
        ("prompt", {}),
        ("keywords", [7]),
        ("languages", "en"),
        ("delay", "slow"),
    ):
        await reject(name, {"audio": {"input": {"transcription": {name: value}}}}, f"{nested_param}.{name}")
    await reject(
        "legacy-malformed", {"input_audio_transcription": {"model": 7}}, "session.input_audio_transcription.model"
    )

    selector = {
        "model": "custom-selector",
        "language": "en",
        "prompt": "Technical vocabulary",
        "keywords": ["Realtime"],
        "languages": ["en"],
        "delay": "medium",
        "future_field": "preserved",
    }
    await connection.session.update(session={"type": "realtime", "audio": {"input": {"transcription": selector}}})
    event = (await receive_until(connection, "session.updated", raw=True))[-1]
    SessionUpdatedEvent.model_validate(event)
    assert event["session"]["audio"]["input"]["transcription"] == selector

    await reject("live-malformed", {"audio": {"input": {"transcription": {"language": 7}}}}, f"{nested_param}.language")
    await connection.session.update(session={"type": "realtime", "audio": {"input": {"transcription": None}}})
    event = (await receive_until(connection, "session.updated", raw=True))[-1]
    SessionUpdatedEvent.model_validate(event)
    assert event["session"]["audio"]["input"]["transcription"] is None


async def assert_conversation_item_is_atomic(connection: AsyncRealtimeConnection) -> None:
    """Reject unsupported placement or parts, then accept a retry of the same item ID."""
    await receive_until(connection, "session.created")
    await connection.session.update(session={"type": "realtime"})
    await receive_until(connection, "session.updated")

    content = [{"type": "input_text", "text": "Keep this text."}]
    for index, (previous, parts, param) in enumerate(
        [
            ("root", content, "previous_item_id"),
            ("item_missing", content, "previous_item_id"),
            (None, [*content, {"type": "input_audio", "audio": "AAA="}], "item.content"),
            (None, [*content, {"type": "input_text", "text": 7}], "item.content"),
            (None, [{"type": "output_text", "text": "Wrong role for output text."}], "item.content"),
        ]
    ):
        item_id = f"item_atomic_{index}"
        event_id = f"reject_item_{index}"
        item = {"id": item_id, "type": "message", "role": "user", "content": parts}
        await connection.conversation.item.create(item=item, previous_item_id=previous, event_id=event_id)
        events = await receive_until(connection, "error")
        assert [event["type"] for event in events] == ["error"]
        assert events[-1]["error"]["param"] == param
        assert events[-1]["error"]["event_id"] == event_id

        await connection.conversation.item.create(item={**item, "content": content})
        accepted = await receive_until(connection, "conversation.item.done")
        _assert_item_lifecycle(accepted, item_id)
        assert accepted[-1]["item"]["content"] == content


async def assert_text_history_seeding(
    connection: AsyncRealtimeConnection, *, session: dict[str, Any] | None = None
) -> list[dict[str, str]]:
    """Seed ordered history, retry a rejected audio ID, and request an explicit reply."""
    await receive_until(connection, "session.created")
    await connection.session.update(session={"type": "realtime", **(session or {})})
    await receive_until(connection, "session.updated")

    history = [
        {"role": "user", "content": "My earlier choice was blue."},
        {"role": "assistant", "content": "I remember blue."},
        {"role": "user", "content": "Which color did I choose?"},
    ]
    for index, message in enumerate(history):
        item_id = f"item_seed_{index}"
        if index == 2:
            await connection.conversation.item.create(
                item={
                    "id": item_id,
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_audio", "audio": "AAA="}],
                },
                event_id="unsupported-seed-audio",
            )
            [error] = await receive_until(connection, "error")
            assert (error["error"]["code"], error["error"]["event_id"], error["error"]["param"]) == (
                "unsupported_item",
                "unsupported-seed-audio",
                "item.content",
            )
        role = message["role"]
        content = [{"type": "output_text" if role == "assistant" else "input_text", "text": message["content"]}]
        submitted = content
        if role == "assistant":
            submitted = [
                {"type": "input_text", "text": "I "},
                {"type": "output_text", "text": "remember "},
                {"type": "text", "text": "blue."},
            ]
            await connection.send(
                {
                    "type": "conversation.item.create",
                    "event_id": "bad-message-role",
                    "item": {"id": item_id, "type": "message", "role": [], "content": submitted},
                }
            )
            [rejected] = await receive_until(connection, "error")
            error = rejected["error"]
            assert (error["code"], error["event_id"], error["param"]) == (
                "unsupported_item",
                "bad-message-role",
                "item",
            )
        await connection.conversation.item.create(
            item={"id": item_id, "type": "message", "role": role, "content": submitted}
        )
        events = await receive_until(connection, "conversation.item.done")
        assert [event["type"] for event in events] == ["conversation.item.added", "conversation.item.done"]
        assert all(
            (event["item"]["id"], event["item"]["role"], event["item"]["content"]) == (item_id, role, content)
            for event in events
        )

    await connection.response.create()
    reply = await receive_until(connection, "response.done")
    assert reply[-1]["response"]["status"] == "completed"
    assert any(
        any(base64.b64decode(event["delta"])) for event in reply if event["type"] == "response.output_audio.delta"
    )
    return history


async def assert_playback_history_truncate(connection: AsyncRealtimeConnection, unheard_text: str) -> None:
    """Cut a completed audio item and exercise playback bounds and follow-up."""
    await receive_until(connection, "session.created")
    await connection.session.update(session={"type": "realtime"})
    updated = (await receive_until(connection, "session.updated"))[-1]["session"]
    sample_rate = updated["audio"]["output"]["format"]["rate"]

    async def answer(text: str) -> list[dict[str, Any]]:
        await connection.conversation.item.create(
            item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
        )
        await connection.response.create()
        return await receive_until(connection, "response.done")

    first = await answer("Play a voice reply.")
    item = first[-1]["response"]["output"][0]
    assert item["content"][0]["transcript"] == unheard_text
    played_bytes = sum(
        len(base64.b64decode(event["delta"])) for event in first if event["type"] == "response.output_audio.delta"
    )
    assert played_bytes > 0
    playback_ms = (played_bytes // 2) * 1000 // sample_rate
    item_id = item["id"]
    await connection.conversation.item.truncate(item_id=item_id, content_index=1, audio_end_ms=0, event_id="bad-index")
    error = (await receive_until(connection, "error"))[-1]["error"]
    assert (error["param"], error["event_id"]) == ("content_index", "bad-index")
    await connection.conversation.item.truncate(item_id=item_id, content_index=0, audio_end_ms=playback_ms + 1)
    error = (await receive_until(connection, "error"))[-1]["error"]
    assert (error["code"], error["param"]) == ("invalid_truncate", "audio_end_ms")

    for amount in (5, 0):
        await connection.conversation.item.truncate(item_id=item_id, content_index=0, audio_end_ms=amount)
        events = await receive_until(connection, "conversation.item.truncated")
        truncated = events[-1]
        assert (truncated["item_id"], truncated["content_index"], truncated["audio_end_ms"]) == (item_id, 0, amount)
        assert not any(event["type"] == "response.done" for event in events)

    await connection.conversation.item.truncate(item_id=item_id, content_index=0, audio_end_ms=1)
    assert (await receive_until(connection, "error"))[-1]["error"]["param"] == "audio_end_ms"
    second = await answer("What is in the remaining history?")
    assert second[-1]["response"]["status"] == "completed"


def _assert_item_lifecycle(events: list[dict[str, Any]], item_id: str) -> None:
    stages = [event["type"] for event in events if event.get("item", {}).get("id") == item_id]
    assert stages.count("conversation.item.added") == 1, events
    assert stages.count("conversation.item.done") == 1, events
    assert stages.index("conversation.item.added") < stages.index("conversation.item.done"), events


def _assert_conversation_predecessors(events: list[dict[str, Any]]) -> None:
    predecessors: dict[str, str | None] = {}
    last_item = None
    for event in events:
        if event["type"] == "input_audio_buffer.committed":
            item_id = event["item_id"]
        elif event["type"] in ("conversation.item.added", "conversation.item.done"):
            item_id = event["item"]["id"]
        else:
            continue
        if item_id not in predecessors:
            assert event["type"] != "conversation.item.done", event
            predecessors[item_id] = last_item
            last_item = item_id
        assert event["previous_item_id"] == predecessors[item_id], event


async def assert_client_tool_round(
    connection: AsyncRealtimeConnection,
    provider_requests: Callable[[], list[list[dict[str, Any]]]],
    *,
    session_patch: dict[str, Any] | None = None,
    before_tool_output: Callable[[AsyncRealtimeConnection], Awaitable[list[dict[str, Any]]]] | None = None,
) -> bytes:
    """Verify the common GA client-tool round and return the continuation PCM."""
    created = (await receive_until(connection, "session.created"))[-1]["session"]
    assert created["id"] and created["type"] == "realtime"
    await connection.session.update(session={"type": "realtime", "tools": [TOOL], **(session_patch or {})})
    updated = (await receive_until(connection, "session.updated"))[-1]["session"]
    assert updated["id"] == created["id"]
    assert [tool["name"] for tool in updated["tools"]] == [TOOL_NAME]

    user = {
        "id": "item_sdk_user",
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": _USER_TEXT}],
    }
    await connection.conversation.item.create(item=user)
    await connection.conversation.item.create(item=user, event_id="retry-user-item")
    accepted_and_rejected = await receive_until(connection, "error")
    _assert_item_lifecycle(accepted_and_rejected, user["id"])
    duplicate = accepted_and_rejected[-1]["error"]
    assert (duplicate["code"], duplicate["event_id"]) == ("invalid_item", "retry-user-item")
    await connection.response.create()
    first = await receive_until(connection, "response.done")
    assert len(provider_requests()) == 1, "Only the requested first response may run"
    first_response = first[-1]["response"]
    assert first_response["status"] == "completed"
    assert not any(event["type"] == "response.output_audio.delta" for event in first)
    assert len(first_response["output"]) == 1
    call = first_response["output"][0]
    assert (call["type"], call["name"]) == ("function_call", TOOL_NAME)
    assert json.loads(call["arguments"]) == TOOL_ARGUMENTS
    _assert_item_lifecycle(first, call["id"])
    argument_events = [event for event in first if event["type"] == "response.function_call_arguments.done"]
    assert len(argument_events) == 1
    assert argument_events[0]["call_id"] == call["call_id"]
    assert argument_events[0]["item_id"] == call["id"]
    assert argument_events[0]["response_id"] == first_response["id"]

    await connection.response.create(event_id="try-before-tool-output")
    blocked = (await receive_until(connection, "error"))[-1]["error"]
    assert blocked["code"] == "tool_output_pending"
    assert blocked["event_id"] == "try-before-tool-output"
    assert len(provider_requests()) == 1
    interleaved_items = []
    if before_tool_output is not None:
        interleaved_items = await before_tool_output(connection)
        assert len(provider_requests()) == 1

    output_item = {
        "id": "item_sdk_tool_output",
        "type": "function_call_output",
        "call_id": call["call_id"],
        "output": _TOOL_OUTPUT,
    }
    await connection.conversation.item.create(item=output_item)
    await connection.response.create()
    second = await receive_until(connection, "response.done")
    _assert_item_lifecycle(second, output_item["id"])
    _assert_conversation_predecessors([*accepted_and_rejected, *first, *interleaved_items, *second])
    second_response = second[-1]["response"]
    assert second_response["status"] == "completed"
    assert second_response["id"] != first_response["id"]
    audio_events = [event for event in second if event["type"] == "response.output_audio.delta"]
    assert all(event["response_id"] == second_response["id"] for event in audio_events)
    played = b"".join(base64.b64decode(event["delta"], validate=True) for event in audio_events)
    assert len(played) % 2 == 0 and any(played), "The continuation must emit non-silent PCM16 sample data"
    event_types = [event["type"] for event in second]
    assert event_types.index("response.output_audio.done") > max(
        index for index, kind in enumerate(event_types) if kind == "response.output_audio.delta"
    )

    requests = provider_requests()
    assert len(requests) == 2
    matching_user_items = [
        message for message in requests[0] if message["role"] == "user" and _USER_TEXT in message["content"]
    ]
    assert len(matching_user_items) == 1
    assert not any(message["role"] == "developer" for message in requests[1])
    outputs = {message["tool_call_id"]: message["content"] for message in requests[1] if message["role"] == "tool"}
    assert outputs[call["call_id"]] == _TOOL_OUTPUT
    return played
