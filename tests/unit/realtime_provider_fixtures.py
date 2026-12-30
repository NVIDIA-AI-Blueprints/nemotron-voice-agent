# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local SSE fixtures shared by Realtime SDK provider contract checks."""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from tests.unit.realtime_sdk import TOOL, TOOL_ARGUMENTS, TOOL_NAME, receive_until

_PRIVATE_PROVIDER_MARKER = "synthetic confidential upstream response"
_PARTIAL_REPLY = "Your reservation confirmation number is"
_NO_ARGUMENT_TOOL = {
    "type": "function",
    "name": "get_recent_reservation",
    "parameters": {"type": "object", "properties": {}},
}


def sse_chunk(delta: dict, finish_reason: str | None = None) -> str:
    """Encode one valid OpenAI-compatible provider packet."""
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "fixture",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload)}\n\n"


def tool_packet(
    name: str = TOOL_NAME, *, call_id: str = "lookup", arguments: dict | None = None, index: int = 0
) -> str:
    """Encode a single complete fragment with ordinary function arguments."""
    return sse_chunk(
        {
            "tool_calls": [
                {
                    "index": index,
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(TOOL_ARGUMENTS if arguments is None else arguments),
                    },
                }
            ]
        }
    )


@dataclass(frozen=True)
class ProviderTurn:
    """Script one provider reply and optionally hold its SSE connection open."""

    packets: tuple[str, ...] = ()
    heartbeat_tail: bool = False
    failure_status: int | None = None
    send_done: bool = True


def provider_app(*turns: ProviderTurn) -> tuple[FastAPI, list[dict]]:
    """Return a loopback app and a record of actual outbound request bodies."""
    provider = FastAPI()
    requests: list[dict] = []
    script = iter(turns)

    @provider.post("/v1/chat/completions")
    async def completions(request: Request) -> Response:
        requests.append(await request.json())
        turn = next(script)
        if turn.failure_status is not None:
            return JSONResponse({"error": {"message": _PRIVATE_PROVIDER_MARKER}}, status_code=turn.failure_status)

        async def events():
            for packet in turn.packets:
                yield packet
            if not turn.heartbeat_tail:
                if turn.send_done:
                    yield "data: [DONE]\n\n"
                return
            while True:
                yield ": heartbeat\n\n"
                await asyncio.sleep(0.01)

        return StreamingResponse(events(), media_type="text/event-stream")

    return provider, requests


def provider_with_trailing_usage() -> tuple[FastAPI, list[dict]]:
    """Return malformed terminal accounting, then a turn with valid usage."""

    def usage_packet(
        prompt_tokens: int | str, *, cached_tokens: int | bool = 3, choice_packet: str | None = None
    ) -> str:
        payload = json.loads((choice_packet or sse_chunk({})).removeprefix("data: "))
        if choice_packet is None:
            payload["choices"] = []
        payload["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 7,
            "total_tokens": 16,
            "prompt_tokens_details": {"cached_tokens": cached_tokens, "cache_write_tokens": 2},
            "completion_tokens_details": {"reasoning_tokens": 1},
        }
        return f"data: {json.dumps(payload)}\n\n"

    stop = sse_chunk({}, "stop")
    terminal_with_text = sse_chunk({"content": "The second reply plays."}, "stop")
    late_choice = sse_chunk({"content": "Unexpected late text."}, "length")
    return provider_app(
        ProviderTurn(
            (
                sse_chunk({"content": "The first reply plays."}),
                stop,
                usage_packet("invalid-token-count"),
                usage_packet("9", cached_tokens=True, choice_packet=late_choice),
                usage_packet("invalid-token-count", choice_packet=late_choice),
            )
        ),
        ProviderTurn((usage_packet("invalid-token-count", choice_packet=terminal_with_text),)),
        ProviderTurn(
            (sse_chunk({"content": "The next reply plays too."}), stop, usage_packet(9, choice_packet=late_choice))
        ),
    )


async def assert_trailing_usage_is_optional(connection) -> dict:
    """Check spoken output despite malformed optional accounting and reuse the session."""
    await receive_until(connection, "session.created")
    await connection.session.update(session={"type": "realtime"})
    await receive_until(connection, "session.updated")
    for answer in ("The first reply plays.", "The second reply plays.", "The next reply plays too."):
        _, events = await completed_response(connection)
        terminal = events[-1]["response"]
        assert terminal["status"] == "completed", (answer, terminal)
        assert terminal["output"][0]["content"][0]["transcript"] == answer
        assert any(event["type"] == "response.output_audio.delta" for event in events)
        if answer != "The next reply plays too.":
            assert terminal.get("usage") is None
    return terminal


def deadline_provider() -> tuple[FastAPI, list[dict]]:
    """Script heartbeat-only, partial, terminal-only, and completed provider turns."""
    return provider_app(
        ProviderTurn(heartbeat_tail=True),
        ProviderTurn((sse_chunk({"content": "Checking the order."}),), heartbeat_tail=True),
        ProviderTurn((tool_packet(), sse_chunk({}, "tool_calls")), heartbeat_tail=True),
        ProviderTurn((sse_chunk({"content": "The next turn works."}), sse_chunk({}, "stop"))),
    )


def disabled_tools_provider() -> tuple[FastAPI, list[dict]]:
    """Script a policy-violating provider turn and a compliant recovery."""
    return provider_app(
        ProviderTurn((tool_packet(), sse_chunk({}, "tool_calls"))),
        ProviderTurn((sse_chunk({"content": "The next turn works."}), sse_chunk({}, "stop"))),
    )


def failing_provider() -> tuple[FastAPI, list[dict]]:
    """Script a private provider error followed by a healthy request."""
    return provider_app(
        ProviderTurn(failure_status=400),
        ProviderTurn((sse_chunk({"content": "The next turn works."}), sse_chunk({}, "stop"))),
    )


def prematurely_closed_provider() -> tuple[FastAPI, list[dict]]:
    """Script three invalid model terminals and a completed recovery turn."""
    partial_packet = sse_chunk({"content": _PARTIAL_REPLY})
    return provider_app(
        ProviderTurn((partial_packet,), send_done=False),
        ProviderTurn((partial_packet, tool_packet())),
        ProviderTurn((sse_chunk({"content": _PARTIAL_REPLY}, "error"),)),
        ProviderTurn(
            (
                sse_chunk({"content": "The next turn works."}, "stop"),
                sse_chunk({"content": "This is a contradictory terminal."}, "error"),
            )
        ),
    )


def serial_tools_provider() -> tuple[FastAPI, list[dict]]:
    """Script two calls against serial tooling, followed by one valid call."""
    return provider_app(
        ProviderTurn((tool_packet(), tool_packet(call_id="extra", index=1), sse_chunk({}, "tool_calls"))),
        ProviderTurn((tool_packet(), sse_chunk({}, "tool_calls"))),
    )


def malformed_tool_provider() -> tuple[FastAPI, list[dict]]:
    """Script invalid tool streams, a valid zero-argument call, and a reply."""
    no_arguments = sse_chunk(
        {"tool_calls": [{"index": 1, "type": "function", "id": "no-arguments", "function": {"name": TOOL_NAME}}]}
    )
    terminal = sse_chunk({}, "tool_calls")
    return provider_app(
        ProviderTurn((sse_chunk({"content": _PARTIAL_REPLY}), terminal)),
        ProviderTurn((tool_packet(), no_arguments, terminal)),
        ProviderTurn((tool_packet(call_id="bad-index", index=True), terminal)),
        ProviderTurn((tool_packet(_NO_ARGUMENT_TOOL["name"], arguments={}, index=7), terminal)),
        ProviderTurn((sse_chunk({"content": "The next turn works."}, "stop"), tool_packet(index=True))),
    )


async def begin_tool_session(connection, *, choice: str, tools: list[dict] | None = None):
    """Wait for a real session handoff using the supplied public tool policy."""
    await receive_until(connection, "session.created")
    await connection.session.update(
        session={"type": "realtime", "tools": [TOOL] if tools is None else tools, "tool_choice": choice}
    )
    updated = (await receive_until(connection, "session.updated"))[-1]["session"]
    assert updated["tool_choice"] == choice
    await connection.conversation.item.create(
        item={
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "What's happening with the order?"}],
        }
    )


async def completed_response(connection) -> tuple[str, list[dict]]:
    """Collect a terminal sequence and check its response ID."""
    await connection.response.create()
    async with asyncio.timeout(4):
        events = await receive_until(connection, "response.done")
    created = next(event["response"] for event in events if event["type"] == "response.created")
    assert created["id"] == events[-1]["response"]["id"]
    return created["id"], events


def reasoning_summary_provider(*, cancel: bool = False) -> FastAPI:
    """Send a displayable summary alongside non-displayable provider fields."""
    summarized = ProviderTurn(
        (
            sse_chunk({"reasoning_summary": "Checked "}),
            sse_chunk({"reasoning_content": "fixture internal detail", "reasoning_summary": 42}),
            sse_chunk({"reasoning": "fixture separate detail"}),
            sse_chunk({"reasoning_summary": "available options."}),
            sse_chunk({"content": "The next reply plays."}, "stop"),
            sse_chunk({"reasoning_summary": "late fixture summary"}),
        )
    )
    if cancel:
        interrupted = ProviderTurn(
            (sse_chunk({"reasoning_summary": "Cancelled summary."}),),
            heartbeat_tail=True,
        )
        return provider_app(interrupted, summarized)[0]
    return provider_app(summarized)[0]


async def verify_reasoning_summary(connection, *, enabled: bool, cancel: bool = False) -> None:
    """Validate opt-in, cancellation recovery, and separation from spoken output."""
    await receive_until(connection, "session.created", raw=True)
    flag = "session.nvidia.reasoning_events"
    await connection.send(
        {"type": "session.update", "event_id": "bad-summary-flag", "session": {"nvidia": {"reasoning_events": "true"}}}
    )
    error = (await receive_until(connection, "error", raw=True))[-1]["error"]
    assert (error["code"], error["param"], error["event_id"]) == ("invalid_session", flag, "bad-summary-flag")

    patch = {"type": "realtime"}
    if enabled:
        patch["nvidia"] = {"reasoning_events": True}
    await connection.session.update(session=patch)
    session = (await receive_until(connection, "session.updated", raw=True))[-1]["session"]
    if enabled:
        assert session["nvidia"]["reasoning_events"] is True
    else:
        assert "reasoning_events" not in session.get("nvidia", {})
    await connection.session.update(session={"type": "realtime", "nvidia": {"reasoning_events": enabled}})
    await receive_until(connection, "session.updated", raw=True)
    await connection.session.update(session={"type": "realtime", "nvidia": {"reasoning_events": not enabled}})
    assert (await receive_until(connection, "error", raw=True))[-1]["error"][
        "code"
    ] == "unsupported_live_session_update"

    retired_id = None
    retired_reasoning = None
    if cancel:
        await connection.response.create()
        start = await receive_until(connection, "nvidia.reasoning.delta", raw=True)
        assert [event["type"] for event in start] == ["response.created", "nvidia.reasoning.delta"]
        retired_id = start[0]["response"]["id"]
        retired_reasoning = start[-1]["reasoning_id"]
        assert start[-1]["response_id"] == retired_id
        await connection.response.cancel(response_id=retired_id)
        cancelled = await receive_until(connection, "response.done", raw=True)
        assert cancelled[-1]["response"]["status"] == "cancelled"
        assert not any(event["type"].startswith("nvidia.reasoning.") for event in cancelled)

    await connection.response.create()
    events = await receive_until(connection, "response.done", raw=True)
    response = events[-1]["response"]
    assert events[0]["type"] == "response.created"
    assert response["status"] == "completed" and retired_id != response["id"]
    assert response["output"][0]["content"][0]["transcript"] == "The next reply plays."
    assert any(event["type"] == "response.output_audio.delta" for event in events)

    summaries = [event for event in events if event["type"].startswith("nvidia.reasoning.")]
    if not enabled:
        assert not summaries
        return
    assert [event["type"] for event in summaries] == [
        "nvidia.reasoning.delta",
        "nvidia.reasoning.delta",
        "nvidia.reasoning.done",
    ]
    assert [event["delta"] for event in summaries[:-1]] == ["Checked ", "available options."]
    assert all(event["response_id"] == response["id"] for event in summaries)
    reasoning_ids = {event["reasoning_id"] for event in summaries}
    assert len(reasoning_ids) == 1 and retired_reasoning not in reasoning_ids
    assert "delta" not in summaries[-1]


async def verify_disabled_tools(connection) -> None:
    """A violating provider never publishes a disabled tool and the socket recovers."""
    await begin_tool_session(connection, choice="none")
    failed_id, events = await completed_response(connection)
    failure = events[-1]["response"]
    assert failure["status"] == "failed"
    assert failure["status_details"]["error"]["code"] == "provider_tool_policy_violation"
    assert not failure["output"]
    assert not any(event["type"].startswith("response.function_call") for event in events)
    next_id, events = await completed_response(connection)
    assert next_id != failed_id and events[-1]["response"]["status"] == "completed"


async def verify_provider_failure(connection) -> None:
    """Provider diagnostics stay private while the same socket can continue."""
    await begin_tool_session(connection, choice="auto")
    failed_id, events = await completed_response(connection)
    assert _PRIVATE_PROVIDER_MARKER not in json.dumps(events)
    terminal = events[-1]["response"]
    assert terminal["status"] == "failed"
    assert terminal["status_details"]["error"]["code"] == "provider_error"
    next_id, events = await completed_response(connection)
    assert next_id != failed_id and events[-1]["response"]["status"] == "completed"


async def verify_incomplete_provider_stream(connection) -> None:
    """Preserve spoken output but never mark an early provider close complete."""
    await begin_tool_session(connection, choice="auto")
    response_ids = []
    for _ in range(3):
        response_id, events = await completed_response(connection)
        response_ids.append(response_id)
        terminal = events[-1]["response"]
        assert terminal["status"] == "failed"
        assert terminal["status_details"]["error"]["code"] == "provider_stream_incomplete"
        assert [item["type"] for item in terminal["output"]] == ["message"]
        transcripts = [part["transcript"] for item in terminal["output"] for part in item["content"]]
        assert transcripts == [_PARTIAL_REPLY]
        pcm = b"".join(
            base64.b64decode(event["delta"]) for event in events if event["type"] == "response.output_audio.delta"
        )
        assert any(pcm)
        assert not any(event["type"].startswith("response.function_call") for event in events)
    response_id, events = await completed_response(connection)
    assert len({response_id, *response_ids}) == 4
    terminal = events[-1]["response"]
    assert terminal["status"] == "completed"
    assert terminal["output"][0]["content"][0]["transcript"] == "The next turn works."


async def verify_malformed_provider_tools(connection) -> None:
    """Reject each invalid batch and allow a valid empty-JSON call on the same socket."""
    required_tool = {**TOOL, "parameters": {**TOOL["parameters"], "required": ["order_id"]}}
    await begin_tool_session(connection, choice="auto", tools=[required_tool, _NO_ARGUMENT_TOOL])
    for message, has_audio in (
        ("The model reported a tool outcome without a tool call.", True),
        ("The model omitted the tool call arguments.", False),
        ("The model returned an invalid tool index.", False),
    ):
        _, events = await completed_response(connection)
        terminal = events[-1]["response"]
        assert terminal["status"] == "failed"
        error = terminal["status_details"]["error"]
        assert (error["code"], error["message"]) == ("provider_stream_incomplete", message)
        assert all(item["type"] != "function_call" for item in terminal["output"])
        assert not any(event["type"].startswith("response.function_call") for event in events)
        pcm = b"".join(
            base64.b64decode(event["delta"]) for event in events if event["type"] == "response.output_audio.delta"
        )
        assert bool(terminal["output"]) == any(pcm) == has_audio
        if has_audio:
            assert terminal["output"][0]["content"][0]["transcript"] == _PARTIAL_REPLY

    _, events = await completed_response(connection)
    terminal = events[-1]["response"]
    assert terminal["status"] == "completed"
    assert [(item["type"], item["call_id"], item["arguments"]) for item in terminal["output"]] == [
        ("function_call", "lookup", "{}")
    ]
    await connection.conversation.item.create(
        item={"type": "function_call_output", "call_id": "lookup", "output": "{}"}
    )
    _, events = await completed_response(connection)
    terminal = events[-1]["response"]
    assert terminal["status"] == "completed"
    assert [item["type"] for item in terminal["output"]] == ["message"]
    assert terminal["output"][0]["content"][0]["transcript"] == "The next turn works."


async def verify_serial_tools(connection) -> None:
    """A negotiated serial response rejects both calls from a parallel provider batch."""
    await receive_until(connection, "session.created")
    await connection.session.update(session={"type": "realtime", "tools": [TOOL], "parallel_tool_calls": False})
    updated = (await receive_until(connection, "session.updated"))[-1]["session"]
    assert updated["parallel_tool_calls"] is False
    _, events = await completed_response(connection)
    first = events[-1]["response"]
    assert first["status"] == "failed"
    assert first["status_details"]["error"]["code"] == "provider_tool_policy_violation"
    assert not any(event["type"].startswith("response.function_call") for event in events)
    _, events = await completed_response(connection)
    second = events[-1]["response"]
    assert second["status"] == "completed"
    assert [(item["type"], item["call_id"]) for item in second["output"]] == [("function_call", "lookup")]


async def verify_meaningful_output_deadlines(connection) -> None:
    """Heartbeat-only and partial streams fail, while a complete terminal survives a slow close."""
    await begin_tool_session(connection, choice="auto")
    ids = []
    for partial in (False, True):
        response_id, events = await completed_response(connection)
        ids.append(response_id)
        terminal = events[-1]["response"]
        assert terminal["status"] == "failed"
        assert terminal["status_details"]["error"]["code"] == "provider_timeout"
        assert bool(terminal["output"]) == partial
        assert not any(event["type"].startswith("response.function_call") for event in events)
    response_id, events = await completed_response(connection)
    ids.append(response_id)
    terminal = events[-1]["response"]
    assert terminal["status"] == "completed"
    assert [(item["type"], item["call_id"]) for item in terminal["output"]] == [("function_call", "lookup")]
    await connection.conversation.item.create(
        item={"type": "function_call_output", "call_id": "lookup", "output": "{}"}
    )
    response_id, events = await completed_response(connection)
    ids.append(response_id)
    assert events[-1]["response"]["status"] == "completed"
    assert len(set(ids)) == 4


async def verify_invalid_model_text(connection, requests: list[dict]) -> None:
    """Reject invalid text before it can persist in the provider's session or history."""
    await receive_until(connection, "session.created")
    bad_schema = {"type": "object", "properties": {"query": {"type": "string", "description": "\ud800"}}}
    for invalid in (
        {"instructions": "\ud800"},
        {"tools": [{**TOOL, "description": "\ud800"}]},
        {"tools": [{**TOOL, "parameters": bad_schema}]},
    ):
        await connection.send({"type": "session.update", "event_id": "bad-session", "session": invalid})
        event = await connection.recv()
        assert event.type == "error"
        assert (event.error.code, event.error.event_id) == ("invalid_session", "bad-session")

    instruction = "Répondez brièvement."
    description = "Chercher une réservation."
    await connection.session.update(
        session={"type": "realtime", "instructions": instruction, "tools": [{**TOOL, "description": description}]}
    )
    await receive_until(connection, "session.updated")

    await connection.send(
        {
            "type": "conversation.item.create",
            "event_id": "bad-text",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "\ud800"}]},
        }
    )
    event = await connection.recv()
    assert event.type == "error"
    assert (event.error.code, event.error.param, event.error.event_id) == ("invalid_item", "item.content", "bad-text")

    prompt = "Où est ma réservation ? 🌍"
    await connection.conversation.item.create(
        item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": prompt}]}
    )
    _, events = await completed_response(connection)
    assert events[-1]["response"]["status"] == "completed"
    assert len(requests) == 1
    messages = requests[0]["messages"]
    assert [message["content"] for message in messages if message["role"] == "user"] == [prompt]
    assert any(instruction in message["content"] for message in messages if message["role"] == "system")
    assert any(tool.get("function", {}).get("description") == description for tool in requests[0]["tools"])
