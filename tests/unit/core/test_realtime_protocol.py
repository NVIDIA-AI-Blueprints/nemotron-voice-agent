# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wire protocol checks shared by Realtime runtimes."""

import pytest

from nemotron_voice_agent.core.realtime.events import prefers_beta_dialect, socket_events
from nemotron_voice_agent.core.realtime.protocol import (
    RealtimeProtocolError,
    ga_item_events,
    parse_client_event,
    server_event,
)


def test_server_error_has_its_own_id() -> None:
    """The outer ID identifies the error and the inner ID identifies the request."""
    with pytest.raises(RealtimeProtocolError) as raised:
        parse_client_event('{"event_id":"client-1"}')
    response = raised.value.to_event()
    assert response["type"] == "error"
    assert response["event_id"] != "client-1"
    assert response["error"]["event_id"] == "client-1"
    assert response["error"]["param"] == "type"


@pytest.mark.parametrize(
    "text", ['{"type":"x","temperature":NaN}', '{"type":"x","value":Infinity}', '{"type":"x","value":1e999}']
)
def test_nonfinite_numbers_are_invalid_json(text: str) -> None:
    """The wire decoder rejects the JSON parser's permissive numeric extensions."""
    with pytest.raises(RealtimeProtocolError, match="Invalid JSON"):
        parse_client_event(text)


@pytest.mark.parametrize("status", ["in_progress", "completed"])
def test_ga_item_events(status: str) -> None:
    """A finalized client item is acknowledged without waiting for a server response."""
    item = {"id": "item-1", "type": "function_call_output", "status": status}
    created = server_event("conversation.item.created", item=item, previous_item_id=None)
    events = ga_item_events(created)
    assert events[0] == {**created, "type": "conversation.item.added"}
    if status == "completed":
        assert len(events) == 2
        assert events[1]["type"] == "conversation.item.done"
        assert events[1]["item"] == item
        assert events[1]["event_id"] != events[0]["event_id"]
    else:
        assert len(events) == 1


@pytest.mark.parametrize(
    ("headers", "beta"),
    [
        ({"sec-websocket-protocol": "realtime"}, False),
        ({"sec-websocket-protocol": "realtime,openai-beta.realtime-v1"}, True),
        ({"openai-beta": "realtime=v1"}, True),
    ],
)
def test_beta_dialect_is_explicit(headers: dict[str, str], beta: bool) -> None:
    """Both WebSocket beta selectors use the same dialect."""
    assert prefers_beta_dialect(headers) is beta


@pytest.mark.parametrize(("modality", "payload"), [("audio", {"transcript": "Ready."}), ("text", {"text": "Ready."})])
def test_beta_translates_assistant_output_inside_item_and_response(modality: str, payload: dict) -> None:
    """Translate completed messages for Beta without modifying the canonical GA snapshot."""
    item = {
        "id": "item-1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": f"output_{modality}", **payload}],
    }
    call = {"id": "item-2", "type": "function_call", "call_id": "call-1", "name": "do_work", "arguments": "{}"}
    item_done = server_event("response.output_item.done", response_id="resp-1", output_index=0, item=item)
    done = server_event(
        "response.done",
        response={"id": "resp-1", "object": "realtime.response", "status": "completed", "output": [item, call]},
    )

    beta_item = socket_events(item_done, beta=True)[0]["item"]
    beta_output = socket_events(done, beta=True)[0]["response"]["output"]
    assert beta_item["content"] == [{"type": modality, **payload}]
    assert beta_output == [beta_item, call]
    assert socket_events(item_done, beta=False)[0]["item"]["content"] == [{"type": f"output_{modality}", **payload}]
    assert socket_events(done, beta=False)[0] == done
