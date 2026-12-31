# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Realtime event envelopes and client-visible protocol errors."""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass
from typing import Any

_MAX_EVENT_ID_LENGTH = 512


def server_event(event_type: str, **payload: Any) -> dict[str, Any]:
    """Build a server event with its own unique ID."""
    return {**payload, "event_id": f"evt_{uuid.uuid4().hex}", "type": event_type}


def ga_item_events(event: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    """Translate an item creation into the GA item lifecycle."""
    if event["type"] != "conversation.item.created":
        return (event,)
    item = event["item"]
    added = {**event, "type": "conversation.item.added"}
    if item.get("status") == "in_progress":
        return (added,)
    return (added, server_event("conversation.item.done", item=item))


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"Non-finite JSON number {value}")


def _parse_finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _reject_nonfinite(value)
    return number


def parse_client_event(data: str | bytes) -> dict[str, Any]:
    """Decode a UTF-8 JSON event and validate its correlation ID and type."""
    try:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
    except UnicodeDecodeError as exc:
        raise RealtimeProtocolError("Expected a UTF-8 JSON event", "invalid_frame") from exc
    try:
        message = json.loads(text, parse_constant=_reject_nonfinite, parse_float=_parse_finite_float)
    except (ValueError, RecursionError) as exc:
        raise RealtimeProtocolError("Invalid JSON", "invalid_json") from exc
    if not isinstance(message, dict):
        raise RealtimeProtocolError("Event must be a JSON object", "invalid_event")
    event_id = message.get("event_id")
    if event_id is not None and (not isinstance(event_id, str) or len(event_id) > _MAX_EVENT_ID_LENGTH):
        raise RealtimeProtocolError(
            f"event_id must be a string of up to {_MAX_EVENT_ID_LENGTH} characters",
            "invalid_event",
            param="event_id",
        )
    event_type = message.get("type")
    if not isinstance(event_type, str) or not event_type:
        raise RealtimeProtocolError("Missing event type", "missing_type", param="type", event_id=event_id)
    return message


def validate_utf8_text(text: str, *, code: str, param: str) -> str:
    """Reject JSON-escaped characters that cannot be encoded for a provider."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise RealtimeProtocolError(f"{param} must contain valid UTF-8 text", code, param=param) from exc
    return text


@dataclass(slots=True)
class RealtimeProtocolError(ValueError):
    """A client-visible Realtime protocol failure.

    ``event_id`` is the optional ID of the client event that failed.  The
    generated server event always receives its own independent ID.
    """

    message: str
    code: str
    param: str | None = None
    event_id: str | None = None
    error_type: str = "invalid_request_error"

    def __post_init__(self) -> None:
        """Initialize the inherited exception message."""
        ValueError.__init__(self, self.message)

    def to_event(self) -> dict[str, Any]:
        """Return the ``error`` server event for this failure."""
        error: dict[str, Any] = {
            "type": self.error_type,
            "code": self.code,
            "message": self.message,
        }
        if self.param is not None:
            error["param"] = self.param
        if self.event_id is not None:
            error["event_id"] = self.event_id
        return server_event("error", error=error)

    def with_event_id(self, event_id: str | None) -> RealtimeProtocolError:
        """Copy the error with the client event ID that caused it."""
        return RealtimeProtocolError(
            message=self.message,
            code=self.code,
            param=self.param,
            event_id=event_id,
            error_type=self.error_type,
        )
