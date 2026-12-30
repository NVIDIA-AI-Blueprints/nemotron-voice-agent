# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation for commands shared across Realtime runtimes."""

from __future__ import annotations

import base64
import binascii
from typing import Any

from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError, validate_utf8_text

MAX_AUDIO_BYTES = 1_920_000
_MAX_AUDIO_ENCODED = ((MAX_AUDIO_BYTES + 2) // 3) * 4


def decode_audio_append(raw: object) -> bytes:
    """Validate and decode one PCM16 WebSocket audio event."""
    if not isinstance(raw, str) or not raw:
        raise RealtimeProtocolError("audio must be a non-empty base64 string", "invalid_audio", "audio")
    if len(raw) > _MAX_AUDIO_ENCODED:
        raise RealtimeProtocolError("Audio append payload too large", "input_buffer_overflow", "audio")
    try:
        pcm = base64.b64decode(raw, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise RealtimeProtocolError("audio must be valid base64", "invalid_audio", "audio") from exc
    if not pcm or len(pcm) % 2:
        raise RealtimeProtocolError("PCM16 audio must contain an even number of bytes", "invalid_audio", "audio")
    return pcm


def function_call_output(item: dict[str, Any]) -> tuple[str, str]:
    """Read a client function result without altering its exact UTF-8 text."""
    call_id, output = item.get("call_id"), item.get("output")
    if not isinstance(call_id, str) or not call_id:
        raise RealtimeProtocolError("function_call_output requires call_id", "invalid_item", "item.call_id")
    if not isinstance(output, str):
        raise RealtimeProtocolError("function_call_output requires a string output", "invalid_item", "item.output")
    return call_id, output


def item_to_append(message: dict[str, Any]) -> dict[str, Any]:
    """Read a conversation item and reject placement this gateway cannot apply."""
    item = message.get("item")
    if not isinstance(item, dict):
        raise RealtimeProtocolError("conversation.item.create requires an item object", "invalid_item", "item")
    if message.get("previous_item_id") is not None:
        raise RealtimeProtocolError(
            "Conversation items can only be appended. Omit previous_item_id.", "unsupported_item", "previous_item_id"
        )
    return item


def user_item_text(item: dict[str, Any]) -> str:
    """Read the text content of a user message."""
    if item.get("type", "message") != "message" or item.get("role", "user") != "user":
        raise RealtimeProtocolError("Only user messages and function outputs are supported", "unsupported_item", "item")
    content = item.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = []
        for part in content:
            if (
                not isinstance(part, dict)
                or not isinstance(part.get("text"), str)
                or part.get("type") not in ("input_text", "text")
            ):
                raise RealtimeProtocolError(
                    "User item content must contain only text parts", "invalid_item", "item.content"
                )
            parts.append(part["text"])
        text = "".join(parts)
    else:
        text = ""
    if not text.strip():
        raise RealtimeProtocolError("User item requires non-empty text", "invalid_item", "item.content")
    return validate_utf8_text(text, code="invalid_item", param="item.content")


def validate_response_create(message: dict[str, Any]) -> None:
    """Accept an empty response config and reject unimplemented overrides."""
    if message.get("response") not in (None, {}):
        raise RealtimeProtocolError(
            "Response overrides are unsupported; use session-level configuration",
            "unsupported_response_override",
            "response",
        )


def response_cancel_id(message: dict[str, Any]) -> str | None:
    """Read the optional response ID without treating a malformed ID as omitted."""
    response_id = message.get("response_id")
    if response_id is None:
        return None
    if not isinstance(response_id, str) or not response_id.strip():
        raise RealtimeProtocolError("response_id must be a non-empty string", "invalid_value", "response_id")
    return response_id


def audio_truncate(message: dict[str, Any]) -> tuple[str, int]:
    """Read a request to shorten the single audio part of an assistant item."""
    item_id = message.get("item_id")
    if not isinstance(item_id, str) or not item_id:
        raise RealtimeProtocolError("Truncation requires an item ID", "invalid_truncate", "item_id")
    index = message.get("content_index")
    if type(index) is not int or index != 0:
        raise RealtimeProtocolError("Audio content_index must be 0", "invalid_truncate", "content_index")
    end_ms = message.get("audio_end_ms")
    if type(end_ms) is not int or end_ms < 0:
        raise RealtimeProtocolError("audio_end_ms must be a nonnegative integer", "invalid_truncate", "audio_end_ms")
    return item_id, end_ms
