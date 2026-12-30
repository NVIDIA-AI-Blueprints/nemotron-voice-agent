# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation for commands shared across Realtime runtimes."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from typing import Any

from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError, validate_utf8_text

MAX_AUDIO_BYTES = 1_920_000
_MAX_AUDIO_ENCODED = ((MAX_AUDIO_BYTES + 2) // 3) * 4


def decode_pcm_audio(raw: object, *, param: str = "audio") -> bytes:
    """Validate and decode bounded PCM16 in a WebSocket event."""
    if not isinstance(raw, str) or not raw:
        raise RealtimeProtocolError("audio must be a non-empty base64 string", "invalid_audio", param)
    if len(raw) > _MAX_AUDIO_ENCODED:
        raise RealtimeProtocolError("Audio payload too large", "input_buffer_overflow", param)
    try:
        pcm = base64.b64decode(raw, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise RealtimeProtocolError("audio must be valid base64", "invalid_audio", param) from exc
    if not pcm or len(pcm) % 2:
        raise RealtimeProtocolError("PCM16 audio must contain an even number of bytes", "invalid_audio", param)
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


@dataclass(frozen=True)
class MessageItem:
    """Validated client history, with audio bytes kept out of item acknowledgments."""

    role: str
    content: str | bytes
    transcript: str | None = None

    def wire_item(self) -> dict[str, Any]:
        """Build a public conversation message record."""
        if isinstance(self.content, bytes):
            part = {"type": "input_audio", "transcript": self.transcript}
        else:
            part = {"type": "output_text" if self.role == "assistant" else "input_text", "text": self.content}
        return {"type": "message", "role": self.role, "content": [part]}


def parse_message_item(item: dict[str, Any], *, allow_audio: bool = False) -> MessageItem:
    """Validate a complete user or assistant history item before it is appended."""
    role = item.get("role", "user")
    if item.get("type", "message") != "message" or role not in ("user", "assistant"):
        raise RealtimeProtocolError(
            "Only user and assistant messages and function outputs are supported", "unsupported_item", "item"
        )
    content = item.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        if (
            role == "user"
            and len(content) == 1
            and isinstance(content[0], dict)
            and content[0].get("type") == "input_audio"
        ):
            if not allow_audio:
                raise RealtimeProtocolError(
                    "This session does not support audio history", "unsupported_item", "item.content"
                )
            transcript = content[0].get("transcript")
            param = "item.content[0].transcript"
            if transcript is not None:
                if not isinstance(transcript, str):
                    raise RealtimeProtocolError("Audio transcript must be text", "invalid_item", param)
                validate_utf8_text(transcript, code="invalid_item", param=param)
            return MessageItem(
                role, decode_pcm_audio(content[0].get("audio"), param="item.content[0].audio"), transcript
            )

        text_types = ("output_text", "input_text", "text") if role == "assistant" else ("input_text", "text")
        if any(
            not isinstance(part, dict) or part.get("type") not in text_types or not isinstance(part.get("text"), str)
            for part in content
        ):
            raise RealtimeProtocolError(
                "Message parts do not match the supported role and content", "invalid_item", "item.content"
            )
        text = "".join(part["text"] for part in content)
    else:
        text = ""
    if not text.strip():
        raise RealtimeProtocolError("Message item requires non-empty text", "invalid_item", "item.content")
    return MessageItem(role, validate_utf8_text(text, code="invalid_item", param="item.content"))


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
