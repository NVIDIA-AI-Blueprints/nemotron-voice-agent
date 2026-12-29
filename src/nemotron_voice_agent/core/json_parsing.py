# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared, defensive JSON extraction for model responses."""

from __future__ import annotations

import json
import re
from typing import Any, TypeGuard


def is_utf8_text(value: object) -> TypeGuard[str]:
    """Whether a decoded value can be encoded as UTF-8 text."""
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first balanced JSON object from model text, tolerating code fences.

    Returns an empty dict when no parseable object is present, so callers can fall
    back to treating the raw text as plain output.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return {}
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    decoder = json.JSONDecoder()
    start = cleaned.find("{")
    while start != -1:
        try:
            payload, _ = decoder.raw_decode(cleaned[start:])
        except (ValueError, TypeError):
            start = cleaned.find("{", start + 1)
            continue
        if isinstance(payload, dict):
            return payload
        start = cleaned.find("{", start + 1)
    return {}


def _object_end(text: str, start: int) -> int | None:
    """Find the closing brace even if an object's syntax is invalid."""
    depth = 0
    quoted = escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def terminal_json_object(
    text: str, *, allow_prefix: bool = False, strict: bool = True, allow_incomplete: bool = False
) -> str | None:
    """Find the final JSON object, optionally fenced, prefaced, or malformed."""
    cleaned = text.rstrip()
    body, separator, closing = cleaned.rpartition("\n")
    fenced = bool(separator and closing.strip() == "```")
    if fenced:
        cleaned = body.rstrip()
    if not allow_incomplete and not cleaned.endswith("}"):
        return None
    decoder = json.JSONDecoder(strict=strict)
    candidate = None
    start = cleaned.find("{")
    while start != -1:
        try:
            _, end = decoder.raw_decode(cleaned, start)
        except (ValueError, RecursionError) as error:
            after_open = cleaned[start + 1 :].lstrip()
            if after_open and not after_open.startswith('"'):
                start = cleaned.find("{", start + 1)
                continue
            end = _object_end(cleaned, start)
            if allow_incomplete and candidate is None and (end is None or end == len(cleaned)):
                candidate = start
            if isinstance(error, json.JSONDecodeError) and error.pos < len(cleaned):
                reopened = cleaned.rfind("{", start + 1, error.pos)
                start = cleaned.find("{", reopened if reopened != -1 else max(start + 1, error.pos))
                continue
            if end is None:
                break
        else:
            if end == len(cleaned):
                candidate = start
                break
        start = cleaned.find("{", end)
    if candidate is None:
        return None
    prefix = cleaned[:candidate].strip()
    if fenced:
        opener = prefix.rsplit("\n", 1)[-1].strip() if allow_prefix else prefix
        return cleaned[candidate:] if opener.lower() in ("```", "```json") else None
    return cleaned[candidate:] if allow_prefix or not prefix else None
