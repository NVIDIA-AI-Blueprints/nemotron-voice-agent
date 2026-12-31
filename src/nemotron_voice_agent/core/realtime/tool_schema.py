# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation of client-executed Realtime function schemas."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError

MAX_CLIENT_TOOLS = 128
MAX_CLIENT_TOOLS_JSON_BYTES = 256 * 1024
MAX_CLIENT_TOOL_OUTPUT_BYTES = 1024 * 1024
_TOOL_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def normalize_client_tools(raw: Any) -> list[dict[str, Any]]:
    """Return validated flat Realtime function schemas, preserving provider parameters."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("session.tools must be an array")
    if len(raw) > MAX_CLIENT_TOOLS:
        raise ValueError(f"session.tools supports at most {MAX_CLIENT_TOOLS} tools")
    try:
        encoded = json.dumps(raw, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("session.tools must contain valid UTF-8 JSON values") from exc
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("session.tools must contain valid JSON values") from exc
    if len(encoded) > MAX_CLIENT_TOOLS_JSON_BYTES:
        raise ValueError(f"session.tools exceeds {MAX_CLIENT_TOOLS_JSON_BYTES} bytes")

    tools = []
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        param = f"session.tools[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{param} must be an object")
        if entry.get("type") != "function":
            raise ValueError(f"{param}.type must be 'function'")
        spec = entry.get("function", entry)
        if not isinstance(spec, dict):
            raise ValueError(f"{param}.function must be an object")
        name = spec.get("name")
        if not isinstance(name, str) or not _TOOL_NAME_RE.fullmatch(name):
            raise ValueError(f"{param}.name must match {_TOOL_NAME_RE.pattern}")
        if name in seen:
            raise ValueError(f"{param}.name {name!r} is registered more than once")
        seen.add(name)
        parameters = spec.get("parameters")
        if parameters is None:
            parameters = {"type": "object", "properties": {}}
        if not isinstance(parameters, dict) or parameters.get("type", "object") != "object":
            raise ValueError(f"{param}.parameters must be an object JSON Schema")
        required = parameters.get("required", [])
        if not isinstance(required, list) or not all(isinstance(field, str) for field in required):
            spec_param = f"{param}.function" if "function" in entry else param
            required_param = f"{spec_param}.parameters.required"
            raise RealtimeProtocolError(
                f"{required_param} must be an array of strings", "invalid_session", param=required_param
            )
        tool = {"type": "function", "name": name, "parameters": copy.deepcopy(parameters)}
        description = spec.get("description")
        if description is not None:
            if not isinstance(description, str):
                raise ValueError(f"{param}.description must be a string")
            tool["description"] = description
        tools.append(tool)
    return tools
