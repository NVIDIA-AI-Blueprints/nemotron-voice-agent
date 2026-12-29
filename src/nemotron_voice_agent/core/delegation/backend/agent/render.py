# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the LLM Agent's model conductor messages."""

from __future__ import annotations

import json

from ..conductor_context import context
from ..port import ConductorInput


def round_input(given: ConductorInput) -> dict:
    """Present one current decision's requests, eligible targets, and relevant history."""
    return _message(context(given))


def historical_input(message: dict) -> dict:
    """Keep earlier requests and conversation separate from the current work and targets."""
    data = json.loads(message["content"][0]["text"])
    history = {"historical_requests": data["new_requests"]}
    for key in ("conversation", "previous_backend_replies"):
        if data.get(key):
            history[key] = data[key]
    return _message(history)


def _message(data: dict) -> dict:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
