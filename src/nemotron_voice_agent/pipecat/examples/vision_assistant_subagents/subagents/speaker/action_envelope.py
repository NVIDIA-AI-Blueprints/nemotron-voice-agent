# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Speaker turn-action vocabulary and deterministic session guardrails."""

from __future__ import annotations

import json
from typing import Any

TURN_ACTIONS = frozenset({"respond", "think", "analyze_attachment", "capture_highres", "clarify"})
MEDIA_ACTIONS = frozenset({"none", "new", "rerun"})


def _one_of(value: Any, allowed: frozenset[str], default: str) -> str:
    """Return the normalized value when it is one of ``allowed``, else ``default``."""
    candidate = str(value or default).strip().lower()
    return candidate if candidate in allowed else default


def normalize_media_analysis_action(value: Any) -> str:
    """Coerce a media-analysis action to a known value, defaulting to ``none``."""
    return _one_of(value, MEDIA_ACTIONS, "none")


def normalize_turn_action(value: Any) -> str:
    """Coerce a turn action to a known value, or ``""`` when unrecognized."""
    return _one_of(value, TURN_ACTIONS, "")


def apply_decision_guardrails(
    raw_action: Any,
    raw_media_action: Any,
    *,
    camera_on: bool,
    upload_available: bool,
    upload_pending: bool,
) -> tuple[str, str, bool]:
    """Validate and enforce deterministic session guardrails on a text-decision result.

    Returns ``(turn_action, media_analysis_action, missing_upload)``.
    """
    action = normalize_turn_action(raw_action) or "respond"
    media_action = normalize_media_analysis_action(raw_media_action)
    if action == "analyze_attachment" and not upload_available:
        return "clarify", "none", True
    if action == "capture_highres" and not camera_on:
        return "respond", "none", False
    if action == "analyze_attachment":
        if upload_pending:
            media_action = "new"
        elif media_action not in {"new", "rerun"}:
            media_action = "rerun"
        return action, media_action, False
    return action, "none", False


def parse_fallback_envelope(
    raw_text: str,
    *,
    transcript: str,
    camera_on: bool,
    upload_available: bool,
    upload_pending: bool,
    missing_upload_response: str = "",
) -> tuple[str, str, str, str]:
    """Parse a JSON fallback action envelope when ``text-decisions`` is unavailable.

    Returns ``(spoken_response, turn_action, media_analysis_action, query)``.
    """
    try:
        payload = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        payload = None
    if not isinstance(payload, dict):
        return raw_text.strip(), "respond", "none", transcript

    spoken = str(payload.get("response") or "").strip()
    action, media_action, missing_upload = apply_decision_guardrails(
        payload.get("turn_action"),
        payload.get("media_analysis_action"),
        camera_on=camera_on,
        upload_available=upload_available,
        upload_pending=upload_pending,
    )
    if missing_upload:
        return missing_upload_response or spoken, "clarify", "none", transcript
    if action == "analyze_attachment":
        query = str(payload.get("media_analysis_prompt") or "").strip() or transcript
    elif action == "capture_highres":
        query = str(payload.get("highres_query") or "").strip() or transcript
    else:
        query = transcript
    return spoken, action, media_action, query
