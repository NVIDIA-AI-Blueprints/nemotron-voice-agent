# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deployment authentication for the Realtime WebSocket (``WS /v1/realtime``).

``REALTIME_API_KEY`` is a deployment master key. When it is set, a client must send it as
``Authorization: Bearer <key>``, which is what the OpenAI SDKs do. When it is unset the endpoint stays open, for
unauthenticated local development only. The key never reaches a browser: a browser cannot set that header, so
browser clients need a trusted proxy that adds it.
"""

from __future__ import annotations

import hmac
import os
from collections.abc import Mapping


class RealtimeAuthenticationError(ValueError):
    """A Realtime credential is absent, malformed, or wrong."""


def configured_realtime_api_key() -> str | None:
    """Return the configured master key, or ``None`` for local-development mode."""
    return os.getenv("REALTIME_API_KEY", "").strip() or None


def _bearer_credential(headers: Mapping[str, str]) -> str | None:
    raw = headers.get("authorization")
    if raw is None:
        return None
    parts = raw.strip().split()
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        raise RealtimeAuthenticationError("Invalid Realtime authorization header")
    return parts[1]


def authenticate_realtime_websocket(headers: Mapping[str, str], *, api_key: str | None = None) -> bool:
    """Authenticate one WebSocket handshake.

    Returns whether authentication is enabled. Raises :class:`RealtimeAuthenticationError` when it is enabled and
    the handshake carries no valid master key.
    """
    configured = configured_realtime_api_key() if api_key is None else api_key
    if not configured:
        return False
    credential = _bearer_credential(headers)
    if not credential:
        raise RealtimeAuthenticationError("A Realtime credential is required")
    if not hmac.compare_digest(credential.encode("utf-8"), configured.encode("utf-8")):
        raise RealtimeAuthenticationError("Invalid Realtime credential")
    return True
