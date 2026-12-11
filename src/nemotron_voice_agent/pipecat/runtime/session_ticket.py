# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Encrypted, self-contained session tickets.

``POST /api/session-config`` validates a session config once and returns a ticket that
carries the sanitized config and a server-chosen session id. The client presents the ticket
when it opens the WebRTC offer or WebSocket, so whichever uvicorn worker (or replica)
receives that request can rebuild the session without any state shared with the worker that
issued it. The key must therefore be shared: ``SESSION_TICKET_SECRET`` across replicas, and a
key generated before the workers are spawned for one host.

The ticket is encrypted as well as authenticated. It travels in a WebSocket URL, which servers
and proxies log, and the config can hold a custom prompt, so it must not be readable there.

Ticket format: ``Fernet(zlib(json{sid, cfg, exp}))``, a URL-safe base64 token.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
import uuid
import zlib
from dataclasses import dataclass

from cryptography.fernet import Fernet, InvalidToken

SECRET_ENV = "SESSION_TICKET_SECRET"
TICKET_TTL_SECS = 120
# Tickets travel in a URL query string; stay under common 8 KB request-line limits.
MAX_TICKET_CHARS = 6000
_MAX_DECOMPRESSED_BYTES = 256 * 1024

_process_secret: bytes | None = None


class TicketError(ValueError):
    """The ticket could not be issued or redeemed; the text is safe to show the client."""


@dataclass(frozen=True)
class SessionTicket:
    """A redeemed (or freshly issued) ticket's contents."""

    session_id: str
    config: dict


def share_secret_with_workers() -> None:
    """Export a key to the environment so forked uvicorn workers inherit it; an empty value counts as unset."""
    if not os.environ.get(SECRET_ENV):
        os.environ[SECRET_ENV] = secrets.token_hex(32)


def _secret() -> bytes:
    global _process_secret
    configured = os.environ.get(SECRET_ENV, "")
    if configured:
        return configured.encode()
    if _process_secret is None:
        _process_secret = secrets.token_bytes(32)
    return _process_secret


def _fernet() -> Fernet:
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(_secret()).digest()))


def _too_large() -> TicketError:
    return TicketError("Session config is too large to start a session; shorten the prompt or its overrides")


def issue(config: dict, *, ttl_secs: int = TICKET_TTL_SECS, now: float | None = None) -> tuple[str, SessionTicket]:
    """Return ``(token, ticket)`` for a sanitized ``config``, with a new session id."""
    session_id = uuid.uuid4().hex[:12]
    body = {"sid": session_id, "cfg": config, "exp": int(now if now is not None else time.time()) + ttl_secs}
    raw = json.dumps(body, separators=(",", ":")).encode()
    if len(raw) > _MAX_DECOMPRESSED_BYTES:  # redemption bounds the same size, so a larger ticket could never start
        raise _too_large()
    token = _fernet().encrypt(zlib.compress(raw)).decode("ascii")
    if len(token) > MAX_TICKET_CHARS:
        raise _too_large()
    return token, SessionTicket(session_id, config)


def redeem(token: str, *, now: float | None = None) -> SessionTicket:
    """Verify ``token`` and return its session; raise :class:`TicketError` if invalid or expired."""
    try:
        encoded = token.encode("ascii")
        if base64.urlsafe_b64encode(base64.urlsafe_b64decode(encoded)) != encoded:  # the decoder skips trailing junk
            raise ValueError("ticket is not in canonical form")
        compressed = _fernet().decrypt(encoded)
        decompressor = zlib.decompressobj()
        raw = decompressor.decompress(compressed, _MAX_DECOMPRESSED_BYTES)
        if decompressor.unconsumed_tail:
            raise ValueError("ticket body exceeds the size limit")
        body = json.loads(raw)
    except (InvalidToken, zlib.error, ValueError) as exc:
        raise TicketError("Invalid session ticket") from exc
    if not isinstance(body, dict) or not isinstance(body.get("cfg"), dict) or not isinstance(body.get("sid"), str):
        raise TicketError("Invalid session ticket")
    if (now if now is not None else time.time()) > float(body.get("exp", 0)):
        raise TicketError("Session ticket expired; start the session again")
    return SessionTicket(body["sid"], body["cfg"])
