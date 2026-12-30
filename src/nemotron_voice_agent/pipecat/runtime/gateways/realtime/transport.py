# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Realtime transport factory (FastAPI WS + RealtimeFrameSerializer)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger
from pipecat.observers.base_observer import BaseObserver
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from nemotron_voice_agent.pipecat.runtime.gateways.realtime.events import BETA_EVENT_ALIASES
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.observer import RealtimeLifecycleObserver
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.serializer import RealtimeFrameSerializer
from nemotron_voice_agent.pipecat.runtime.utils import parse_env_int

# Longest wait for the close handshake of a client that stopped reading.
_CLOSE_TIMEOUT_SECS = 1.0


def _prefers_beta_event_names(websocket: WebSocket) -> bool:
    """Return whether the browser client explicitly requested the beta dialect."""
    protocols = websocket.headers.get("sec-websocket-protocol") or ""
    return any(token.strip() == "openai-beta.realtime-v1" for token in protocols.split(","))


def create_realtime_transport(
    websocket: WebSocket,
    *,
    session_view: dict[str, Any] | None = None,
    runtime_config: dict[str, Any] | None = None,
) -> FastAPIWebsocketTransport:
    """Build a FastAPI WebSocket transport that speaks Realtime JSON."""
    serializer = RealtimeFrameSerializer(
        session_view=session_view,
        runtime_config=runtime_config,
    )
    emit_lock = asyncio.Lock()
    beta_event_names = _prefers_beta_event_names(websocket)
    params = FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_in_sample_rate=16000,
        audio_out_enabled=True,
        audio_out_sample_rate=16000,
        audio_out_10ms_chunks=parse_env_int("AUDIO_OUT_10MS_CHUNKS", 10),
        add_wav_header=False,
        serializer=serializer,
    )
    stalled = False

    async def _close_stalled_client() -> None:
        try:
            async with asyncio.timeout(_CLOSE_TIMEOUT_SECS):
                await websocket.close(code=1011, reason="client stopped reading")
        except (TimeoutError, RuntimeError, WebSocketDisconnect) as exc:
            logger.debug(f"Realtime close of a stalled client did not finish cleanly: {exc!r}")

    async def _emit(event: dict[str, Any]) -> None:
        # ``emit_with_aliases`` calls us with canonical then beta payloads.
        # Select exactly one dialect so GA clients never receive legacy events
        # and beta clients never receive duplicate audio.
        nonlocal stalled
        event_type = event.get("type")
        if beta_event_names and event_type in BETA_EVENT_ALIASES:
            return
        if not beta_event_names and event_type in BETA_EVENT_ALIASES.values():
            return
        try:
            async with emit_lock:
                # Checked under the lock so sends queued behind a stalled send do not each wait again.
                if stalled:
                    return
                # Same limit that Pipecat applies to each normal audio write.
                async with asyncio.timeout(params.audio_out_write_timeout_secs):
                    await websocket.send_text(json.dumps(event, default=str))
        except TimeoutError:
            stalled = True
            logger.warning(
                f"Realtime send did not finish within {params.audio_out_write_timeout_secs}s "
                f"(event={event_type}); the client stopped reading, closing the connection"
            )
            await _close_stalled_client()
        except (RuntimeError, WebSocketDisconnect) as exc:
            logger.debug(f"Realtime emit skipped; websocket closed: {exc}")

    serializer.set_emit(_emit)

    transport = FastAPIWebsocketTransport(websocket=websocket, params=params)
    transport._realtime_serializer = serializer  # type: ignore[attr-defined]

    @transport.event_handler("on_client_disconnected")
    async def _shutdown_realtime_on_disconnect(_transport, _client) -> None:  # noqa: ARG001
        shutdown_realtime_transport(transport)

    return transport


def realtime_lifecycle_observer(transport: Any) -> BaseObserver | None:
    """Return a Realtime lifecycle observer when ``transport`` is Realtime-backed."""
    existing = getattr(transport, "_realtime_observer", None)
    if isinstance(existing, RealtimeLifecycleObserver):
        return existing
    serializer = getattr(transport, "_realtime_serializer", None)
    if not isinstance(serializer, RealtimeFrameSerializer) or serializer.emit is None:
        return None
    observer = RealtimeLifecycleObserver(
        emit=serializer.emit,
        conversation=serializer.conversation,
        flush_output_audio=serializer.flush_output_audio,
        discard_output_audio=serializer.discard_output_audio,
    )
    serializer.set_on_response_cancel(observer.on_response_cancelled)
    serializer.set_response_telemetry_provider(observer.take_response_telemetry)
    transport._realtime_observer = observer  # type: ignore[attr-defined]
    return observer


def shutdown_realtime_transport(transport: Any) -> None:
    """Cancel deferred Realtime observer work on session teardown."""
    observer = getattr(transport, "_realtime_observer", None)
    if isinstance(observer, RealtimeLifecycleObserver):
        observer.shutdown()
