# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""WebSocket gateway for ``WS /v1/realtime`` (session lifecycle → pipeline handoff)."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger

from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError, parse_client_event
from nemotron_voice_agent.core.realtime.websocket import receive_client_message
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.events import (
    CLIENT_SESSION_UPDATE,
    SERVER_SESSION_CREATED,
    SERVER_SESSION_UPDATED,
    error_event,
    server_event,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.session import (
    DEFAULT_PIPELINE_MODE,
    DEFAULT_PROMPT_KEY,
    RealtimeSession,
    map_session_update_to_flat_config,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.voice import resolve_realtime_tts_voice, tts_routing_changed
from nemotron_voice_agent.pipecat.runtime.service_readiness import ServiceNotReadyError
from nemotron_voice_agent.pipecat.runtime.utils import parse_env_int

SanitizeFn = Callable[..., dict[str, Any]]
EnsureReadyFn = Callable[[dict[str, Any]], Awaitable[None]]
StartBotFn = Callable[[WebSocket, dict[str, Any], dict[str, Any]], Awaitable[None]]
ResolveSessionPromptFn = Callable[[dict[str, Any]], tuple[str | None, list[str]]]
ClientToolsValidationFn = Callable[[dict[str, Any]], None]

# Pre-handoff: disconnect idle / abusive clients before session.update succeeds.
_DEFAULT_SESSION_UPDATE_TIMEOUT_SECS = 60
_DEFAULT_MAX_REJECTED_EVENTS = 32


def _select_realtime_subprotocol(websocket: WebSocket) -> str | None:
    """Echo a negotiated ``Sec-WebSocket-Protocol`` so browser clients can connect.

    Prefer ``realtime`` when offered; otherwise echo the first non-meta token.
    """
    protocols = websocket.headers.get("sec-websocket-protocol") or ""
    parts = [p.strip() for p in protocols.split(",") if p.strip()]
    if not parts:
        return None
    if "realtime" in parts:
        return "realtime"
    for part in parts:
        if not part.startswith("openai-insecure-api-key.") and not part.startswith("openai-beta."):
            return part
    # Never negotiate an API-key / beta token as the subprotocol (would echo secrets).
    return None


async def _send_json(websocket: WebSocket, payload: dict[str, Any]) -> None:
    await websocket.send_text(json.dumps(payload))


async def handle_realtime_websocket(
    websocket: WebSocket,
    *,
    sanitize_session_config: SanitizeFn,
    ensure_services_ready: EnsureReadyFn | None = None,
    start_bot: StartBotFn | None = None,
    resolve_session_prompt: ResolveSessionPromptFn | None = None,
    validate_client_tools: ClientToolsValidationFn | None = None,
    fallback_example_key: str = "",
    default_pipeline_mode: str = DEFAULT_PIPELINE_MODE,
    default_prompt_key: str | None = DEFAULT_PROMPT_KEY,
) -> None:
    """Accept a Realtime WebSocket, configure session, then hand off to a pipeline.

    Pre-handoff: only ``session.update`` is accepted (plus errors for anything else).
    After a successful update + readiness check, ``start_bot`` owns the socket
    (RealtimeFrameSerializer handles audio events).

    Readiness failures emit ``error`` and **keep the WebSocket open** so the client
    can fix config and retry ``session.update``.
    """
    # Browser clients negotiate Sec-WebSocket-Protocol; echo or the handshake fails.
    subprotocol = _select_realtime_subprotocol(websocket)
    if subprotocol:
        await websocket.accept(subprotocol=subprotocol)
    else:
        await websocket.accept()

    session = RealtimeSession(default_pipeline_mode=default_pipeline_mode, default_prompt_key=default_prompt_key)
    with logger.contextualize(stream_id=session.id):
        logger.info(f"Realtime WS connected session_id={session.id}")

        await _send_json(
            websocket,
            server_event(SERVER_SESSION_CREATED, session=session.public_session()),
        )

        deadline_secs = parse_env_int(
            "REALTIME_SESSION_UPDATE_TIMEOUT_SECS",
            _DEFAULT_SESSION_UPDATE_TIMEOUT_SECS,
            min_value=5,
        )
        max_rejected = parse_env_int(
            "REALTIME_MAX_REJECTED_EVENTS",
            _DEFAULT_MAX_REJECTED_EVENTS,
            min_value=1,
        )
        deadline = asyncio.get_running_loop().time() + deadline_secs
        rejected = 0
        failed_updates = 0

        async def _reject(payload: dict[str, Any]) -> bool:
            """Emit an error and return True if the socket should close for abuse."""
            nonlocal rejected
            await _send_json(websocket, payload)
            rejected += 1
            if rejected >= max_rejected:
                logger.info(f"Realtime WS closing after {rejected} rejected pre-handoff events session_id={session.id}")
                await websocket.close(code=1008, reason="too many rejected events")
                return True
            return False

        try:
            while True:
                try:
                    async with asyncio.timeout_at(deadline):
                        raw = await receive_client_message(websocket)
                except TimeoutError:
                    logger.info(f"Realtime WS idle before session.update session_id={session.id}")
                    await websocket.close(code=1008, reason="session.update timeout")
                    return
                try:
                    message = parse_client_event(raw)
                except RealtimeProtocolError as exc:
                    if await _reject(exc.to_event()):
                        return
                    continue

                event_type = message["type"]
                echo_id = message.get("event_id")

                if event_type != CLIENT_SESSION_UPDATE:
                    if await _reject(
                        error_event(
                            f"Event type '{event_type}' is not supported before session.update handoff",
                            code="unsupported_event",
                            event_id=echo_id,
                            param="type",
                        ),
                    ):
                        return
                    continue

                started = await _handle_session_update(
                    websocket,
                    session,
                    message,
                    sanitize_session_config=sanitize_session_config,
                    ensure_services_ready=ensure_services_ready,
                    start_bot=start_bot,
                    resolve_session_prompt=resolve_session_prompt,
                    validate_client_tools=validate_client_tools,
                    fallback_example_key=fallback_example_key,
                )
                if started:
                    # Bot owns the WebSocket receive loop now.
                    return
                # Valid session.update that failed sanitize/readiness: keep open for
                # retry, but bound failed handoff attempts.
                failed_updates += 1
                if failed_updates >= max_rejected:
                    logger.info(
                        f"Realtime WS closing after {failed_updates} failed session.update "
                        f"attempts session_id={session.id}"
                    )
                    await websocket.close(code=1008, reason="too many failed session.update attempts")
                    return
        except WebSocketDisconnect:
            logger.info(f"Realtime WS disconnected session_id={session.id}")
        except Exception:
            logger.exception(f"Realtime WS error session_id={session.id}")
            raise


def _requested_prompt_param(session_patch: dict[str, Any]) -> str | None:
    """Return the wire field that supplied the catalog selector, if present."""
    prompt = session_patch.get("prompt")
    prompt_id = prompt.get("id") if isinstance(prompt, dict) else None
    if isinstance(prompt_id, str) and prompt_id.strip():
        return "session.prompt.id"
    nvidia = session_patch.get("nvidia")
    prompt_key = nvidia.get("prompt_key") if isinstance(nvidia, dict) else None
    if isinstance(prompt_key, str) and prompt_key:
        return "session.nvidia.prompt_key"
    return None


async def _handle_session_update(
    websocket: WebSocket,
    session: RealtimeSession,
    message: dict[str, Any],
    *,
    sanitize_session_config: SanitizeFn,
    ensure_services_ready: EnsureReadyFn | None,
    start_bot: StartBotFn | None,
    fallback_example_key: str,
    resolve_session_prompt: ResolveSessionPromptFn | None = None,
    validate_client_tools: ClientToolsValidationFn | None = None,
) -> bool:
    """Validate then apply session.update. Return True if the pipeline was started."""
    client_event_id = message.get("event_id")
    echo_id = client_event_id if isinstance(client_event_id, str) else None
    session_patch = message.get("session")
    if not isinstance(session_patch, dict):
        await _send_json(
            websocket,
            error_event(
                "session.update requires a session object",
                code="invalid_session",
                event_id=echo_id,
                param="session",
            ),
        )
        return False

    prompt_warning = None
    try:
        flat = map_session_update_to_flat_config(
            session_patch,
            default_pipeline_mode=session.default_pipeline_mode,
            default_prompt_key=None if resolve_session_prompt is not None else session.default_prompt_key,
        )
        voice_was_set = "tts_voice_id" in flat
        merged = {**session.flat_config, **flat}
        sanitized = sanitize_session_config(merged, fallback_example_key=fallback_example_key)
        if "tool_choice" in flat:
            sanitized["tool_choice"] = flat["tool_choice"]
        if "temperature" in flat:
            sanitized["temperature"] = flat["temperature"]
        if "max_tokens" in flat:
            sanitized["max_tokens"] = flat["max_tokens"]
        if "parallel_tool_calls" in merged:
            sanitized["parallel_tool_calls"] = merged["parallel_tool_calls"]
        if resolve_session_prompt is not None:
            selected_prompt = sanitized.get("prompt_key")
            prompt_key, server_tools = resolve_session_prompt(sanitized)
            sanitized["server_tools"] = server_tools
            if prompt_key is not None:
                sanitized["prompt_key"] = prompt_key
                prompt_param = _requested_prompt_param(session_patch)
                if prompt_param and selected_prompt == flat.get("prompt_key") and selected_prompt != prompt_key:
                    prompt_warning = error_event(
                        f"Unknown prompt ID. Using the default prompt '{prompt_key}'.",
                        code="unknown_prompt_id",
                        event_id=echo_id,
                        param=prompt_param,
                    )
        client_tools = merged.get("client_tools") or []
        if client_tools or "parallel_tool_calls" in sanitized:
            feature = "session.tools" if client_tools else "session.parallel_tool_calls"
            if validate_client_tools is None:
                raise RealtimeProtocolError(
                    f"{feature}: pipeline {sanitized.get('pipeline_mode')!r} does not support this tool setting",
                    "invalid_session",
                    param=feature,
                )
            sanitized["client_tools"] = client_tools
            validate_client_tools(sanitized)
        if client_tools:
            server_tools = set(sanitized.get("server_tools") or [])
            conflicts = sorted(tool["name"] for tool in client_tools if tool["name"] in server_tools)
            if conflicts:
                raise ValueError(f"session.tools: names conflict with server tools: {', '.join(conflicts)}")
            tool_choice = sanitized.get("tool_choice")
            if tool_choice == "required" or isinstance(tool_choice, dict):
                # Every reply, including the one after the output, would have to call a tool.
                raise ValueError("session.tool_choice must be 'auto' or 'none' when session.tools is set")

    except RealtimeProtocolError as exc:
        exc.event_id = echo_id
        await _send_json(websocket, exc.to_event())
        return False
    except ValueError as exc:
        await _send_json(
            websocket,
            error_event(str(exc), code="invalid_session", event_id=echo_id, param="session"),
        )
        return False
    except Exception:
        logger.exception("session.update sanitize failed")
        await _send_json(
            websocket,
            RealtimeProtocolError(
                "Failed to apply session.update.",
                "session_update_failed",
                event_id=echo_id,
                error_type="server_error",
            ).to_event(),
        )
        return False

    try:
        # A cold catalog fetch can block, and unknown voices use the catalog default.
        routing_changed = tts_routing_changed(session.flat_config, sanitized)
        resolved_voice = await asyncio.to_thread(
            resolve_realtime_tts_voice,
            sanitized,
            voice_was_set=voice_was_set,
            tts_routing_changed=routing_changed,
        )
        if resolved_voice and "tts_voice_id" not in flat and routing_changed:
            flat["tts_voice_id"] = resolved_voice
        if ensure_services_ready is not None:
            await ensure_services_ready(sanitized)
    except RealtimeProtocolError as exc:
        exc.event_id = echo_id
        await _send_json(websocket, exc.to_event())
        return False
    except ServiceNotReadyError as exc:
        logger.warning("Realtime readiness check failed (WS kept open): {}", exc)
        await _send_json(
            websocket,
            RealtimeProtocolError(
                exc.public_message(), "services_not_ready", event_id=echo_id, error_type="server_error"
            ).to_event(),
        )
        return False
    except Exception:
        logger.exception("Realtime readiness check raised unexpectedly")
        await _send_json(
            websocket,
            RealtimeProtocolError(
                "Realtime services are not ready.", "services_not_ready", event_id=echo_id, error_type="server_error"
            ).to_event(),
        )
        return False

    if prompt_warning is not None:
        await _send_json(websocket, prompt_warning)
    public = session.apply_update(session_patch, sanitized_flat=sanitized)
    await _send_json(websocket, server_event(SERVER_SESSION_UPDATED, session=public))

    if start_bot is None:
        logger.warning("Realtime start_bot not configured; session configured only")
        return False

    logger.info(f"Realtime handoff to pipeline session_id={session.id} pipeline_mode={sanitized.get('pipeline_mode')}")
    try:
        await start_bot(websocket, sanitized, public)
    except WebSocketDisconnect:
        raise
    except Exception:
        logger.exception("Realtime pipeline failed after handoff")
        with contextlib.suppress(RuntimeError, WebSocketDisconnect):
            await _send_json(
                websocket,
                RealtimeProtocolError(
                    "The Realtime pipeline failed.", "runtime_error", event_id=echo_id, error_type="server_error"
                ).to_event(),
            )
        with contextlib.suppress(RuntimeError, WebSocketDisconnect):
            await websocket.close(code=1011, reason="Realtime pipeline failed")
    return True
