# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Composition root for the Live gateway with the LiveKit frontend."""

from __future__ import annotations

import argparse
import asyncio

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI

from nemotron_voice_agent.core.delegation.app import configured_conversation_model, describe_backend_models
from nemotron_voice_agent.core.fbl_prompts import load_prompts
from nemotron_voice_agent.core.live.gateway import LiveSettings
from nemotron_voice_agent.core.live.gateway.websocket import MAX_EVENT_BYTES
from nemotron_voice_agent.core.live.mount import mount_live
from nemotron_voice_agent.core.live.ports import SessionParts
from nemotron_voice_agent.core.live.protocol import SessionConfig
from nemotron_voice_agent.core.live.server_delegation.responses_client import require_conversation_model
from nemotron_voice_agent.livekit.shared.config import load_config

from .adapter import LiveAdapter
from .backend import (
    backend_models,
    core_settings,
    create_core,
    example_config,
    frontend_decision_models,
    frontend_settings,
)
from .peer import LivePeer


def create_app(settings: LiveSettings | None = None) -> FastAPI:
    """Mount the existing Live API with independent LiveKit session parts."""
    example = example_config()
    settings = settings or LiveSettings.from_env(example.get("live"))
    if not settings.api_token:
        raise ValueError("Set LIVE_API_TOKEN before starting the LiveKit Live API.")
    core_config = core_settings()
    fixed_model = configured_conversation_model(core_config.backend)
    models = load_config(services=example["services"], llm_defaults=example.get("llm_defaults"))
    presentation = frontend_settings(delegation=core_config.delegation)

    async def factory(config: SessionConfig, transport: str, ice_servers: list[dict] | None) -> SessionParts:
        if config.delegation.responses is not None:
            require_conversation_model(config.delegation.responses, fixed_model)
        prompts = await asyncio.to_thread(load_prompts)
        instructions = (config.instructions or "").strip() or prompts.text("Talker", "generic")
        decisions = await frontend_decision_models(models.recipe)
        peer = LivePeer(ice_servers or []) if transport == "webrtc" else None
        options = {
            **presentation,
            "prompts": prompts,
            "audio_decision": decisions.audio,
            "text_decision": decisions.text,
        }
        return SessionParts(LiveAdapter(config, models, instructions, peer, frontend_options=options), peer)

    async def describe() -> dict:
        return {
            "example": "frontend-backend-live",
            "framework": "livekit",
            "frontend": {"adapter": "livekit", "model": models.llm_model, "prompt": "generic"},
            **describe_backend_models(backend_models(models.recipe), fixed_model),
            "reconnect": {"transports": []},
        }

    app = FastAPI(title="Nemotron Voice Agent on LiveKit")
    mount_live(app, factory=factory, core=lambda: create_core(models.recipe), describe=describe, settings=settings)
    return app


def main() -> None:
    """Serve the Live API with one process and configurable local TLS."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--ssl-certfile")
    parser.add_argument("--ssl-keyfile")
    args = parser.parse_args()
    load_dotenv()
    workers = 1
    settings = LiveSettings.from_env(example_config().get("live"), workers=workers)
    uvicorn.run(
        create_app(settings),
        host=args.host,
        port=args.port,
        workers=workers,
        ws_per_message_deflate=False,
        ws_max_size=MAX_EVENT_BYTES,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
    )


if __name__ == "__main__":
    main()
