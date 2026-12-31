# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve the public Realtime WebSocket using the LiveKit runtime."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI

from nemotron_voice_agent.core.realtime.adapter import RealtimeAdapter
from nemotron_voice_agent.core.realtime.gateway import create_realtime_router
from nemotron_voice_agent.core.realtime.tool_calls import client_tool_timeout_secs
from nemotron_voice_agent.livekit.runtime.realtime.adapter import create_adapter
from nemotron_voice_agent.livekit.runtime.realtime.vad import RealtimeVAD


def create_app(adapter_factory: Callable[[], RealtimeAdapter] | None = None) -> FastAPI:
    """Mount the common protocol with per-connection LiveKit adapters."""
    app = FastAPI(title="Nemotron Voice Agent Realtime on LiveKit", openapi_url=None)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    if adapter_factory is None:
        adapter_factory = partial(create_adapter, detector_factory=RealtimeVAD.connection_factory())
    app.include_router(create_realtime_router(adapter_factory, tool_timeout_secs=client_tool_timeout_secs()))
    return app


def main() -> None:
    """Run the standalone Realtime server with optional TLS."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--ssl-certfile")
    parser.add_argument("--ssl-keyfile")
    args = parser.parse_args()
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        parser.error("--ssl-certfile and --ssl-keyfile must be set together")
    load_dotenv()
    uvicorn.run(
        create_app(),
        host=args.host,
        port=args.port,
        workers=1,
        ws_per_message_deflate=False,
        ws_max_size=4 * 1024 * 1024,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
    )


if __name__ == "__main__":
    main()
