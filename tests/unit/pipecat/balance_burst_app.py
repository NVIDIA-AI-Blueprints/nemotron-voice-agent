# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal ASGI app that reports its worker pid, served by the session-balancing burst test."""

import os

from nemotron_voice_agent.pipecat.runtime.worker_balance import BalanceMiddleware, start_balancer

_state = {"balancer": None}


async def _app(scope, receive, send):
    if scope["type"] == "lifespan":
        _state["balancer"] = await start_balancer(int(os.environ["UVICORN_WORKERS"]))
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            else:
                await _state["balancer"].stop()
                await send({"type": "lifespan.shutdown.complete"})
                return
    if scope["type"] == "websocket":
        await receive()
        await send({"type": "websocket.accept"})
        await send({"type": "websocket.send", "text": str(os.getpid())})
        while (await receive())["type"] != "websocket.disconnect":
            pass


def factory():
    """Return the app wrapped in the balancing middleware."""
    return BalanceMiddleware(_app, lambda: _state["balancer"])
