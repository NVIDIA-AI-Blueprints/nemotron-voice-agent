# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise reuse of the native VAD model through the standalone gateway."""

import asyncio
from unittest.mock import patch

from livekit.agents import AgentSession
from livekit.plugins.silero import onnx_model
from openai import AsyncOpenAI

from nemotron_voice_agent.core.registry import framework_section
from nemotron_voice_agent.livekit.runtime.realtime.server import create_app
from nemotron_voice_agent.livekit.shared.config import load_config
from tests.unit.realtime_sdk import loopback_server, receive_until


def test_connections_share_the_native_vad_model_but_own_their_detectors() -> None:
    """Load one native model for multiple successfully negotiated WebSockets."""
    config = load_config(recipe="single-gpu", env={}, services=framework_section("livekit")["frontend_services"])
    detectors = []

    async def capture_detector(session, *_args, **_kwargs):
        detectors.append(session.vad)

    async def connect_twice():
        async with (
            loopback_server(create_app()) as port,
            AsyncOpenAI(api_key="test", websocket_base_url=f"ws://127.0.0.1:{port}/v1") as client,
            client.realtime.connect(model="test", max_retries=0) as first,
            client.realtime.connect(model="test", max_retries=0) as second,
        ):
            for connection in (first, second):
                await receive_until(connection, "session.created")
                await connection.send({"type": "session.update", "session": {}})
                await receive_until(connection, "session.updated")

    with (
        patch("nemotron_voice_agent.livekit.runtime.realtime.adapter.load_config", return_value=config),
        patch.object(AgentSession, "start", capture_detector),
        patch.object(onnx_model, "new_inference_session", wraps=onnx_model.new_inference_session) as load,
    ):
        asyncio.run(connect_twice())
        load.assert_called_once()

    assert len(detectors) == 2
    first_detector, second_detector = detectors
    assert first_detector is not second_detector
    assert first_detector._onnx_session is second_detector._onnx_session
    assert first_detector._opts is not second_detector._opts
