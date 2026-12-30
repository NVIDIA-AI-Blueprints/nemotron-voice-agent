# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check native synthesis RPC cleanup at the Realtime response boundary."""

import asyncio
import base64
from unittest.mock import patch

import grpc
import pytest
from livekit.agents import AgentSession, APIConnectOptions, llm
from livekit.agents.voice.agent_session import SessionConnectOptions
from loguru import logger
from riva.client.proto import riva_tts_pb2 as speech
from riva.client.proto import riva_tts_pb2_grpc as synthesis

from nemotron_voice_agent.livekit.runtime.realtime.server import create_app
from nemotron_voice_agent.livekit.runtime.realtime.tts import RealtimeNvidiaTTS
from tests.unit.livekit.realtime_fixtures import SCRIPTED_AUDIO, ScriptedModel, scripted_deltas
from tests.unit.realtime_sdk import realtime_sdk_connection, receive_until

_STALL = "This reply stalls in speech synthesis."
_FIRST_SENTENCE = "The caller already heard this first sentence."
_RECOVERY = "The next reply can speak."
_PRIVATE_PROMPT = "SYNTHETIC_PRIVATE_CUSTOMER_DATA_MARKER"


class _Speech(synthesis.RivaSpeechSynthesisServicer):
    def __init__(self, partial: bool):
        self.partial = partial
        self.started = asyncio.Event()
        self.stopped = asyncio.Event()
        self.requests = []

    async def SynthesizeOnline(self, request_iterator, context):  # noqa: N802
        async for request in request_iterator:
            self.requests.append(request.text)
            if request.text == _STALL:
                self.started.set()
                try:
                    await asyncio.Future()
                finally:
                    self.stopped.set()
            audio = SCRIPTED_AUDIO * 5 if request.text == _FIRST_SENTENCE else SCRIPTED_AUDIO
            yield speech.SynthesizeSpeechResponse(audio=audio)


@pytest.mark.parametrize("case", ["first_audio", "idle", "cancel"])
def test_stalled_native_synthesis_releases_the_rpc_and_allows_the_next_turn(case):
    """Cover starvation and explicit cancel through the stock WebSocket SDK."""

    async def run():
        interrupt = case == "cancel"
        servicer = _Speech(partial=case == "idle")
        server = grpc.aio.server()
        synthesis.add_RivaSpeechSynthesisServicer_to_server(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        logs = []
        log_handler = logger.add(logs.append, diagnose=True)
        try:
            tts = RealtimeNvidiaTTS(
                api_key="", voice="fixture", server=f"127.0.0.1:{port}", use_ssl=False, sample_rate=24000
            )
            native = AgentSession(
                tts=tts,
                turn_handling={"turn_detection": "manual", "interruption": {"resume_false_interruption": False}},
                conn_options=SessionConnectOptions(tts_conn_options=APIConnectOptions(timeout=5 if interrupt else 0.3)),
            )
            stalled_reply = [llm.ChoiceDelta(content=_STALL)]
            if servicer.partial:
                stalled_reply.insert(0, llm.ChoiceDelta(content=f"{_FIRST_SENTENCE} "))
            model = ScriptedModel(scripted_deltas(*stalled_reply), scripted_deltas(llm.ChoiceDelta(content=_RECOVERY)))
            with patch(
                "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services",
                return_value=(native, model, tts),
            ):
                async with realtime_sdk_connection(create_app()) as connection:
                    await receive_until(connection, "session.created")
                    await connection.session.update(session={"type": "realtime"})
                    await receive_until(connection, "session.updated")
                    await connection.conversation.item.create(
                        item={
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": _PRIVATE_PROMPT}],
                        }
                    )
                    await connection.response.create()
                    created = (await receive_until(connection, "response.created"))[-1]
                    await asyncio.wait_for(servicer.started.wait(), 2)
                    if interrupt:
                        await connection.response.cancel(response_id=created["response"]["id"])
                    async with asyncio.timeout(3):
                        events = await receive_until(connection, "response.done")
                        await servicer.stopped.wait()
                    assert events[-1]["response"]["status"] == ("cancelled" if interrupt else "failed")
                    audio = [event for event in events if event["type"] == "response.output_audio.delta"]
                    assert bool(audio) == servicer.partial
                    if audio:
                        assert servicer.requests == [_FIRST_SENTENCE, _STALL]
                        pcm = b"".join(base64.b64decode(event["delta"]) for event in audio)
                        assert pcm == SCRIPTED_AUDIO * 5
                        await connection.conversation.item.truncate(
                            item_id=audio[0]["item_id"], content_index=0, audio_end_ms=len(pcm) // 48
                        )
                        await receive_until(connection, "conversation.item.truncated")
                    await connection.response.create()
                    recovery = await receive_until(connection, "response.done")
                    assert recovery[-1]["response"]["status"] == "completed"
                    assert any(event["type"] == "response.output_audio.delta" for event in recovery)
                    history = model.calls[1]["chat_ctx"].messages()
                    assert [item.raw_text_content for item in history] == [_PRIVATE_PROMPT]
                    assert _PRIVATE_PROMPT not in "".join(logs)
        finally:
            logger.remove(log_handler)
            await server.stop(0)

    asyncio.run(run())
