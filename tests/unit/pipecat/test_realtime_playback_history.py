# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test that the next Pipecat provider request respects client playback."""

import asyncio
import contextlib
import os
from unittest.mock import AsyncMock, patch

import pytest
from pipecat.services.nvidia.llm import NvidiaLLMService

from nemotron_voice_agent.pipecat.examples.generic import pipeline as generic
from nemotron_voice_agent.pipecat.examples.multilingual import pipeline as multilingual
from nemotron_voice_agent.pipecat.runtime import server
from tests.unit.pipecat.test_realtime_generic_e2e import FakeSpeechToText, FakeTextToSpeech, chunk
from tests.unit.realtime_sdk import assert_playback_history_truncate, realtime_sdk_connection


@pytest.mark.parametrize(
    ("example", "pipeline"), [("generic-assistant", generic), ("multilingual-assistant", multilingual)]
)
def test_completed_audio_truncate_removes_only_the_unheard_history(example, pipeline) -> None:
    """A validated cutoff edits the real assistant aggregator's history."""
    asyncio.run(_check_playback_history(example, pipeline))


async def _check_playback_history(example, pipeline) -> None:
    unheard = "The caller has not heard this detail."
    responses = iter([unheard, "I can start over."])
    requests = []

    async def completions(provider, context):
        params = await provider.get_llm_adapter().get_llm_invocation_params(
            context, system_instruction=provider._settings.system_instruction, convert_developer_to_user=False
        )
        requests.append(provider.build_chat_completion_params(params)["messages"])
        text = next(responses)

        async def replay():
            yield chunk({"role": "assistant", "content": text})
            yield chunk({}, "stop")

        return replay()

    with contextlib.ExitStack() as patches:
        patches.enter_context(
            patch.dict(
                os.environ,
                {"SERVICE_RECIPE": "cloud", "NVIDIA_API_KEY": "test-key", "ENABLE_WELCOME_MESSAGE": "false"},
            )
        )
        registry = server.examples_registry
        patches.enter_context(
            patch.object(registry, "_SELECTION", registry._parse_selection(example, registry.EXAMPLES))
        )
        patches.enter_context(patch.object(pipeline, "BatchedNvidiaSTTService", FakeSpeechToText))
        patches.enter_context(patch.object(pipeline, "NvidiaTTSService", FakeTextToSpeech))
        patches.enter_context(patch.object(NvidiaLLMService, "get_chat_completions", completions))
        patches.enter_context(patch.object(server, "_ensure_services_ready_for_connection", AsyncMock()))
        if pipeline is multilingual:
            patches.enter_context(
                patch.object(pipeline, "_prepare_session_language_codes", AsyncMock(return_value="de-DE,en-US"))
            )
            patches.enter_context(patch.object(pipeline, "resolve_voice_for_language", return_value=None))
        patches.enter_context(
            patch(
                "nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway.resolve_realtime_tts_voice",
                return_value=None,
            )
        )
        async with realtime_sdk_connection(server.create_app()) as connection:
            await assert_playback_history_truncate(connection, unheard)

    assert len(requests) == 2
    assert all(row["role"] != "assistant" for row in requests[1])
    transcript = " ".join(str(row["content"]) for row in requests[1] if row["role"] == "user")
    assert "Play a voice reply." in transcript
    assert "What is in the remaining history?" in transcript
