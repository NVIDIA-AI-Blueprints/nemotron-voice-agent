# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test that the next Pipecat provider request respects client playback."""

import asyncio
import contextlib
import json
import os
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import WebSocket
from pipecat.services.nvidia.llm import NvidiaLLMService

from nemotron_voice_agent.core.realtime import lifecycle
from nemotron_voice_agent.core.realtime.conversation import ConversationState
from nemotron_voice_agent.pipecat.examples.generic import pipeline as generic
from nemotron_voice_agent.pipecat.examples.multilingual import pipeline as multilingual
from nemotron_voice_agent.pipecat.runtime import server
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.serializer import RealtimeFrameSerializer
from tests.unit.pipecat import test_realtime_generic_e2e as generic_fixture
from tests.unit.pipecat.test_realtime_generic_e2e import FakeSpeechToText, FakeTextToSpeech, chunk
from tests.unit.realtime_sdk import assert_playback_history_truncate, realtime_sdk_connection, receive_until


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
        patches.enter_context(patch.object(pipeline, "RealtimeBatchedNvidiaSTTService", FakeSpeechToText))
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


def test_cancelled_terminal_audio_can_be_cut_before_pcm() -> None:
    """Accept zero only after an audio item has reached the SDK client."""
    asyncio.run(_check_cancelled_terminal_audio())


async def _check_cancelled_terminal_audio() -> None:
    private_provider_entered = asyncio.Event()
    item_published = asyncio.Event()
    release_announcement = asyncio.Event()
    release_providers = asyncio.Event()
    allocated = {}
    requests = 0
    begin_response = ConversationState.begin_response
    emit_event = lifecycle.emit_with_aliases

    def record_allocated_item(state):
        response_id, created = begin_response(state)
        if created:
            allocated[response_id] = state.assistant_item_id
        return response_id, created

    async def pause_before_audio_part(emit, event):
        await emit_event(emit, event)
        if event["type"] == "response.output_item.added" and not item_published.is_set():
            item_published.set()
            await release_announcement.wait()

    async def completions(_provider, _context):
        nonlocal requests
        requests += 1
        index = requests

        async def replay():
            if index == 1:
                private_provider_entered.set()
            else:
                text = "The cancelled response." if index == 2 else "The next response."
                yield chunk({"content": text})
            if index <= 2:
                await release_providers.wait()
            yield chunk({}, "stop")

        return replay()

    async def assert_cut_rejected(connection, item_id, offset, param):
        await connection.conversation.item.truncate(item_id=item_id, content_index=0, audio_end_ms=offset)
        error = (await receive_until(connection, "error"))[-1]["error"]
        assert (error["code"], error["param"]) == ("invalid_truncate", param)

    async def assert_cut_accepted(connection, item_id, offset):
        await connection.conversation.item.truncate(item_id=item_id, content_index=0, audio_end_ms=offset)
        event = (await receive_until(connection, "conversation.item.truncated"))[-1]
        assert (event["item_id"], event["content_index"], event["audio_end_ms"]) == (item_id, 0, offset)

    fixture = generic_fixture.RealtimeClientToolsEndToEndTests()
    try:
        with (
            patch.object(ConversationState, "begin_response", record_allocated_item),
            patch.object(lifecycle, "emit_with_aliases", pause_before_audio_part),
        ):
            async with fixture.connected_pipeline("generic-assistant", generic, completions) as connection:
                try:
                    await receive_until(connection, "session.created")
                    await connection.session.update(session={"type": "realtime"})
                    await receive_until(connection, "session.updated")

                    await connection.response.create()
                    created = (await receive_until(connection, "response.created"))[-1]["response"]
                    await asyncio.wait_for(private_provider_entered.wait(), timeout=3)
                    private_id = allocated[created["id"]]
                    await connection.response.cancel(response_id=created["id"])
                    terminal = await receive_until(connection, "response.done")
                    assert [event["type"] for event in terminal] == ["response.done"]
                    assert terminal[-1]["response"]["status"] == "cancelled"
                    assert created["output"] == terminal[-1]["response"]["output"] == []
                    await assert_cut_rejected(connection, private_id, 0, "item_id")

                    await connection.response.create()
                    added = await receive_until(connection, "response.output_item.added")
                    await asyncio.wait_for(item_published.wait(), timeout=3)
                    item_id = added[-1]["item"]["id"]
                    response_id = added[-1]["response_id"]
                    await connection.response.cancel(response_id=response_id)
                    await connection.conversation.item.truncate(item_id=item_id, content_index=0, audio_end_ms=0)
                    events = [*added, *await receive_until(connection, "response.done")]
                    response = events[-1]["response"]
                    assert (response["id"], response["status"]) == (response_id, "cancelled")
                    assert response["output"][0]["id"] == item_id
                    assert response["output"][0]["content"] == [{"type": "output_audio", "transcript": ""}]
                    assert not {event["type"] for event in events} & {
                        "response.content_part.added",
                        "response.output_audio.delta",
                    }

                    cut = (await receive_until(connection, "conversation.item.truncated"))[-1]
                    assert (cut["item_id"], cut["content_index"], cut["audio_end_ms"]) == (item_id, 0, 0)
                    await assert_cut_rejected(connection, item_id, 1, "audio_end_ms")
                    await assert_cut_rejected(connection, "item_unknown", 0, "item_id")
                    release_providers.set()
                    release_announcement.set()

                    await connection.response.create()
                    next_reply = await receive_until(connection, "response.done")
                    response = next_reply[-1]["response"]
                    assert response["status"] == "completed"
                    assert response["id"] != response_id
                    assert response["output"][0]["content"][0]["transcript"] == "The next response."
                    assert any(event["type"] == "response.output_audio.delta" for event in next_reply)
                    await assert_cut_accepted(connection, response["output"][0]["id"], 5)
                finally:
                    release_providers.set()
                    release_announcement.set()
    finally:
        fixture.doCleanups()


@pytest.mark.parametrize("write_fails", [False, True])
def test_active_zero_cut_waits_for_audio_part_delivery(write_fails: bool) -> None:
    """Require successful audio publication before validating a zero cutoff on an active response."""
    asyncio.run(_check_zero_cut_during_part_write(write_fails))


async def _check_zero_cut_during_part_write(write_fails: bool) -> None:
    part_write_started = asyncio.Event()
    release_part_write = asyncio.Event()
    cut_entered = asyncio.Event()
    validating_cut = asyncio.Event()
    release_provider = asyncio.Event()
    initial_text = "The first reply is being prepared."
    next_text = "The next reply completes normally."
    replies = iter((initial_text, next_text))
    send_text = WebSocket.send_text
    deserialize_truncate = RealtimeFrameSerializer._deserialize_truncate
    truncate_audio = ConversationState.truncate_audio

    async def send(socket, data):
        if json.loads(data)["type"] == "response.content_part.added" and not part_write_started.is_set():
            part_write_started.set()
            await release_part_write.wait()
            if write_fails:
                raise RuntimeError("Controlled audio part write failure")
        await send_text(socket, data)

    async def track_cut(serializer, message, event_id):
        cut_entered.set()
        return await deserialize_truncate(serializer, message, event_id)

    def track_validation(state, item_id, end_ms):
        validating_cut.set()
        return truncate_audio(state, item_id, end_ms)

    async def completions(_provider, _context):
        text = next(replies)

        async def replay():
            yield chunk({"content": text})
            if text == initial_text:
                await release_provider.wait()
            yield chunk({}, "stop")

        return replay()

    fixture = generic_fixture.RealtimeClientToolsEndToEndTests()
    try:
        with (
            patch.object(WebSocket, "send_text", send),
            patch.object(RealtimeFrameSerializer, "_deserialize_truncate", track_cut),
            patch.object(ConversationState, "truncate_audio", track_validation),
        ):
            async with fixture.connected_pipeline("generic-assistant", generic, completions) as connection:
                try:
                    await receive_until(connection, "session.created", raw=True)
                    await connection.session.update(session={"type": "realtime"})
                    await receive_until(connection, "session.updated", raw=True)
                    await connection.response.create()
                    announced = (await receive_until(connection, "response.output_item.added", raw=True))[-1]
                    item = announced["item"]
                    response_id = announced["response_id"]
                    assert item["content"] == []
                    await asyncio.wait_for(part_write_started.wait(), timeout=3)

                    await connection.conversation.item.truncate(
                        item_id=item["id"], content_index=0, audio_end_ms=0, event_id="cut-before-part-write"
                    )
                    await asyncio.wait_for(cut_entered.wait(), timeout=3)
                    assert not validating_cut.is_set()
                    release_part_write.set()

                    if write_fails:
                        rejected = await receive_until(connection, "error", raw=True)
                        error = rejected[-1]["error"]
                        assert (error["code"], error["param"], error["event_id"]) == (
                            "invalid_truncate",
                            "item_id",
                            "cut-before-part-write",
                        )
                        assert not any(
                            event["type"] in {"response.done", "conversation.item.truncated"} for event in rejected
                        )
                        await connection.response.cancel(response_id=response_id)
                        final = await receive_until(connection, "response.done", raw=True)
                    else:
                        final = await receive_until(connection, "conversation.item.truncated", raw=True)
                        cutoff = final[-1]
                        assert (cutoff["item_id"], cutoff["content_index"], cutoff["audio_end_ms"]) == (
                            item["id"],
                            0,
                            0,
                        )
                        assert final[-2]["type"] == "response.done"

                    kinds = [event["type"] for event in final]
                    assert ("response.content_part.added" in kinds) is not write_fails
                    assert "response.output_audio.delta" not in kinds
                    cancelled = next(event["response"] for event in final if event["type"] == "response.done")
                    assert (cancelled["id"], cancelled["status"]) == (response_id, "cancelled")

                    release_provider.set()
                    await connection.response.create()
                    recovery = await receive_until(connection, "response.done", raw=True)
                    terminal = recovery[-1]["response"]
                    assert terminal["id"] != response_id and terminal["status"] == "completed"
                    assert terminal["output"][0]["content"][0]["transcript"] == next_text
                    assert any(event["type"] == "response.output_audio.delta" for event in recovery)
                finally:
                    release_part_write.set()
                    release_provider.set()
    finally:
        fixture.doCleanups()
