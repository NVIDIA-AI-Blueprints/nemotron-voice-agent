# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103

"""Framework-neutral Realtime session and tool-call contracts."""

import asyncio
import json
import unittest

import pytest

from nemotron_voice_agent.core.realtime.conversation import ConversationState
from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError
from nemotron_voice_agent.core.realtime.settings import RealtimeSettings
from nemotron_voice_agent.core.realtime.tool_calls import ClientToolCalls, client_tool_timeout_secs
from nemotron_voice_agent.core.realtime.tool_schema import MAX_CLIENT_TOOL_OUTPUT_BYTES


@pytest.mark.parametrize("value, expected", [(None, 120), ("0.5", 1), ("10", 10), ("nan", 120), ("bad", 120)])
def test_client_tool_timeout_configuration(monkeypatch, value, expected) -> None:
    key = "REALTIME_CLIENT_TOOL_TIMEOUT_SECONDS"
    if value is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, value)
    assert client_tool_timeout_secs() == expected


def test_session_settings_updates_are_atomic_and_preserve_unrelated_audio_fields() -> None:
    base = RealtimeSettings()
    settings = base.updated(
        {
            "instructions": "Be brief.",
            "output_modalities": ["text"],
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 16000},
                    "turn_detection": {"type": "server_vad", "create_response": False, "interrupt_response": False},
                    "transcription": {"model": "server-cascade"},
                },
                "output": {"voice": "Aria"},
            },
            "tools": [{"type": "function", "name": "lookup_order", "parameters": {"type": "object"}}],
            "max_output_tokens": 128,
            "temperature": 0.2,
        }
    )
    changed = settings.updated({"audio": {"output": {"format": {"rate": 48000}}}, "max_output_tokens": "inf"})

    assert base.public_audio()["input"]["format"]["rate"] == 24000
    assert settings.output_rate == 24000
    assert changed.input_rate == 16000
    assert changed.output_rate == 48000
    assert changed.instructions == "Be brief."
    assert changed.voice == "Aria"
    assert changed.modality == "text"
    assert changed.temperature == 0.2
    assert changed.max_output_tokens is None
    assert changed.server_vad and not changed.auto_response and not changed.interrupt_response
    assert changed.tools == settings.tools
    changed.tools[0]["parameters"]["added"] = True
    assert "added" not in settings.tools[0]["parameters"]

    public_audio = changed.public_audio()
    public_audio["input"]["transcription"]["model"] = "alternate"
    assert changed.transcription == {"model": "server-cascade"}
    with pytest.raises(RealtimeProtocolError) as unsupported:
        changed.updated({"instructions": "new", "audio": {"output": {"format": {"rate": 44100}}}})
    assert unsupported.value.param == "session.audio.output.format.rate"
    assert changed.instructions == "Be brief."


def test_legacy_flat_pcm_and_manual_turn_detection_map_to_ga_settings() -> None:
    settings = RealtimeSettings().updated(
        {
            "input_audio_format": "pcm16",
            "output_audio_format": {"type": "pcm16", "rate": 8000},
            "input_audio_transcription": {"model": "server-cascade"},
            "turn_detection": None,
            "voice": "Aria",
            "tool_choice": "none",
        }
    )
    assert settings.tool_choice == "none"
    assert not settings.server_vad
    assert settings.public_audio() == {
        "input": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "transcription": {"model": "server-cascade"},
            "turn_detection": None,
        },
        "output": {"format": {"type": "audio/pcm", "rate": 8000}, "voice": "Aria"},
    }


@pytest.mark.parametrize(
    "patch",
    [
        {"audio": None},
        {"audio": {"input": {"format": {"rate": True}}}},
        {"audio": {"output": {"format": "pcmu"}}},
        {"audio": {"input": {"turn_detection": {"type": "semantic_vad"}}}},
        {"audio": {"input": {"turn_detection": {"create_response": "false"}}}},
        {"max_output_tokens": 4097},
        {"temperature": float("nan")},
        {"output_modalities": ["audio", "text"]},
        {"tool_choice": "required"},
    ],
)
def test_session_settings_reject_invalid_or_unsupported_values(patch) -> None:
    with pytest.raises(RealtimeProtocolError, match="session"):
        RealtimeSettings().updated(patch)


def test_session_tool_required_must_be_an_array_of_strings() -> None:
    settings = RealtimeSettings()
    empty_required = {"type": "function", "name": "first", "parameters": {"type": "object", "required": []}}
    with pytest.raises(RealtimeProtocolError) as invalid_flat:
        settings.updated({"tools": [{**empty_required, "parameters": {"required": "order_id"}}]})
    assert invalid_flat.value.code == "invalid_session"
    assert invalid_flat.value.param == "session.tools[0].parameters.required"

    malformed = {"type": "function", "function": {"name": "second", "parameters": {"required": ["order_id", 1]}}}
    with pytest.raises(RealtimeProtocolError) as invalid_nested:
        settings.updated({"tools": [empty_required, malformed]})
    assert invalid_nested.value.code == "invalid_session"
    assert invalid_nested.value.param == "session.tools[1].function.parameters.required"

    assert settings.tools == []
    assert settings.updated({"tools": [empty_required]}).tools == [empty_required]


def test_completed_response_snapshot_does_not_reset_newer_response() -> None:
    state = ConversationState()
    assert state.request_response()
    assert not state.request_response()

    first_id, created = state.begin_response()
    assert created
    state.append_assistant_transcript("First answer")
    state.function_call_items.append({"type": "function_call", "call_id": "call-first"})
    snapshot = state.complete_response()
    assert snapshot is not None
    assert snapshot.response_id == first_id
    assert snapshot.transcript == "First answer"
    assert snapshot.function_call_items == ({"type": "function_call", "call_id": "call-first"},)
    assert state.complete_response() is None

    second_id, created = state.begin_response()
    assert created and second_id != first_id
    state.reset_response_slot(generation=snapshot.generation)
    assert state.response_id == second_id
    assert state.is_active_generation(state.response_generation)


class ClientToolCallStateTests(unittest.IsolatedAsyncioTestCase):
    async def test_provider_reservation_blocks_entry_before_publication(self) -> None:
        calls = ClientToolCalls()
        calls.reserve_call("call-1", "lookup_order")
        assert not calls.outputs_applied()
        assert calls.calls_missing_output() == ["call-1"]
        with pytest.raises(RealtimeProtocolError, match="Unknown client tool call ID"):
            calls.stage_output(call_id="call-1", output="unsolicited")
        calls.call_emitted(call_id="call-1", name="lookup_order", response_id="response-1")
        calls.response_finished(response_id="response-1", status="cancelled")
        assert not calls.outputs_applied()
        calls.mark_result_applied("call-1")
        assert calls.outputs_applied()

    async def test_early_result_waits_for_terminal_event_and_context(self) -> None:
        calls = ClientToolCalls()
        assert calls.outputs_applied()
        calls.call_emitted(call_id="call-1", name="lookup_order", response_id="response-1")
        assert calls.calls_missing_output() == ["call-1"]
        assert not calls.outputs_applied()
        output = ' {"result":"雪"}\n'
        calls.stage_output(call_id="call-1", output=output)
        assert calls.calls_missing_output() == []
        assert not calls.outputs_applied()
        result = asyncio.create_task(calls.wait_for_result(call_id="call-1", name="lookup_order"))
        continuation = asyncio.create_task(calls.wait_outputs_applied(timeout=1))
        calls.track_mixed_server_call("catalog-1")
        await asyncio.sleep(0)
        assert not result.done()
        assert not continuation.done()

        calls.response_finished(response_id="response-1", status="completed")
        assert await result == output
        assert not calls.outputs_applied()
        calls.mark_result_applied("call-1")
        await asyncio.sleep(0)
        assert not continuation.done()
        assert not calls.outputs_applied()
        calls.settle_mixed_server_call("catalog-1")
        await continuation
        assert calls.outputs_applied()

        with pytest.raises(RealtimeProtocolError) as duplicate:
            calls.stage_output(call_id="call-1", output="different")
        assert duplicate.value.code == "duplicate_call_output"

    async def test_rejected_outputs_do_not_consume_a_client_call(self) -> None:
        calls = ClientToolCalls()
        calls.call_emitted(call_id="call-1", name="lookup_order", response_id="response-1")
        calls.call_delivery_confirmed("call-1")
        calls.response_finished(response_id="response-1", status="completed")
        for output in ("\ud800", "x" * (MAX_CLIENT_TOOL_OUTPUT_BYTES + 1)):
            with pytest.raises(RealtimeProtocolError) as invalid:
                calls.stage_output(call_id="call-1", output=output)
            assert invalid.value.param == "item.output"

        assert calls.calls_missing_output() == ["call-1"]
        calls.stage_output(call_id="call-1", output="")
        assert await calls.wait_for_result("call-1", "lookup_order") == ""
        calls.mark_result_applied("call-1")

    async def test_submission_deadline_does_not_expire_accepted_output(self) -> None:
        calls = ClientToolCalls(output_timeout_secs=0.05)
        calls.call_emitted(call_id="call-1", name="lookup_order", response_id="response-1")
        calls.call_delivery_confirmed("call-1")
        calls.stage_output(call_id="call-1", output="early")
        result = asyncio.create_task(calls.wait_for_result(call_id="call-1", name="lookup_order"))
        try:
            done, _ = await asyncio.wait({result}, timeout=0.06)
            assert not done
        finally:
            calls.response_finished(response_id="response-1", status="completed")
        assert await asyncio.wait_for(result, timeout=1) == "early"
        calls.mark_result_applied("call-1")
        await calls.wait_outputs_applied(timeout=1)

    async def test_deadline_starts_when_arguments_are_delivered(self) -> None:
        calls = ClientToolCalls(output_timeout_secs=0)
        calls.call_emitted(call_id="call-1", name="lookup_order", response_id="response-1")
        result = asyncio.create_task(calls.wait_for_result(call_id="call-1", name="lookup_order"))
        done, _ = await asyncio.wait({result}, timeout=0.01)
        calls.call_delivery_confirmed("call-1")
        assert json.loads(await asyncio.wait_for(result, timeout=1)) == {"error": "client_tool_timeout"}
        assert not done

    async def test_failed_context_is_a_terminal_protocol_error(self) -> None:
        calls = ClientToolCalls()
        calls.call_emitted(call_id="call-1", name="lookup_order", response_id="response-1")
        calls.call_delivery_confirmed("call-1")
        calls.response_finished(response_id="response-1", status="completed")
        calls.stage_output(call_id="call-1", output="result")
        assert await calls.wait_for_result(call_id="call-1", name="lookup_order") == "result"
        calls.mark_result_applied("call-1", applied=False)
        with pytest.raises(RealtimeProtocolError) as failed:
            await calls.wait_outputs_applied(timeout=1)
        assert failed.value.code == "client_tool_context_unavailable"
        assert failed.value.error_type == "server_error"
        with pytest.raises(RealtimeProtocolError, match="Reconnect"):
            calls.outputs_applied()

    async def test_shutdown_releases_waiters(self) -> None:
        calls = ClientToolCalls()
        calls.call_emitted(call_id="call-1", name="lookup_order", response_id="response-1")
        calls.call_emitted(call_id="call-2", name="lookup_order", response_id="response-1")
        calls.stage_output(call_id="call-2", output="accepted")
        result = asyncio.create_task(calls.wait_for_result(call_id="call-1", name="lookup_order"))
        accepted = asyncio.create_task(calls.wait_for_result(call_id="call-2", name="lookup_order"))
        calls.track_mixed_server_call("catalog-1")
        continuation = asyncio.create_task(calls.wait_outputs_applied(timeout=1))
        await asyncio.sleep(0)
        calls.shutdown()
        assert json.loads(await result) == {"error": "client_tool_call_cancelled"}
        assert json.loads(await accepted) == {"error": "client_tool_call_cancelled"}
        await continuation
        assert calls.calls_missing_output() == []
