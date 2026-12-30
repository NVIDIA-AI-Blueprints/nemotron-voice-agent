# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from openai.types.realtime import SessionUpdatedEvent

from nemotron_voice_agent.pipecat.runtime.gateways.realtime.events import (
    SERVER_ERROR,
    SERVER_SESSION_CREATED,
    SERVER_SESSION_UPDATED,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway import (
    _select_realtime_subprotocol,
    handle_realtime_websocket,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.session import (
    DEFAULT_PIPELINE_MODE,
    DEFAULT_PROMPT_KEY,
    RealtimeSession,
    map_session_update_to_flat_config,
    unsupported_live_session_fields,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transport import create_realtime_transport
from nemotron_voice_agent.pipecat.runtime.utils import load_prompt_catalog
from tests.unit.pipecat import test_realtime_provider_policy
from tests.unit.pipecat.realtime_helpers import FakeWebSocket
from tests.unit.realtime_provider_fixtures import ProviderTurn, completed_response, provider_app, sse_chunk
from tests.unit.realtime_sdk import receive_until


class MapSessionUpdateTests(unittest.TestCase):
    def test_defaults_pipeline_and_prompt_without_tools(self) -> None:
        flat = map_session_update_to_flat_config({})
        self.assertEqual(flat["pipeline_mode"], DEFAULT_PIPELINE_MODE)
        self.assertEqual(flat["prompt_key"], DEFAULT_PROMPT_KEY)

    def test_instructions_map_to_prompt_content(self) -> None:
        flat = map_session_update_to_flat_config({"instructions": "Be brief."})
        self.assertEqual(flat["prompt_content"], "Be brief.")
        self.assertNotIn("system_prompt", flat)

    def test_voice_maps_to_tts_voice_id(self) -> None:
        flat = map_session_update_to_flat_config({"voice": "Magpie-Multilingual.EN-US.Aria"})
        self.assertEqual(flat["tts_voice_id"], "Magpie-Multilingual.EN-US.Aria")
        nested = map_session_update_to_flat_config({"audio": {"output": {"voice": "Magpie-Multilingual.EN-US.Aria"}}})
        self.assertEqual(nested["tts_voice_id"], "Magpie-Multilingual.EN-US.Aria")

    def test_model_is_ignored(self) -> None:
        flat = map_session_update_to_flat_config({"model": "gpt-realtime"})
        self.assertNotIn("model", flat)
        self.assertNotIn("model_id", flat)

    def test_nvidia_endpoint_overrides_are_ignored(self) -> None:
        flat = map_session_update_to_flat_config(
            {
                "nvidia": {
                    "pipeline_mode": "generic-assistant",
                    "tts_id": "cloud-nim:magpie-multilingual-tts",
                    "base_url": "https://evil.example/v1",
                    "tts_server": "attacker:443",
                    "asr_server": "attacker-asr:443",
                    "tts_function_id": "steal",
                    "asr_function_id": "steal",
                }
            }
        )
        self.assertEqual(flat["tts_id"], "cloud-nim:magpie-multilingual-tts")
        for key in ("base_url", "tts_server", "asr_server", "tts_function_id", "asr_function_id"):
            self.assertNotIn(key, flat)

    def test_nvidia_fields_pass_through_without_voice_duplicate(self) -> None:
        flat = map_session_update_to_flat_config(
            {
                "nvidia": {
                    "pipeline_mode": "generic-assistant",
                    "llm_id": "cloud-nim:nemotron-lightning",
                    "asr_id": "cloud-nim:nemotron-asr",
                    "tts_id": "cloud-nim:magpie-multilingual-tts",
                    "prompt_key": "generic_assistant",
                    "tts_voice_id": "should-be-ignored",
                }
            }
        )
        self.assertEqual(flat["llm_id"], "cloud-nim:nemotron-lightning")
        self.assertEqual(flat["prompt_key"], "generic_assistant")
        self.assertNotIn("tts_voice_id", flat)

    def test_tools_map_to_normalized_client_functions(self) -> None:
        omitted = map_session_update_to_flat_config({})
        empty = map_session_update_to_flat_config({"tools": []})
        populated = map_session_update_to_flat_config(
            {
                "tools": [
                    {
                        "type": "function",
                        "name": "get_weather",
                        "description": "Weather",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ]
            }
        )
        self.assertNotIn("client_tools", omitted)
        self.assertEqual(empty["client_tools"], [])
        self.assertEqual([tool["name"] for tool in populated["client_tools"]], ["get_weather"])
        self.assertEqual(empty["prompt_key"], DEFAULT_PROMPT_KEY)
        self.assertEqual(populated["prompt_key"], DEFAULT_PROMPT_KEY)

    def test_accepts_transcription_selector_as_noop(self) -> None:
        flat = map_session_update_to_flat_config({"audio": {"input": {"transcription": {"model": "whisper-1"}}}})
        self.assertNotIn("input_audio_transcription", flat)

    def test_null_input_audio_transcription_ok(self) -> None:
        flat = map_session_update_to_flat_config({"input_audio_transcription": None})
        self.assertEqual(flat["pipeline_mode"], DEFAULT_PIPELINE_MODE)

    def test_server_vad_is_the_only_turn_mode(self) -> None:
        map_session_update_to_flat_config({"turn_detection": {"type": "server_vad"}})
        with self.assertRaisesRegex(ValueError, "push-to-talk"):
            map_session_update_to_flat_config({"turn_detection": None})
        with self.assertRaisesRegex(ValueError, "server_vad"):
            map_session_update_to_flat_config({"turn_detection": {"type": "semantic_vad"}})
        with self.assertRaisesRegex(ValueError, "tuning is not supported"):
            map_session_update_to_flat_config({"turn_detection": {"type": "server_vad", "threshold": 0.5}})

    def test_temperature_maps_to_llm_temperature(self) -> None:
        flat = map_session_update_to_flat_config({"temperature": 0.8})
        self.assertEqual(flat["temperature"], 0.8)

    def test_rejects_invalid_temperature(self) -> None:
        with self.assertRaises(ValueError):
            map_session_update_to_flat_config({"temperature": "hot"})
        with self.assertRaises(ValueError):
            map_session_update_to_flat_config({"temperature": -1})

    def test_rejects_text_only_modalities(self) -> None:
        with self.assertRaises(ValueError):
            map_session_update_to_flat_config({"output_modalities": ["text"]})
        with self.assertRaises(ValueError):
            map_session_update_to_flat_config({"modalities": ["text"]})

    def test_audio_and_text_modalities_ok(self) -> None:
        flat = map_session_update_to_flat_config(
            {"output_modalities": ["audio", "text"], "modalities": ["text", "audio"]}
        )
        self.assertEqual(flat["pipeline_mode"], DEFAULT_PIPELINE_MODE)

    def test_tool_choice_string_and_realtime_object(self) -> None:
        self.assertEqual(map_session_update_to_flat_config({"tool_choice": "auto"})["tool_choice"], "auto")
        self.assertEqual(
            map_session_update_to_flat_config({"tool_choice": {"type": "function", "name": "get_weather"}})[
                "tool_choice"
            ],
            {"type": "function", "function": {"name": "get_weather"}},
        )
        self.assertEqual(
            map_session_update_to_flat_config(
                {"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}
            )["tool_choice"],
            {"type": "function", "function": {"name": "get_weather"}},
        )

    def test_rejects_invalid_tool_choice(self) -> None:
        with self.assertRaises(ValueError):
            map_session_update_to_flat_config({"tool_choice": "sometimes"})
        with self.assertRaises(ValueError):
            map_session_update_to_flat_config({"tool_choice": {"type": "function"}})


class RealtimeSessionApplyTests(unittest.TestCase):
    def test_apply_update_reflects_sanitized_nvidia(self) -> None:
        session = RealtimeSession()
        public = session.apply_update(
            {
                "instructions": "Hello",
                "nvidia": {"pipeline_mode": "generic-assistant", "llm_id": "cloud-nim:x"},
            },
            sanitized_flat={
                "pipeline_mode": "generic-assistant",
                "llm_id": "cloud-nim:x",
                "model_id": "hydrated-model",
                "prompt_key": DEFAULT_PROMPT_KEY,
                "prompt_content": "Hello",
            },
        )
        self.assertEqual(public["instructions"], "Hello")
        self.assertEqual(public["nvidia"]["pipeline_mode"], "generic-assistant")
        self.assertEqual(public["nvidia"]["model_id"], "hydrated-model")
        self.assertEqual(public["nvidia"]["prompt_key"], DEFAULT_PROMPT_KEY)

    def test_apply_update_strips_example_specific_nvidia_keys(self) -> None:
        session = RealtimeSession()
        public = session.apply_update(
            {
                "nvidia": {
                    "pipeline_mode": "frontend-backend-live",
                    "thinker_llm_id": "cloud-nim:x",
                }
            },
            sanitized_flat={"pipeline_mode": "frontend-backend-live"},
        )
        self.assertEqual(public["nvidia"]["pipeline_mode"], "frontend-backend-live")
        self.assertNotIn("thinker_llm_id", public["nvidia"])

    def test_public_nvidia_omits_service_endpoints(self) -> None:
        session = RealtimeSession()
        public = session.apply_update(
            {"nvidia": {"pipeline_mode": "generic-assistant"}},
            sanitized_flat={
                "pipeline_mode": "generic-assistant",
                "prompt_key": DEFAULT_PROMPT_KEY,
                "base_url": "https://internal.example/v1",
                "asr_server": "asr.internal:443",
                "tts_server": "tts.internal:443",
                "asr_function_id": "asr-fn",
                "tts_function_id": "tts-fn",
                "llm_id": "cloud-nim:nemotron-lightning",
            },
        )
        nvidia = public["nvidia"]
        self.assertEqual(nvidia["llm_id"], "cloud-nim:nemotron-lightning")
        for key in ("base_url", "asr_server", "tts_server", "asr_function_id", "tts_function_id"):
            self.assertNotIn(key, nvidia)

    def test_public_nvidia_includes_server_tool_metadata(self) -> None:
        session = RealtimeSession()
        public = session.apply_update(
            {},
            sanitized_flat={
                "pipeline_mode": "generic-assistant",
                "prompt_key": DEFAULT_PROMPT_KEY,
                "server_tools": ["get_weather", "set_memory"],
            },
        )
        self.assertEqual(public["tools"], [])
        self.assertEqual(public["nvidia"]["server_tools"], ["get_weather", "set_memory"])

    def test_apply_update_canonicalizes_legacy_audio_fields(self) -> None:
        session = RealtimeSession()
        public = session.apply_update(
            {
                "input_audio_format": {"type": "audio/pcm", "rate": 16000},
                "output_audio_format": {"type": "audio/pcm", "rate": 48000},
                "input_audio_transcription": {"model": "whisper-1"},
                "turn_detection": {"type": "server_vad"},
            },
            sanitized_flat={
                "pipeline_mode": "generic-assistant",
                "prompt_key": DEFAULT_PROMPT_KEY,
            },
        )
        self.assertEqual(public["audio"]["input"]["format"]["rate"], 16000)
        self.assertEqual(public["audio"]["output"]["format"]["rate"], 48000)
        self.assertEqual(
            public["audio"]["input"]["transcription"],
            {"model": "whisper-1"},
        )
        self.assertEqual(
            public["audio"]["input"]["turn_detection"],
            {"type": "server_vad"},
        )

    def test_rejects_bool_and_truncated_max_output_tokens(self) -> None:
        with self.assertRaises(ValueError):
            map_session_update_to_flat_config({"max_output_tokens": True})
        with self.assertRaises(ValueError):
            map_session_update_to_flat_config({"max_output_tokens": 2.9})


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    def test_subprotocol_does_not_echo_api_key_token(self) -> None:
        from types import SimpleNamespace

        ws = SimpleNamespace(
            headers={"sec-websocket-protocol": "openai-insecure-api-key.sk-secret,openai-beta.realtime-v1"}
        )
        self.assertIsNone(_select_realtime_subprotocol(ws))  # type: ignore[arg-type]
        ws2 = SimpleNamespace(headers={"sec-websocket-protocol": "openai-insecure-api-key.sk-secret,realtime"})
        self.assertEqual(_select_realtime_subprotocol(ws2), "realtime")  # type: ignore[arg-type]

    async def test_transport_emits_only_requested_event_dialect(self) -> None:
        for headers, beta in (
            ({"sec-websocket-protocol": "realtime"}, False),
            ({"sec-websocket-protocol": "openai-beta.realtime-v1"}, True),
            ({"openai-beta": "realtime=v1"}, True),
        ):
            with self.subTest(headers=headers):
                ws = FakeWebSocket([])
                ws.headers.update(headers)
                transport = create_realtime_transport(ws)  # type: ignore[arg-type]
                serializer = transport._realtime_serializer  # type: ignore[attr-defined]
                serializer.conversation.begin_response()
                response_id = serializer.conversation.response_id
                for event_type in ("response.output_audio.delta", "response.audio.delta"):
                    await serializer.emit({"type": event_type, "response_id": response_id, "delta": "AA=="})
                await serializer.emit(
                    {
                        "type": "conversation.item.created",
                        "item": {"id": "item-1", "status": "completed"},
                    }
                )
                await serializer.emit({"type": "response.output_audio.delta", "response_id": "stale", "delta": "AA=="})
                expected = (
                    ["response.audio.delta", "conversation.item.created"]
                    if beta
                    else ["response.output_audio.delta", "conversation.item.added", "conversation.item.done"]
                )
                self.assertEqual([event["type"] for event in ws.sent], expected)

    async def test_session_created_then_updated(self) -> None:
        ws = FakeWebSocket(
            [
                json.dumps(
                    {
                        "type": "session.update",
                        "event_id": "client_1",
                        "session": {
                            "instructions": "Speak briefly.",
                            "nvidia": {
                                "pipeline_mode": "generic-assistant",
                                "llm_id": "cloud-nim:nemotron-lightning",
                            },
                        },
                    }
                )
            ]
        )

        def sanitize(data: dict, fallback_example_key: str = "") -> dict:
            out = dict(data)
            out.setdefault("pipeline_mode", "generic-assistant")
            out["model_id"] = "from-sanitize"
            out["prompt_key"] = out.get("prompt_key") or DEFAULT_PROMPT_KEY
            return out

        with patch(
            "nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway.resolve_realtime_tts_voice",
            return_value=None,
        ):
            await handle_realtime_websocket(ws, sanitize_session_config=sanitize)

        self.assertTrue(ws.accepted)
        self.assertGreaterEqual(len(ws.sent), 2)
        self.assertEqual(ws.sent[0]["type"], SERVER_SESSION_CREATED)
        self.assertIn("session", ws.sent[0])
        self.assertEqual(ws.sent[0]["session"]["nvidia"]["pipeline_mode"], "generic-assistant")

        self.assertEqual(ws.sent[1]["type"], SERVER_SESSION_UPDATED)
        self.assertEqual(ws.sent[1]["session"]["instructions"], "Speak briefly.")
        self.assertEqual(ws.sent[1]["session"]["nvidia"]["llm_id"], "cloud-nim:nemotron-lightning")
        self.assertEqual(ws.sent[1]["session"]["nvidia"]["model_id"], "from-sanitize")

    async def test_unsupported_event_returns_error(self) -> None:
        ws = FakeWebSocket(
            [
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "event_id": "client_audio",
                        "audio": "AAAA",
                    }
                )
            ]
        )

        await handle_realtime_websocket(ws, sanitize_session_config=lambda data, **_: dict(data))

        self.assertEqual(ws.sent[0]["type"], SERVER_SESSION_CREATED)
        self.assertEqual(ws.sent[1]["type"], SERVER_ERROR)
        self.assertEqual(ws.sent[1]["error"]["code"], "unsupported_event")
        self.assertEqual(ws.sent[1]["error"]["event_id"], "client_audio")

    async def test_parallel_tool_policy_reaches_the_pipeline_as_a_validated_setting(self) -> None:
        ws = FakeWebSocket(
            [
                json.dumps(
                    {
                        "type": "session.update",
                        "event_id": "bad-policy",
                        "session": {"parallel_tool_calls": 0},
                    }
                ),
                json.dumps({"type": "session.update", "session": {"parallel_tool_calls": False}}),
            ]
        )
        accepted = []

        async def start_bot(_ws, config, _session):
            accepted.append(config["parallel_tool_calls"])

        with patch(
            "nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway.resolve_realtime_tts_voice",
            return_value=None,
        ):
            await handle_realtime_websocket(
                ws,
                sanitize_session_config=lambda data, **_: {"pipeline_mode": data["pipeline_mode"]},
                validate_client_tools=lambda _config: None,
                start_bot=start_bot,
            )

        self.assertNotIn("parallel_tool_calls", ws.sent[0]["session"])
        error = ws.sent[1]["error"]
        self.assertEqual((error["param"], error["event_id"]), ("session.parallel_tool_calls", "bad-policy"))
        self.assertIs(ws.sent[2]["session"]["parallel_tool_calls"], False)
        self.assertEqual(accepted, [False])

    async def test_invalid_json_returns_error(self) -> None:
        ws = FakeWebSocket(["{not-json"])
        await handle_realtime_websocket(ws, sanitize_session_config=lambda data, **_: dict(data))
        self.assertEqual(ws.sent[1]["type"], SERVER_ERROR)
        self.assertEqual(ws.sent[1]["error"]["code"], "invalid_json")


class RealtimeSessionHandoffSDKTests(unittest.IsolatedAsyncioTestCase):
    async def test_acknowledges_the_catalog_prompt_actually_used(self) -> None:
        unknown = "prompt-that-does-not-exist"
        catalog = load_prompt_catalog(test_realtime_provider_policy.pipeline.__file__)
        for patch_fields, warning_param, expected_key in (
            ({}, None, DEFAULT_PROMPT_KEY),
            (
                {"prompt": {"id": unknown}},
                "session.prompt.id",
                DEFAULT_PROMPT_KEY,
            ),
            (
                {"prompt": {"id": unknown}, "nvidia": {"prompt_key": "generic_assistant"}},
                "session.prompt.id",
                DEFAULT_PROMPT_KEY,
            ),
            ({"nvidia": {"prompt_key": unknown}}, "session.nvidia.prompt_key", DEFAULT_PROMPT_KEY),
            (
                {
                    "prompt": {"id": "multi_speaker_assistant"},
                    "nvidia": {"asr_speaker_diarization": "false"},
                },
                "session.prompt.id",
                DEFAULT_PROMPT_KEY,
            ),
            ({"prompt": {"id": "generic_assistant"}}, None, "generic_assistant"),
            ({"prompt": {"id": DEFAULT_PROMPT_KEY}}, None, DEFAULT_PROMPT_KEY),
        ):
            with self.subTest(patch_fields=patch_fields):
                expected_tools = catalog[expected_key].get("tools_available", [])
                provider, requests = provider_app(ProviderTurn((sse_chunk({"content": "Ready."}, "stop"),)))
                fixture = test_realtime_provider_policy.PipecatProviderPolicyTests()
                async with fixture.connected_provider(provider) as connection:
                    [created] = await receive_until(connection, "session.created", raw=True)
                    self.assertEqual(created["session"]["nvidia"]["prompt_key"], DEFAULT_PROMPT_KEY)
                    await connection.send(
                        {
                            "type": "session.update",
                            "event_id": "select-prompt",
                            "session": {"type": "realtime", **patch_fields},
                        }
                    )
                    if warning_param:
                        warning = (await receive_until(connection, "error"))[-1]["error"]
                        self.assertEqual(
                            (warning["code"], warning["event_id"], warning["param"]),
                            ("unknown_prompt_id", "select-prompt", warning_param),
                        )
                        self.assertIn(expected_key, warning["message"])
                    session = (await receive_until(connection, "session.updated", raw=True))[-1]["session"]
                    self.assertEqual(session["nvidia"]["prompt_key"], expected_key)
                    if "prompt" in patch_fields:
                        self.assertEqual(session["prompt"]["id"], expected_key)
                    self.assertEqual(session["nvidia"]["server_tools"], expected_tools)
                    _, events = await completed_response(connection)
                    self.assertEqual(events[-1]["response"]["status"], "completed")
                self.assertTrue(
                    any(
                        message["role"] == "system" and catalog[expected_key]["content"].strip() in message["content"]
                        for message in requests[0]["messages"]
                    )
                )
                tool_names = [tool["function"]["name"] for tool in requests[0].get("tools", [])]
                self.assertCountEqual(tool_names, expected_tools)

    async def test_invalid_instructions_and_temperature_leave_setup_retryable(self) -> None:
        provider, requests = provider_app(ProviderTurn((sse_chunk({"content": "Ready."}, "stop"),)))
        fixture = test_realtime_provider_policy.PipecatProviderPolicyTests()
        async with fixture.connected_provider(provider) as connection:
            await receive_until(connection, "session.created")
            for key, value in (
                ("instructions", {"bad": "prompt"}),
                ("instructions", None),
                ("temperature", "nan"),
                ("temperature", "Infinity"),
                ("temperature", 10**310),
            ):
                await connection.send(
                    {"type": "session.update", "event_id": "invalid-settings", "session": {key: value}}
                )
                error = (await receive_until(connection, "error"))[-1]["error"]
                self.assertEqual(
                    (error["code"], error["param"], error["event_id"]),
                    ("invalid_session", f"session.{key}", "invalid-settings"),
                )

            await connection.send(
                {
                    "type": "session.update",
                    "session": {"instructions": "Use the corrected prompt.", "temperature": "0.7"},
                }
            )
            event = (await receive_until(connection, "session.updated", raw=True))[-1]
            self.assertEqual(
                SessionUpdatedEvent.model_validate(event).session.instructions, "Use the corrected prompt."
            )
            _, events = await completed_response(connection)
            self.assertEqual(events[-1]["response"]["status"], "completed")

        self.assertEqual([request["temperature"] for request in requests], [0.7])
        self.assertTrue(any(message["content"] == "Use the corrected prompt." for message in requests[0]["messages"]))


class LiveSessionUpdateFieldTests(unittest.TestCase):
    def test_voice_is_live_and_turn_detection_is_immutable(self) -> None:
        current = {
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "turn_detection": {"type": "server_vad"},
                }
            }
        }
        self.assertEqual(
            unsupported_live_session_fields(
                {
                    "voice": "Magpie-Multilingual.EN-US.Aria",
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 24000},
                            "turn_detection": {"type": "server_vad"},
                        },
                        "output": {"voice": "Magpie-Multilingual.EN-US.Aria"},
                    },
                },
                current=current,
            ),
            [],
        )
        bad = unsupported_live_session_fields(
            {"turn_detection": None},
            current=current,
        )
        self.assertIn("turn_detection", bad)

    def test_echoed_agent_fields_allowed_when_unchanged(self) -> None:
        current = {
            "instructions": "Be brief.",
            "tools": [{"type": "function", "name": "get_weather"}],
            "temperature": 0.8,
            "nvidia": {"pipeline_mode": "generic-assistant"},
            "audio": {"input": {"turn_detection": {"type": "server_vad"}}},
        }
        self.assertEqual(
            unsupported_live_session_fields(
                {
                    "instructions": "Be brief.",
                    "tools": [{"type": "function", "name": "get_weather"}],
                    "temperature": 0.8,
                    "turn_detection": {"type": "server_vad"},
                    "nvidia": {"pipeline_mode": "generic-assistant"},
                },
                current=current,
            ),
            [],
        )

    def test_new_non_live_field_rejected_when_absent(self) -> None:
        bad = unsupported_live_session_fields(
            {"temperature": 0.8},
            current={"instructions": "Be brief."},
        )
        self.assertIn("temperature", bad)

    def test_changed_instructions_tools_nvidia_rejected(self) -> None:
        current = {
            "instructions": "old",
            "tools": [],
            "nvidia": {"pipeline_mode": "generic-assistant"},
        }
        bad = unsupported_live_session_fields(
            {
                "instructions": "new",
                "tools": [{"type": "function", "name": "get_weather"}],
                "nvidia": {"pipeline_mode": "omni-assistant"},
            },
            current=current,
        )
        self.assertEqual(set(bad), {"instructions", "tools", "nvidia.pipeline_mode"})

    def test_non_null_transcription_is_accepted_noop(self) -> None:
        bad = unsupported_live_session_fields(
            {"audio": {"input": {"transcription": {"model": "whisper-1"}}}},
            current={},
        )
        self.assertEqual(bad, [])

    def test_null_transcription_allowed(self) -> None:
        self.assertEqual(
            unsupported_live_session_fields(
                {"audio": {"input": {"transcription": None}}},
                current={},
            ),
            [],
        )


class SanitizeIntegrationTests(unittest.TestCase):
    """Exercise mapping through the real catalog sanitize path (no server import)."""

    def test_sanitize_with_generic_catalog(self) -> None:
        import nemotron_voice_agent.pipecat.runtime.examples_registry as examples_registry
        from nemotron_voice_agent.pipecat.runtime.utils import (
            clear_service_context,
            filter_session_config,
            set_service_context,
        )

        flat = map_session_update_to_flat_config(
            {
                "instructions": "Be helpful.",
                "nvidia": {"pipeline_mode": "generic-assistant"},
            }
        )
        example = examples_registry.find("generic-assistant")
        if not flat.get("prompt_key") and not flat.get("prompt_content"):
            prompt_key = examples_registry.prompt_default_key(example["key"])
            if prompt_key:
                flat["prompt_key"] = prompt_key
        set_service_context(example)
        try:
            sanitized = filter_session_config(flat)
            self.assertEqual(sanitized.get("pipeline_mode"), "generic-assistant")
            self.assertEqual(sanitized.get("prompt_content"), "Be helpful.")
            self.assertNotEqual(sanitized.get("system_prompt"), "Be helpful.")
        finally:
            clear_service_context()


if __name__ == "__main__":
    unittest.main()
