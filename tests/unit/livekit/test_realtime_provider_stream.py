# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise LiveKit's real provider stream parser through the Realtime socket."""

from __future__ import annotations

import contextlib
import json
import unittest
from unittest.mock import patch

import grpc
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from livekit.agents import AgentSession
from riva.client.proto import riva_tts_pb2, riva_tts_pb2_grpc

from nemotron_voice_agent.core.realtime.provider_stream import ProviderDeadlines
from nemotron_voice_agent.livekit.runtime.realtime.provider import RealtimeChatModel
from nemotron_voice_agent.livekit.runtime.realtime.server import create_app
from nemotron_voice_agent.livekit.runtime.realtime.services import RealtimeNvidiaTTS
from tests.unit.livekit.realtime_fixtures import SCRIPTED_AUDIO, ScriptedTTS
from tests.unit.realtime_provider_fixtures import (
    ProviderTurn,
    assert_trailing_usage_is_optional,
    begin_tool_session,
    completed_response,
    deadline_provider,
    disabled_tools_provider,
    failing_provider,
    malformed_tool_provider,
    prematurely_closed_provider,
    provider_app,
    provider_with_trailing_usage,
    reasoning_summary_provider,
    serial_tools_provider,
    sse_chunk,
    tool_packet,
    verify_disabled_tools,
    verify_incomplete_provider_stream,
    verify_invalid_model_text,
    verify_malformed_provider_tools,
    verify_meaningful_output_deadlines,
    verify_provider_failure,
    verify_reasoning_summary,
    verify_serial_tools,
)
from tests.unit.realtime_sdk import TOOL, TOOL_NAME, loopback_server, realtime_sdk_connection, receive_until

_PUNCTUATION_ONLY = "？ — …"
_SEPARATOR = "-" * 50 + "."


class _Speech(riva_tts_pb2_grpc.RivaSpeechSynthesisServicer):
    def __init__(self) -> None:
        self.requests: list[str] = []

    async def SynthesizeOnline(self, incoming, context):  # noqa: N802
        """Respond like native Magpie when a punctuation-only segment reaches synthesis."""
        async for request in incoming:
            if not request.text:
                continue
            self.requests.append(request.text)
            if request.text in {_PUNCTUATION_ONLY, _SEPARATOR}:
                await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid text, only punctuation")
            yield riva_tts_pb2.SynthesizeSpeechResponse(audio=SCRIPTED_AUDIO)


def _fragment(index: int, arguments: str, *, start: bool = False) -> dict:
    function = {"arguments": arguments}
    fragment = {"index": index, "function": function}
    if start:
        function["name"] = TOOL_NAME
        fragment.update(id=f"call-{index}", type="function")
    return fragment


class LiveKitRealtimeProviderStreamTests(unittest.IsolatedAsyncioTestCase):
    """Check real Chat Completions SSE normalization for every terminal disposition."""

    @contextlib.asynccontextmanager
    async def connected_provider(self, provider, *, extra_body=None, tts=None):
        """Open the SDK socket using the real native Chat Completions parser."""
        async with loopback_server(provider) as port:
            model = RealtimeChatModel(
                api_key="test", base_url=f"http://127.0.0.1:{port}/v1", model="scripted", extra_body=extra_body
            )
            tts = tts if tts is not None else ScriptedTTS()
            native = AgentSession(tts=tts, turn_handling={"turn_detection": "manual"})
            with patch(
                "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services",
                return_value=(native, model, tts),
            ):
                async with realtime_sdk_connection(create_app()) as connection:
                    yield connection

    async def test_reasoning_summary_is_opt_in_and_response_owned(self) -> None:
        """Keep provider summaries scoped to opted-in responses."""
        for enabled, cancel in ((False, False), (True, False), (True, True)):
            with self.subTest(enabled=enabled, cancel=cancel):
                async with self.connected_provider(reasoning_summary_provider(cancel=cancel)) as connection:
                    await verify_reasoning_summary(connection, enabled=enabled, cancel=cancel)

    async def test_malformed_trailing_usage_does_not_fail_spoken_replies(self) -> None:
        """Native accounting must allow an already completed provider reply through."""
        provider, requests = provider_with_trailing_usage()
        async with self.connected_provider(provider) as connection:
            await assert_trailing_usage_is_optional(connection)
        self.assertEqual(len(requests), 3)

    async def test_provider_cannot_publish_a_disabled_tool(self) -> None:
        """Verify the actual provider request and recover on the same socket."""
        provider, requests = disabled_tools_provider()
        async with self.connected_provider(
            provider, extra_body={"tool_choice": "auto", "provider_fixture": "kept"}
        ) as connection:
            await verify_disabled_tools(connection)
        self.assertEqual([request["tool_choice"] for request in requests], ["none", "none"])
        self.assertEqual([request["provider_fixture"] for request in requests], ["kept", "kept"])

    async def test_provider_extras_preserve_the_negotiated_tool_catalog(self) -> None:
        """Keep provider extras from adding or overriding session-owned tool fields."""
        extras = {
            "tools": [{"type": "function", "function": {"name": "unregistered_tool"}}],
            "tool_choice": "required",
            "parallel_tool_calls": True,
            "provider_fixture": "kept",
        }
        registered = {"type": "function", "function": {key: value for key, value in TOOL.items() if key != "type"}}
        for tools, expected in (([], {}), ([TOOL], {"tools": [registered], "tool_choice": "auto"})):
            with self.subTest(has_tools=bool(tools)):
                provider, requests = provider_app(ProviderTurn((sse_chunk({"content": "Ready."}, "stop"),)))
                async with self.connected_provider(provider, extra_body=extras) as connection:
                    await begin_tool_session(connection, choice="auto", tools=tools)
                    _, events = await completed_response(connection)
                    self.assertEqual(events[-1]["response"]["status"], "completed")

                [request] = requests
                policy = {
                    key: request[key] for key in ("tools", "tool_choice", "parallel_tool_calls") if key in request
                }
                self.assertEqual(policy, expected)
                self.assertEqual(request["provider_fixture"], "kept")

    async def test_native_synthesis_skips_punctuation_only_segments(self) -> None:
        """Retire silent audio replies without changing text or speech punctuation."""
        first_sentence = "«Cette première phrase reste intacte.»"
        second_sentence = "Votre réservation est confirmée !"
        stop = sse_chunk({}, "stop")
        provider, _ = provider_app(
            ProviderTurn((sse_chunk({"content": _PUNCTUATION_ONLY}), stop)),
            ProviderTurn(
                (
                    sse_chunk({"content": first_sentence[0]}),
                    sse_chunk({"content": f"{first_sentence[1:]}\n{_SEPARATOR}\n{second_sentence[:-1]}"}),
                    sse_chunk({"content": "!"}),
                    stop,
                )
            ),
            ProviderTurn((sse_chunk({"content": "€"}), stop)),
            ProviderTurn((sse_chunk({"content": _PUNCTUATION_ONLY}), stop)),
            ProviderTurn((sse_chunk({"content": "?"}), tool_packet(), sse_chunk({}, "tool_calls"))),
        )
        speech = _Speech()
        riva = grpc.aio.server()
        riva_tts_pb2_grpc.add_RivaSpeechSynthesisServicer_to_server(speech, riva)
        port = riva.add_insecure_port("127.0.0.1:0")
        await riva.start()
        try:
            tts = RealtimeNvidiaTTS(api_key="", server=f"127.0.0.1:{port}", use_ssl=False, sample_rate=24000)
            async with self.connected_provider(provider, tts=tts) as conn:
                await begin_tool_session(conn, choice="auto")
                _, events = await completed_response(conn)
                done = events[-1]["response"]
                self.assertEqual(done["status"], "failed")
                self.assertEqual(done["status_details"]["error"]["code"], "empty_llm_response")
                self.assertEqual(done["output"], [])
                self.assertFalse(any(event["type"] == "response.output_audio.delta" for event in events))
                self.assertEqual(speech.requests, [])

                _, events = await completed_response(conn)
                self.assertEqual(events[-1]["response"]["status"], "completed")
                self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))
                self.assertEqual(speech.requests, [first_sentence, second_sentence])

                _, events = await completed_response(conn)
                self.assertEqual(events[-1]["response"]["status"], "completed")
                self.assertEqual(speech.requests, [first_sentence, second_sentence, "€"])

                await conn.session.update(session={"type": "realtime", "output_modalities": ["text"]})
                await receive_until(conn, "session.updated")
                _, events = await completed_response(conn)
                done = events[-1]["response"]
                self.assertEqual(done["status"], "completed")
                self.assertEqual(done["output"][0]["content"][0]["text"], _PUNCTUATION_ONLY)

                await conn.session.update(session={"type": "realtime", "output_modalities": ["audio"]})
                await receive_until(conn, "session.updated")
                _, events = await completed_response(conn)
                done = events[-1]["response"]
                self.assertEqual(done["status"], "completed")
                self.assertEqual([item["type"] for item in done["output"]], ["function_call"])
                self.assertEqual(done["output"][0]["name"], TOOL_NAME)
                self.assertEqual(speech.requests, [first_sentence, second_sentence, "€"])
        finally:
            await riva.stop(0)

    async def test_explicit_session_generation_settings_override_provider_extras(self) -> None:
        """Update each session setting independently of the provider defaults."""
        turn = ProviderTurn((sse_chunk({"content": "Ready."}), sse_chunk({}, "stop")))
        provider, requests = provider_app(turn, turn, turn)
        defaults = {"temperature": 0.1, "max_completion_tokens": 500, "max_tokens": 700, "provider_fixture": "kept"}
        async with self.connected_provider(provider, extra_body=defaults) as conn:
            created = (await receive_until(conn, "session.created", raw=True))[-1]["session"]
            self.assertNotIn("temperature", created)
            for patch, expected_temperature in (
                ({"output_modalities": ["text"]}, None),
                ({"temperature": 0.0}, 0.0),
                ({"max_output_tokens": 16}, 0.0),
            ):
                await conn.session.update(session={"type": "realtime", **patch})
                session = (await receive_until(conn, "session.updated", raw=True))[-1]["session"]
                if expected_temperature is None:
                    self.assertNotIn("temperature", session)
                else:
                    self.assertEqual(session["temperature"], expected_temperature)
                _, events = await completed_response(conn)
                self.assertEqual(events[-1]["response"]["status"], "completed")

        self.assertEqual({key: requests[0][key] for key in defaults}, defaults)
        self.assertEqual(
            {key: requests[1][key] for key in defaults},
            {**defaults, "temperature": 0.0},
        )
        self.assertEqual(requests[2]["temperature"], 0.0)
        self.assertEqual(requests[2]["max_completion_tokens"], 16)
        self.assertNotIn("max_tokens", requests[2])
        self.assertEqual(requests[2]["provider_fixture"], "kept")

    async def test_provider_http_error_is_correlated_without_its_private_body(self) -> None:
        """The next response can use the same socket after an upstream HTTP error."""
        provider, requests = failing_provider()
        async with self.connected_provider(provider) as connection:
            await verify_provider_failure(connection)
        self.assertEqual(len(requests), 2)

    async def test_invalid_model_text_leaves_session_and_history_usable(self) -> None:
        """Reject malformed session and history strings before model serialization."""
        provider, requests = provider_app(ProviderTurn((sse_chunk({"content": "Ready."}), sse_chunk({}, "stop"))))
        async with self.connected_provider(provider) as connection:
            await verify_invalid_model_text(connection, requests)

    async def test_provider_must_report_a_valid_terminal_outcome(self) -> None:
        """Partial audio survives a missing or unsupported finish reason."""
        provider, requests = prematurely_closed_provider()
        async with self.connected_provider(provider) as connection:
            await verify_incomplete_provider_stream(connection)
        self.assertEqual(len(requests), 4)

    async def test_provider_must_supply_well_formed_tool_calls(self) -> None:
        """Reject incomplete and mistyped calls while accepting explicit empty arguments."""
        provider, requests = malformed_tool_provider()
        async with self.connected_provider(provider) as connection:
            await verify_malformed_provider_tools(connection)
        self.assertEqual(len(requests), 5)

    async def test_serial_tool_setting_reaches_provider_and_enforces_a_single_call(self) -> None:
        """An invalid parallel provider batch cannot publish into a serial session."""
        provider, requests = serial_tools_provider()
        async with self.connected_provider(provider, extra_body={"parallel_tool_calls": True}) as connection:
            await verify_serial_tools(connection)
        self.assertEqual([request["parallel_tool_calls"] for request in requests], [False, False])

    async def test_heartbeats_do_not_keep_a_pending_response_open(self) -> None:
        """Terminate stalled replies and honor a valid tool terminal with no EOF."""
        provider, requests = deadline_provider()
        with patch(
            "nemotron_voice_agent.core.realtime.provider_stream.DEFAULT_PROVIDER_DEADLINES",
            ProviderDeadlines(first_output=0.5, output_idle=0.5, terminal_drain=0.06),
        ):
            async with self.connected_provider(provider) as connection:
                await verify_meaningful_output_deadlines(connection)
        self.assertEqual(len(requests), 4)

    async def test_parallel_calls_cutoffs_and_truly_empty_stop(self) -> None:
        """Correlate two interleaved calls and prevent writes from incomplete replies."""
        provider = FastAPI()
        requests = []
        stops = iter(("tool_calls", "length", "content_filter", "stop"))
        acknowledgment = "I'll check both orders."
        results = {"call-0": '{"status":"shipped"}', "call-1": '{"status":"pending"}'}

        @provider.post("/v1/chat/completions")
        async def provider_stream(request: Request) -> StreamingResponse:
            requests.append(await request.json())
            reason = next(stops)

            async def events():
                parts = []
                if reason == "tool_calls":
                    parts = [
                        {"content": acknowledgment},
                        {"tool_calls": [_fragment(0, "{", start=True), _fragment(1, "{", start=True)]},
                        {"tool_calls": [_fragment(1, '"order_id":"B"}'), _fragment(0, '"order_id":"A"}')]},
                    ]
                elif reason != "stop":
                    parts = [
                        {"content": "I started checking."},
                        {"tool_calls": [_fragment(0, "{}", start=True), _fragment(1, "{}", start=True)]},
                    ]
                for delta, finished in [*((part, None) for part in parts), ({}, reason)]:
                    chunk = {
                        "id": "chat-provider",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "scripted",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finished}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        async with loopback_server(provider) as port:
            model = RealtimeChatModel(api_key="test", base_url=f"http://127.0.0.1:{port}/v1", model="scripted")
            tts = ScriptedTTS()
            native = AgentSession(tts=tts, turn_handling={"turn_detection": "manual"})
            with patch(
                "nemotron_voice_agent.livekit.runtime.realtime.adapter.create_services",
                return_value=(native, model, tts),
            ):
                async with realtime_sdk_connection(create_app()) as connection:
                    await receive_until(connection, "session.created")
                    await connection.session.update(session={"type": "realtime", "tools": [TOOL]})
                    await receive_until(connection, "session.updated")
                    await connection.conversation.item.create(
                        item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Orders?"}]}
                    )
                    await connection.response.create()
                    output = (await receive_until(connection, "response.done"))[-1]["response"]["output"]
                    tools = [item for item in output if item["type"] == "function_call"]
                    self.assertEqual(
                        [(item["call_id"], json.loads(item["arguments"])) for item in tools],
                        [("call-0", {"order_id": "A"}), ("call-1", {"order_id": "B"})],
                    )
                    for item in tools:
                        await connection.conversation.item.create(
                            item={
                                "type": "function_call_output",
                                "call_id": item["call_id"],
                                "output": results[item["call_id"]],
                            }
                        )

                    for reason in ("max_output_tokens", "content_filter"):
                        await connection.response.create()
                        events = await receive_until(connection, "response.done")
                        terminal = events[-1]["response"]
                        self.assertEqual(terminal["status"], "incomplete")
                        self.assertEqual(terminal["status_details"], {"type": "incomplete", "reason": reason})
                        self.assertFalse(any(event["type"].startswith("response.function_call") for event in events))
                        self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))

                    await connection.response.create()
                    last = (await receive_until(connection, "response.done"))[-1]["response"]
                    self.assertEqual(last["status"], "failed")
                    self.assertEqual(last["status_details"]["error"]["code"], "empty_llm_response")
                    self.assertEqual(last["output"], [])
        self.assertEqual(len(requests), 4)
        history = requests[1]["messages"]
        self.assertEqual([message["role"] for message in history], ["user", "assistant", "tool", "tool"])
        self.assertEqual(history[0], {"role": "user", "content": "Orders?"})
        self.assertEqual(history[1]["content"], acknowledgment)
        self.assertEqual(
            history[1]["tool_calls"],
            [
                {
                    "id": item["call_id"],
                    "type": "function",
                    "function": {"name": item["name"], "arguments": item["arguments"]},
                }
                for item in tools
            ],
        )
        self.assertEqual(
            history[2:],
            [{"role": "tool", "tool_call_id": call_id, "content": result} for call_id, result in results.items()],
        )
