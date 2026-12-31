# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use real Pipecat provider streaming to verify Realtime tool and stall policies."""

import asyncio
import contextlib
import json
import unittest
from unittest.mock import patch

from pipecat.frames.frames import ErrorFrame, LLMFullResponseEndFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.llm import NvidiaLLMService

from nemotron_voice_agent.core.realtime.provider_stream import ProviderDeadlines
from nemotron_voice_agent.pipecat.examples.generic import pipeline
from nemotron_voice_agent.pipecat.examples.multilingual import pipeline as multilingual_pipeline
from nemotron_voice_agent.pipecat.examples.omni_assistant import pipeline as omni_pipeline
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.llm import RealtimeNvidiaLLMService
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.omni import RealtimeNvidiaOmniLLMService
from tests.unit.pipecat import test_realtime_generic_e2e
from tests.unit.realtime_provider_fixtures import (
    ProviderTurn,
    assert_trailing_usage_is_optional,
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
from tests.unit.realtime_sdk import TOOL, TOOL_NAME, loopback_server, receive_until


class PipecatProviderPolicyTests(unittest.IsolatedAsyncioTestCase):
    """Protect the HTTP cascade's tool and provider lifecycle contracts."""

    @contextlib.asynccontextmanager
    async def connected_provider(self, provider, *, example="generic-assistant", bot=pipeline):
        """Redirect only the Chat endpoint, leaving the production parser in place."""
        async with loopback_server(provider) as port:
            base_url = f"http://127.0.0.1:{port}/v1"
            service_type = RealtimeNvidiaOmniLLMService if bot is omni_pipeline else RealtimeNvidiaLLMService
            create_client = service_type.create_client

            def redirect(service, *args, **kwargs):
                kwargs["base_url"] = base_url
                return create_client(service, *args, **kwargs)

            fixture = test_realtime_generic_e2e.RealtimeClientToolsEndToEndTests()
            try:
                with patch.object(service_type, "create_client", redirect):
                    async with fixture.connected_pipeline(
                        example,
                        bot,
                        NvidiaLLMService.get_chat_completions,
                        recipe="single-gpu" if bot is omni_pipeline else "cloud",
                    ) as connection:
                        yield connection
            finally:
                fixture.doCleanups()

    async def test_reasoning_summary_is_opt_in_and_response_owned(self) -> None:
        """Keep provider summaries scoped to opted-in responses."""
        for enabled, cancel in ((False, False), (True, False), (True, True)):
            with self.subTest(enabled=enabled, cancel=cancel):
                async with self.connected_provider(reasoning_summary_provider(cancel=cancel)) as connection:
                    await verify_reasoning_summary(connection, enabled=enabled, cancel=cancel)

    async def test_multilingual_http_streams_opted_in_reasoning_summaries(self) -> None:
        """Verify the multilingual HTTP pipeline uses the same extension."""
        async with self.connected_provider(
            reasoning_summary_provider(), example="multilingual-assistant", bot=multilingual_pipeline
        ) as connection:
            await verify_reasoning_summary(connection, enabled=True)

    async def test_omni_rejects_reasoning_summary_opt_in_before_handoff(self) -> None:
        """Reject the option before starting Omni and permit an ordinary retry."""
        async with self.connected_provider(
            reasoning_summary_provider(), example="omni-assistant", bot=omni_pipeline
        ) as connection:
            await receive_until(connection, "session.created", raw=True)
            await connection.session.update(session={"type": "realtime", "nvidia": {"reasoning_events": True}})
            error = (await receive_until(connection, "error"))[-1]["error"]
            self.assertEqual((error["code"], error["param"]), ("invalid_session", "session.nvidia.reasoning_events"))
            await connection.session.update(session={"type": "realtime"})
            await receive_until(connection, "session.updated")

    async def test_malformed_trailing_usage_does_not_fail_spoken_replies(self) -> None:
        """Ignore malformed optional accounting and keep valid usage on the next turn."""
        provider, requests = provider_with_trailing_usage()
        async with self.connected_provider(provider) as connection:
            terminal = await assert_trailing_usage_is_optional(connection)
        self.assertEqual(len(requests), 3)
        self.assertEqual(
            (terminal["usage"]["input_tokens"], terminal["usage"]["output_tokens"], terminal["usage"]["total_tokens"]),
            (9, 7, 16),
        )
        self.assertEqual(terminal["usage"]["input_token_details"]["cached_tokens"], 3)

    async def test_negotiated_generation_settings_win_over_provider_extras(self) -> None:
        """Forward the same negotiated values through each native HTTP model path."""
        for example, bot, token_field in (
            ("generic-assistant", pipeline, "max_output_tokens"),
            ("multilingual-assistant", multilingual_pipeline, "max_output_tokens"),
            ("omni-assistant", omni_pipeline, "max_response_output_tokens"),
        ):
            with self.subTest(example=example):
                provider, requests = provider_app(
                    ProviderTurn((sse_chunk({"content": "Ready."}), sse_chunk({}, "stop")))
                )
                extras = {
                    "temperature": 0.1,
                    "max_tokens": 200,
                    "max_completion_tokens": 300,
                    "extra_body": {
                        "temperature": 0.2,
                        "max_tokens": 400,
                        "max_completion_tokens": 500,
                        "provider_fixture": "kept",
                    },
                }
                async with self.connected_provider(provider, example=example, bot=bot) as connection:
                    await receive_until(connection, "session.created")
                    await connection.send(
                        {
                            "type": "session.update",
                            "session": {
                                "type": "realtime",
                                "temperature": 0.9,
                                token_field: 16,
                                "nvidia": {"extra_params": json.dumps(extras)},
                            },
                        }
                    )
                    await receive_until(connection, "session.updated")
                    await connection.session.update(session={"type": "realtime", "temperature": 0.7})
                    rejected = (await receive_until(connection, "error"))[-1]["error"]
                    self.assertEqual(rejected["code"], "unsupported_live_session_update")
                    await connection.conversation.item.create(
                        item={
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Please answer briefly."}],
                        }
                    )
                    await receive_until(connection, "conversation.item.done")
                    _, events = await completed_response(connection)
                    self.assertEqual(events[-1]["response"]["status"], "completed")
                self.assertEqual(len(requests), 1)
                self.assertEqual(requests[0]["temperature"], 0.9)
                self.assertEqual(requests[0]["max_tokens"], 16)
                self.assertNotIn("max_completion_tokens", requests[0])
                self.assertEqual(requests[0]["provider_fixture"], "kept")

    async def test_missing_temperature_and_infinite_tokens_keep_provider_defaults(self) -> None:
        """An absent setting and the existing infinite limit value leave provider defaults in place."""
        provider, requests = provider_app(ProviderTurn((sse_chunk({"content": "Ready."}), sse_chunk({}, "stop"))))
        extras = {"temperature": 0.1, "extra_body": {"temperature": 0.2, "max_completion_tokens": 500}}
        async with self.connected_provider(provider) as connection:
            await receive_until(connection, "session.created")
            await connection.session.update(
                session={"type": "realtime", "max_output_tokens": "inf", "nvidia": {"extra_params": json.dumps(extras)}}
            )
            await receive_until(connection, "session.updated")
            _, events = await completed_response(connection)
            self.assertEqual(events[-1]["response"]["status"], "completed")
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["temperature"], 0.2)
        self.assertEqual(requests[0]["max_completion_tokens"], 500)

    async def test_provider_cannot_publish_a_disabled_client_tool(self) -> None:
        """A policy-violating response fails while the same connection remains usable."""
        provider, requests = disabled_tools_provider()
        async with self.connected_provider(provider) as connection:
            await verify_disabled_tools(connection)
        self.assertEqual([request["tool_choice"] for request in requests], ["none", "none"])

    async def test_provider_extras_preserve_the_negotiated_tool_catalog(self) -> None:
        """Forward both client and server schemas despite duplicate provider fields."""
        provider, requests = provider_app(ProviderTurn((sse_chunk({"content": "Ready."}), sse_chunk({}, "stop"))))
        async with self.connected_provider(provider) as connection:
            await receive_until(connection, "session.created")
            await connection.session.update(
                session={
                    "type": "realtime",
                    "prompt": {"id": "generic_assistant"},
                    "tools": [TOOL],
                    "nvidia": {
                        "extra_params": json.dumps(
                            {"tools": [], "extra_body": {"tools": [], "provider_fixture": "kept"}}
                        )
                    },
                }
            )
            session = (await receive_until(connection, "session.updated"))[-1]["session"]
            self.assertEqual(session["tools"], [TOOL])
            self.assertIn("get_current_date_time", session["nvidia"]["server_tools"])
            _, events = await completed_response(connection)
            self.assertEqual(events[-1]["response"]["status"], "completed")

        functions = {tool["function"]["name"]: tool["function"] for tool in requests[0]["tools"]}
        self.assertEqual(functions.pop(TOOL_NAME), {key: value for key, value in TOOL.items() if key != "type"})
        self.assertEqual(set(functions), set(session["nvidia"]["server_tools"]))
        self.assertEqual(requests[0]["provider_fixture"], "kept")

    async def test_provider_http_error_is_correlated_without_its_private_body(self) -> None:
        """The next response can use the same socket after an upstream HTTP error."""
        provider, requests = failing_provider()
        async with self.connected_provider(provider) as connection:
            await verify_provider_failure(connection)
        self.assertEqual(len(requests), 2)

    async def test_invalid_model_text_leaves_session_and_history_usable(self) -> None:
        """Safely reject malformed session data and user messages before model serialization."""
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
        async with self.connected_provider(provider) as connection:
            await verify_serial_tools(connection)
        self.assertEqual([request["parallel_tool_calls"] for request in requests], [False, False])

    async def test_named_server_tool_does_not_execute_a_different_catalog_function(self) -> None:
        """The validated provider batch enforces the exact exposed function."""
        provider, requests = provider_app(ProviderTurn((tool_packet("calculate_bmi"), sse_chunk({}, "tool_calls"))))
        async with self.connected_provider(provider) as connection:
            await receive_until(connection, "session.created")
            await connection.session.update(
                session={
                    "type": "realtime",
                    "prompt": {"id": "generic_assistant"},
                    "tool_choice": {"type": "function", "name": "get_current_date_time"},
                }
            )
            await receive_until(connection, "session.updated")
            _, events = await completed_response(connection)
            failure = events[-1]["response"]
            self.assertEqual(failure["status_details"]["error"]["code"], "provider_tool_policy_violation")
            self.assertFalse(any(event["type"].startswith("nvidia.tool.") for event in events))
        self.assertEqual(
            requests[0]["tool_choice"], {"type": "function", "function": {"name": "get_current_date_time"}}
        )

    async def test_heartbeats_do_not_keep_a_pending_response_open(self) -> None:
        """Terminate stalled replies and preserve a good terminal while the provider lingers."""
        provider, requests = deadline_provider()
        with patch(
            "nemotron_voice_agent.core.realtime.provider_stream.DEFAULT_PROVIDER_DEADLINES",
            ProviderDeadlines(first_output=0.5, output_idle=0.5, terminal_drain=0.06),
        ):
            async with self.connected_provider(provider) as connection:
                await verify_meaningful_output_deadlines(connection)
        self.assertEqual(len(requests), 4)

    async def test_automatic_catalog_round_limit_preserves_history_and_allows_recovery(self) -> None:
        """A provider that keeps asking the same internal tool cannot trap the response."""
        repeated = tuple(
            ProviderTurn(
                (
                    tool_packet(
                        "calculate_bmi",
                        call_id=f"repeat-{index}",
                        arguments={"weight_kg": 70, "height_m": 1.75},
                    ),
                    sse_chunk({}, "tool_calls"),
                )
            )
            for index in range(9)
        )
        provider, requests = provider_app(
            *repeated,
            ProviderTurn((sse_chunk({"content": "The next turn works."}), sse_chunk({}, "stop"))),
        )
        async with self.connected_provider(provider) as connection:
            await receive_until(connection, "session.created")
            await connection.session.update(session={"type": "realtime", "prompt": {"id": "generic_assistant"}})
            await receive_until(connection, "session.updated")
            await connection.conversation.item.create(
                item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "What is my BMI?"}]}
            )
            first_id, events = await completed_response(connection)
            terminal = events[-1]["response"]
            self.assertEqual(terminal["status_details"]["error"]["code"], "server_tool_round_limit")
            self.assertEqual(sum(event["type"] == "nvidia.tool.completed" for event in events), 8)
            next_id, events = await completed_response(connection)
            self.assertNotEqual(first_id, next_id)
            self.assertEqual(events[-1]["response"]["status"], "completed")
        self.assertEqual(len(requests), 10)
        history = requests[-1]["messages"]
        self.assertTrue(
            any(message["role"] == "user" and message["content"] == "What is my BMI?" for message in history)
        )
        self.assertEqual(sum(message["role"] == "tool" for message in history), 8)

    async def test_catalog_tool_error_before_model_end_preserves_spoken_recovery(self) -> None:
        """A catalog tool error must not be mistaken for failure of its owning model call."""
        error_pushed = asyncio.Event()
        first_model_end = True
        native_push = RealtimeNvidiaLLMService.push_frame

        async def push_frame(service, frame, direction=FrameDirection.DOWNSTREAM):
            nonlocal first_model_end
            if isinstance(frame, LLMFullResponseEndFrame) and first_model_end:
                first_model_end = False
                await asyncio.wait_for(error_pushed.wait(), 2)
            await native_push(service, frame, direction)
            if isinstance(frame, ErrorFrame) and isinstance(frame.exception, ZeroDivisionError):
                error_pushed.set()

        recovery = "That height is too small. Please check it."
        provider, requests = provider_app(
            ProviderTurn(
                (
                    tool_packet("calculate_bmi", call_id="bmi", arguments={"weight_kg": 70, "height_m": 1e-200}),
                    sse_chunk({}, "tool_calls"),
                )
            ),
            ProviderTurn((sse_chunk({"content": recovery}), sse_chunk({}, "stop"))),
            ProviderTurn((sse_chunk({"content": "The next turn works."}), sse_chunk({}, "stop"))),
        )
        with patch.object(RealtimeNvidiaLLMService, "push_frame", push_frame):
            async with self.connected_provider(provider) as connection:
                await receive_until(connection, "session.created")
                await connection.session.update(session={"type": "realtime", "prompt": {"id": "generic_assistant"}})
                await receive_until(connection, "session.updated")
                await connection.conversation.item.create(
                    item={
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Calculate BMI."}],
                    }
                )
                await receive_until(connection, "conversation.item.done")
                await connection.response.create()
                events = await receive_until(connection, "error")
                self.assertEqual(events[-1]["error"]["code"], "pipeline_error")
                events.extend(await receive_until(connection, "response.done"))
                response = events[-1]["response"]
                self.assertTrue(error_pushed.is_set())
                self.assertEqual(response["status"], "completed")
                self.assertIsNone(response.get("status_details"))
                self.assertEqual(response["output"][0]["content"][0]["transcript"], recovery)
                self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))
                next_id, next_events = await completed_response(connection)
                self.assertNotEqual(next_id, response["id"])
                self.assertEqual(next_events[-1]["response"]["status"], "completed")
        self.assertEqual(len(requests), 3)
