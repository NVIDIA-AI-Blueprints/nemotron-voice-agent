# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103, D107

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pipecat.adapters.llm.schemas.tools_schema import AdapterType
from pipecat.frames.frames import (
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.llm import NvidiaLLMService

from nemotron_voice_agent.pipecat.runtime.gateways.realtime.client_tools import (
    RealtimeClientTools,
    RealtimeToolResultPolicy,
    normalize_client_tools,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway import handle_realtime_websocket
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.llm import RealtimeAsyncToolExtension
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import RealtimeProtocolError
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.session import map_session_update_to_flat_config
from tests.unit.pipecat.realtime_helpers import FakeWebSocket

TOOL = {
    "type": "function",
    "name": "get_order_status",
    "description": "Look up an order.",
    "parameters": {
        "type": "object",
        "properties": {"id": {"type": "string"}},
        "required": ["id"],
        "additionalProperties": False,
    },
}


class ToolSchemaTests(unittest.TestCase):
    def test_preserves_full_function_schema(self) -> None:
        flat = map_session_update_to_flat_config({"tools": [TOOL]})
        self.assertEqual(flat["client_tools"], [TOOL])
        nested = {"type": "function", "function": {key: value for key, value in TOOL.items() if key != "type"}}
        self.assertEqual(normalize_client_tools([nested]), [TOOL])

    def test_rejects_duplicate_invalid_and_non_function_tools(self) -> None:
        for tools in (
            [TOOL, TOOL],
            [{**TOOL, "name": "get_order_status\n"}],
            [{**TOOL, "parameters": {"type": "array"}}],
            [{**TOOL, "type": "mcp"}],
        ):
            with self.subTest(tools=tools), self.assertRaises(ValueError):
                normalize_client_tools(tools)


class GatewayToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_advertisement_follows_pipeline_capability(self) -> None:
        event = json.dumps({"type": "session.update", "session": {"tools": [TOOL]}})
        captured: dict = {}

        async def start_bot(_ws, config, session):
            captured["config"] = config
            captured["session"] = session

        for capable in (False, True):
            with self.subTest(capable=capable):
                ws = FakeWebSocket([event])
                captured.clear()
                with patch(
                    "nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway.asyncio.to_thread",
                    new=AsyncMock(return_value=None),
                ):
                    await handle_realtime_websocket(
                        ws,
                        sanitize_session_config=lambda data, **_: dict(data),
                        start_bot=start_bot,
                        validate_client_tools=(lambda _config: None) if capable else None,
                    )
                if capable:
                    self.assertEqual(captured["config"]["client_tools"], [TOOL])
                    self.assertEqual(captured["session"]["tools"], [TOOL])
                else:
                    self.assertNotIn("config", captured)
                    self.assertEqual(ws.sent[-1]["type"], "error")


class RealtimeClientToolsTests(unittest.IsolatedAsyncioTestCase):
    async def setup_handler(self, *, timeout: float = 1):
        tools = RealtimeClientTools([TOOL], scope_id="session-1", output_timeout_secs=timeout)
        llm = NvidiaLLMService(api_key="test")
        with patch.object(llm, "register_function", wraps=llm.register_function) as register:
            schema = await tools.configure(llm, None)
        name, handler = register.call_args.args
        self.assertEqual(name, TOOL["name"])
        self.assertFalse(register.call_args.kwargs["cancel_on_interruption"])
        self.assertEqual(schema.custom_tools[AdapterType.OPENAI][0]["function"]["parameters"], TOOL["parameters"])
        return tools, llm, handler

    async def test_tool_is_reserved_before_the_function_frame_reaches_observers(self) -> None:
        tools, llm, _handler = await self.setup_handler()
        extension = llm.get_extension(RealtimeAsyncToolExtension)
        self.assertIsNotNone(extension)
        frame = FunctionCallsStartedFrame(
            function_calls=[
                FunctionCallFromLLM(
                    function_name=TOOL["name"], tool_call_id="call-client", arguments={}, context=LLMContext()
                ),
                FunctionCallFromLLM(
                    function_name="catalog", tool_call_id="call-server", arguments={}, context=LLMContext()
                ),
            ]
        )
        self.assertTrue(tools.outputs_applied())
        self.assertEqual(await extension.filter_push_frame(frame, FrameDirection.DOWNSTREAM), [frame])
        self.assertFalse(tools.outputs_applied())
        self.assertEqual(tools.calls_missing_output(), ["call-client"])
        self.assertFalse(tools.has_call("call-client"))

    async def test_early_output_waits_for_response_and_is_applied_exactly(self) -> None:
        tools, llm, handler = await self.setup_handler()
        llm._sync_extension_tools()
        llm._compose_system_instruction()
        self.assertNotIn("ASYNC TOOLS", llm._settings.system_instruction or "")

        call_id = "call-1"
        output = '  {"order": "shipped", "name": "雪"}\n'
        context = LLMContext([async_tool_messages.build_started_message(call_id)])
        request_context = LLMContext([{"role": "user", "content": "A pipeline-specific reminder"}])
        tools.bind_context(context)
        received = asyncio.Event()
        callback = None

        async def result_callback(result, *, properties):
            nonlocal callback
            self.assertEqual(result, output)
            self.assertFalse(properties.run_llm)
            context.add_message(async_tool_messages.build_final_result_message(call_id, json.dumps(result)))
            callback = properties.on_context_updated
            received.set()

        tools.call_emitted(call_id=call_id, name=TOOL["name"], response_id="response-1")
        worker = asyncio.create_task(
            handler(
                SimpleNamespace(
                    tool_call_id=call_id,
                    function_name=TOOL["name"],
                    context=request_context,
                    result_callback=result_callback,
                )
            )
        )
        self.assertEqual(tools.calls_missing_output(), [call_id])
        await tools.stage_output(call_id=call_id, output=output)
        continuation = asyncio.create_task(tools.wait_outputs_applied(timeout=1))
        await asyncio.sleep(0)
        self.assertFalse(received.is_set())
        self.assertFalse(continuation.done())
        await tools.response_finished(response_id="response-1", status="completed")
        await asyncio.wait_for(received.wait(), timeout=1)
        self.assertFalse(continuation.done())
        await callback()
        await continuation
        await worker
        self.assertEqual(context.get_messages(), [{"role": "tool", "tool_call_id": call_id, "content": output}])
        self.assertEqual(request_context.get_messages(), [{"role": "user", "content": "A pipeline-specific reminder"}])
        with self.assertRaisesRegex(RealtimeProtocolError, "already submitted"):
            await tools.stage_output(call_id=call_id, output="duplicate")

    async def test_timeout_returns_a_tool_result_and_allows_continuation(self) -> None:
        tools, _, handler = await self.setup_handler(timeout=0)
        call_id = "call-expired"
        context = LLMContext([async_tool_messages.build_started_message(call_id)])

        async def result_callback(result, *, properties):
            self.assertEqual(json.loads(result), {"error": "client_tool_timeout"})
            self.assertFalse(properties.run_llm)
            await properties.on_context_updated()

        tools.call_emitted(call_id=call_id, name=TOOL["name"], response_id="response-1")
        tools.call_delivery_confirmed(call_id)
        await tools.response_finished(response_id="response-1", status="completed")
        self.assertEqual(tools.calls_missing_output(), [call_id])
        await handler(
            SimpleNamespace(
                tool_call_id=call_id, function_name=TOOL["name"], context=context, result_callback=result_callback
            )
        )
        self.assertEqual(tools.calls_missing_output(), [])
        await tools.wait_outputs_applied(timeout=1)
        with self.assertRaises(RealtimeProtocolError) as late:
            await tools.stage_output(call_id=call_id, output="late")
        self.assertEqual(late.exception.code, "client_tool_timeout")

    async def test_cancelled_response_cannot_accept_a_result(self) -> None:
        tools, _, handler = await self.setup_handler()
        call_id = "cancelled-call"
        context = LLMContext([async_tool_messages.build_started_message(call_id)])

        async def result_callback(result, *, properties):
            self.assertEqual(json.loads(result), {"error": "client_tool_call_cancelled"})
            await properties.on_context_updated()

        tools.call_emitted(call_id=call_id, name=TOOL["name"], response_id="response-1")
        await tools.response_finished(response_id="response-1", status="cancelled")
        await handler(
            SimpleNamespace(
                tool_call_id=call_id, function_name=TOOL["name"], context=context, result_callback=result_callback
            )
        )
        with self.assertRaises(RealtimeProtocolError) as rejected:
            await tools.stage_output(call_id=call_id, output="result")
        self.assertEqual(rejected.exception.code, "client_tool_call_cancelled")
        await tools.wait_outputs_applied(timeout=1)

    async def test_mixed_server_results_cannot_trigger_inference(self) -> None:
        tools = RealtimeClientTools([TOOL], scope_id="session-1", output_timeout_secs=1)
        policy = RealtimeToolResultPolicy(tools, LLMAssistantAggregator(LLMContext()))
        started = FunctionCallsStartedFrame(
            function_calls=[
                SimpleNamespace(function_name=TOOL["name"], tool_call_id="client-1"),
                SimpleNamespace(function_name="catalog_tool", tool_call_id="server-1"),
            ]
        )
        callback = AsyncMock()
        result = FunctionCallResultFrame(
            function_name="catalog_tool",
            tool_call_id="server-1",
            arguments={},
            result={"ok": True},
            run_llm=True,
            properties=FunctionCallResultProperties(run_llm=True, on_context_updated=callback),
        )
        with patch.object(policy, "push_frame", new=AsyncMock()):
            await policy.process_frame(started, FrameDirection.DOWNSTREAM)
            await policy.process_frame(result, FrameDirection.DOWNSTREAM)
        self.assertFalse(result.properties.run_llm)
        continuation = asyncio.create_task(tools.wait_outputs_applied(timeout=1))
        await asyncio.sleep(0)
        self.assertFalse(continuation.done())
        await result.properties.on_context_updated()
        callback.assert_awaited_once()
        await continuation

    async def test_accepted_output_survives_response_cancellation_after_deadline(self) -> None:
        tools, _, handler = await self.setup_handler(timeout=0.05)
        call_id = "call-accepted"
        output = '{"order":"shipped"}'
        context = LLMContext([async_tool_messages.build_started_message(call_id)])

        async def result_callback(result, *, properties):
            self.assertEqual(result, output)
            context.add_message(async_tool_messages.build_final_result_message(call_id, json.dumps(result)))
            await properties.on_context_updated()

        tools.call_emitted(call_id=call_id, name=TOOL["name"], response_id="response-1")
        tools.call_delivery_confirmed(call_id)
        await tools.stage_output(call_id=call_id, output=output)
        worker = asyncio.create_task(
            handler(
                SimpleNamespace(
                    tool_call_id=call_id, function_name=TOOL["name"], context=context, result_callback=result_callback
                )
            )
        )
        done, _ = await asyncio.wait({worker}, timeout=0.06)
        await tools.response_finished(response_id="response-1", status="cancelled")
        await asyncio.wait_for(worker, timeout=1)
        self.assertFalse(done)
        await tools.wait_outputs_applied(timeout=1)
        self.assertEqual(context.get_messages(), [{"role": "tool", "tool_call_id": call_id, "content": output}])

    async def test_missing_context_tool_message_requires_reconnecting(self) -> None:
        tools, _, handler = await self.setup_handler()
        call_id = "call-no-context"

        async def result_callback(_result, *, properties):
            await properties.on_context_updated()

        tools.call_emitted(call_id=call_id, name=TOOL["name"], response_id="response-1")
        await tools.stage_output(call_id=call_id, output="accepted")
        await tools.response_finished(response_id="response-1", status="completed")
        await handler(
            SimpleNamespace(
                tool_call_id=call_id, function_name=TOOL["name"], context=LLMContext(), result_callback=result_callback
            )
        )
        with self.assertRaises(RealtimeProtocolError) as raised:
            await tools.wait_outputs_applied(timeout=1)
        self.assertEqual(raised.exception.code, "client_tool_context_unavailable")
        self.assertEqual(raised.exception.error_type, "server_error")

    async def test_context_deadline_remains_terminal_after_late_native_result(self) -> None:
        tools, _, handler = await self.setup_handler()
        call_id = "call-context-deadline"
        context = LLMContext([async_tool_messages.build_started_message(call_id)])
        callback = None

        async def result_callback(_result, *, properties):
            nonlocal callback
            callback = properties.on_context_updated

        tools.call_emitted(call_id=call_id, name=TOOL["name"], response_id="response-1")
        await tools.stage_output(call_id=call_id, output="accepted")
        await tools.response_finished(response_id="response-1", status="completed")
        await handler(
            SimpleNamespace(
                tool_call_id=call_id, function_name=TOOL["name"], context=context, result_callback=result_callback
            )
        )
        with self.assertRaises(RealtimeProtocolError) as deadline:
            await tools.wait_outputs_applied(timeout=0)
        self.assertEqual(deadline.exception.code, "client_tool_context_timeout")
        self.assertEqual(deadline.exception.error_type, "server_error")
        await callback()
        with self.assertRaises(RealtimeProtocolError) as still_failed:
            await tools.wait_outputs_applied(timeout=1)
        self.assertEqual(still_failed.exception.code, "client_tool_context_timeout")

    async def test_cancel_overtaking_in_progress_waits_for_the_assistant_context(self) -> None:
        call = SimpleNamespace(function_name="catalog_tool", tool_call_id="server-1")
        tools = RealtimeClientTools([TOOL], scope_id="session-1", output_timeout_secs=1)
        context = LLMContext()
        assistant = LLMAssistantAggregator(context)
        policy = RealtimeToolResultPolicy(tools, assistant)
        started = FunctionCallsStartedFrame(
            function_calls=[call, SimpleNamespace(function_name=TOOL["name"], tool_call_id="client-1")]
        )
        cancelled = FunctionCallCancelFrame(
            function_name=call.function_name, tool_call_id=call.tool_call_id, run_llm=True
        )
        in_progress = FunctionCallInProgressFrame(
            function_name=call.function_name, tool_call_id=call.tool_call_id, arguments={}, cancel_on_interruption=True
        )
        with patch.object(policy, "push_frame", new=AsyncMock()):
            await policy.process_frame(started, FrameDirection.DOWNSTREAM)
            await assistant.process_frame(started, FrameDirection.DOWNSTREAM)
            await policy.process_frame(cancelled, FrameDirection.DOWNSTREAM)
            await assistant.process_frame(cancelled, FrameDirection.DOWNSTREAM)
            await assistant._call_event_handler("on_after_process_frame", cancelled)
            self.assertEqual(context.get_messages(), [])
            self.assertFalse(cancelled.run_llm)
            continuation = asyncio.create_task(tools.wait_outputs_applied(timeout=1))
            await asyncio.sleep(0)
            self.assertFalse(continuation.done())
            await assistant.process_frame(in_progress, FrameDirection.DOWNSTREAM)
            await assistant._call_event_handler("on_after_process_frame", in_progress)
        await continuation
        result = next(message for message in context.get_messages() if message["role"] == "tool")
        self.assertEqual(result["content"], "CANCELLED")
