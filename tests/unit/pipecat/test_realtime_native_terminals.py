# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise explicit native model cutoffs through the Realtime SDK and a real provider connection."""

import asyncio
from collections.abc import Iterable
from contextlib import asynccontextmanager
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pipecat.frames.frames import (
    FunctionCallResultFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.llm import NvidiaLLMService
from websockets.asyncio.client import connect

from nemotron_voice_agent.pipecat.examples.generic import pipeline as generic_pipeline
from nemotron_voice_agent.pipecat.examples.omni_assistant import pipeline as omni_pipeline
from nemotron_voice_agent.pipecat.runtime.gateways.realtime import nvidia_streaming_llm
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.history import RealtimeAssistantAggregator
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.llm import RealtimeNvidiaLLMService
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.observer import RealtimeLifecycleObserver
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.omni import RealtimeNvidiaOmniLLMService
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER
from tests.unit.pipecat import test_realtime_generic_e2e, test_realtime_provider_policy
from tests.unit.pipecat.test_realtime_generic_e2e import chunk
from tests.unit.realtime_provider_fixtures import ProviderTurn, provider_app, sse_chunk, tool_packet
from tests.unit.realtime_sdk import assert_text_history_seeding, loopback_server, receive_until

_PARTIAL = "This reply reached the output limit."
_RECOVERY = "This reply completes."
_STREAMING_ROUTING = {"llm_id": "self-hosted:nemotron-lightning", "llm_streaming": True}
_BMI_ARGUMENTS = {"weight_kg": 70, "height_m": 1.75}


@asynccontextmanager
async def _streaming_sidecar(script: Iterable[tuple[str | None, str, int]]):
    provider = FastAPI()
    requests = []
    items = []

    @provider.websocket("/v1/realtime")
    async def chat(socket: WebSocket) -> None:
        await socket.accept()
        await socket.send_json({"type": "session.created"})
        responses = iter(script)
        try:
            while True:
                event = await socket.receive_json()
                if event["type"] == "conversation.item.create":
                    items.append(event["item"])
                elif event["type"] in ("input_text.append", "input_text.commit"):
                    items.append(event)
                if event["type"] != "response.create":
                    continue
                reason, message, tool_count = next(responses)
                index = len(requests)
                response_id = f"resp-provider-{index}"
                requests.append(response_id)
                await socket.send_json({"type": "response.created", "response": {"id": response_id}})
                if message:
                    await socket.send_json(
                        {"type": "response.output_text.delta", "response_id": response_id, "delta": message}
                    )
                for tool_index in range(tool_count):
                    call_id = f"bmi-{index}-{tool_index}" if tool_index else f"bmi-{index}"
                    await socket.send_json(
                        {
                            "type": "response.output_item.added",
                            "response_id": response_id,
                            "item": {"type": "function_call", "call_id": call_id, "name": "calculate_bmi"},
                        }
                    )
                    await socket.send_json(
                        {
                            "type": "response.function_call_arguments.delta",
                            "response_id": response_id,
                            "call_id": call_id,
                            "delta": '{"weight_kg":70,"height_m":1.75}',
                        }
                    )
                await socket.send_json(
                    {
                        "type": "response.done",
                        "response": {
                            "id": response_id,
                            "status": "incomplete" if reason else "completed",
                            "status_details": {"type": "incomplete", "reason": reason} if reason else None,
                        },
                    }
                )
        except WebSocketDisconnect:
            return

    async with loopback_server(provider) as port:

        def redirect(_uri, **kwargs):
            return connect(f"ws://127.0.0.1:{port}/v1/realtime", **kwargs)

        with patch.object(nvidia_streaming_llm, "connect", redirect):
            yield requests, items


async def _assert_native_cutoffs(connection, routing: dict, *, catalog_tool_round: bool = False) -> None:
    await receive_until(connection, "session.created")
    session = {"type": "realtime", "nvidia": routing}
    if catalog_tool_round:
        session["prompt"] = {"id": "generic_assistant"}
    await connection.session.update(session=session)
    await receive_until(connection, "session.updated")
    await connection.conversation.item.create(
        item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Please answer."}]}
    )
    await receive_until(connection, "conversation.item.done")

    responses = set()
    for status, reason, transcript in (
        ("incomplete", "max_output_tokens", _PARTIAL),
        ("incomplete", "content_filter", None),
        ("completed", None, _RECOVERY),
    ):
        await connection.response.create()
        events = await receive_until(connection, "response.done")
        assert events[0]["type"] == "response.created"
        terminal = events[-1]["response"]
        assert terminal["id"] == events[0]["response"]["id"]
        assert terminal["id"] not in responses
        responses.add(terminal["id"])
        assert terminal["status"] == status
        assert terminal.get("status_details") == ({"type": "incomplete", "reason": reason} if reason else None)
        tool_events = [event["type"] for event in events if event["type"].startswith("nvidia.tool.")]
        assert tool_events == (
            ["nvidia.tool.started", "nvidia.tool.completed"] if catalog_tool_round and not reason else []
        )
        assert any(event["type"] == "response.output_audio.delta" for event in events) is (transcript is not None)
        if transcript is None:
            assert terminal["output"] == []
        else:
            assert terminal["output"][0]["content"][0]["transcript"] == transcript


class NativeRealtimeTerminalTests(IsolatedAsyncioTestCase):
    """Keep terminal reasons, streamed media, and later replies correlated."""

    async def test_streaming_input_accepts_cutoffs_without_a_history_owner(self) -> None:
        """Validate and acknowledge playback locally while the sidecar owns history."""
        fixture = test_realtime_generic_e2e.RealtimeClientToolsEndToEndTests()
        self.addCleanup(fixture.doCleanups)
        async with (
            _streaming_sidecar(((None, _PARTIAL, 0), (None, _RECOVERY, 0))) as (requests, _items),
            fixture.connected_pipeline(
                "generic-assistant", generic_pipeline, NvidiaLLMService.get_chat_completions, recipe="single-gpu"
            ) as connection,
        ):
            await receive_until(connection, "session.created")
            await connection.session.update(session={"type": "realtime", "nvidia": _STREAMING_ROUTING})
            await receive_until(connection, "session.updated")
            await connection.response.create()
            events = await receive_until(connection, "response.done")
            audio = next(event for event in events if event["type"] == "response.output_audio.delta")
            item_id = audio["item_id"]

            await connection.conversation.item.truncate(item_id=item_id, content_index=0, audio_end_ms=5)
            cut = (await receive_until(connection, "conversation.item.truncated"))[-1]
            self.assertEqual((cut["item_id"], cut["content_index"], cut["audio_end_ms"]), (item_id, 0, 5))

            for target, offset, param in ((item_id, 6, "audio_end_ms"), ("item_unknown", 0, "item_id")):
                await connection.conversation.item.truncate(item_id=target, content_index=0, audio_end_ms=offset)
                error = (await receive_until(connection, "error"))[-1]["error"]
                self.assertEqual((error["code"], error["param"]), ("invalid_truncate", param))

            await connection.response.create()
            events = await receive_until(connection, "response.done")
            reply = events[-1]["response"]
            self.assertEqual(reply["status"], "completed")
            self.assertEqual(reply["output"][0]["content"][0]["transcript"], _RECOVERY)
            self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))

        self.assertEqual(len(requests), 2)

    async def test_streaming_input_replays_assistant_history_and_rejects_audio(self) -> None:
        """Verify seeded text and one explicit response at the Streaming Input sidecar."""
        fixture = test_realtime_generic_e2e.RealtimeClientToolsEndToEndTests()
        self.addCleanup(fixture.doCleanups)
        async with (
            _streaming_sidecar(((None, "Blue was your choice.", 0),)) as (requests, items),
            fixture.connected_pipeline(
                "generic-assistant", generic_pipeline, NvidiaLLMService.get_chat_completions, recipe="single-gpu"
            ) as connection,
        ):
            history = await assert_text_history_seeding(connection, session={"nvidia": _STREAMING_ROUTING})

        projected_history = [
            {"role": item["role"], "content": item["content"][0]["text"]}
            for item in items
            if item["type"] == "message" and item["role"] != "system"
        ]
        self.assertEqual(projected_history, history[:-1])
        self.assertEqual([event["type"] for event in items[-2:]], ["input_text.append", "input_text.commit"])
        self.assertEqual(items[-2]["text"], history[-1]["content"])
        self.assertEqual(len(requests), 1)

    async def test_cancelled_native_frames_cannot_enter_next_response(self) -> None:
        """Release the old model text and end after the next model run has started."""
        for example, bot, service, routing in (
            (
                "generic-assistant",
                generic_pipeline,
                nvidia_streaming_llm.NvidiaStreamingLLMService,
                {"llm_id": "self-hosted:nemotron-lightning", "llm_streaming": True},
            ),
            ("omni-assistant", omni_pipeline, RealtimeNvidiaOmniLLMService, {"pipeline_mode": "omni-assistant"}),
        ):
            with self.subTest(example=example):
                await self._assert_cancelled_native_frames(example, bot, service, routing)

    async def _assert_cancelled_native_frames(self, example, bot, service, routing) -> None:
        waiting_on_old_text = asyncio.Event()
        release_old_text = asyncio.Event()
        observing_old_end = asyncio.Event()
        second_provider_started = asyncio.Event()
        release_second_provider = asyncio.Event()
        model_frames = []
        request_count = 0
        handle_frame = RealtimeLifecycleObserver._handle_frame
        push_frame = service.push_frame

        async def provider(_model, _context):
            nonlocal request_count
            request_count += 1
            request = request_count

            async def replay():
                if request == 1:
                    yield chunk({"content": "Discarded speech."})
                    await asyncio.Future()
                elif request == 2:
                    second_provider_started.set()
                    await release_second_provider.wait()
                    yield chunk({"content": "New speech."})
                else:
                    yield chunk({"content": "One more reply."})
                yield chunk({}, "stop")

            return replay()

        async def delay_old_text(observer, frame):
            if isinstance(frame, LLMTextFrame) and frame.text == "Discarded speech.":
                waiting_on_old_text.set()
                await release_old_text.wait()
            await handle_frame(observer, frame)
            if len(model_frames) >= 2 and frame is model_frames[1]:
                observing_old_end.set()

        async def record_model_frames(model, frame, direction=FrameDirection.DOWNSTREAM):
            if isinstance(frame, (LLMFullResponseStartFrame, LLMFullResponseEndFrame)):
                model_frames.append(frame)
            await push_frame(model, frame, direction)

        fixture = test_realtime_generic_e2e.RealtimeClientToolsEndToEndTests()
        self.addCleanup(fixture.doCleanups)
        with (
            patch.object(service, "get_chat_completions", provider),
            patch.object(service, "push_frame", record_model_frames),
        ):
            async with fixture.connected_pipeline(
                example, bot, provider, recipe="single-gpu", frame_observer=delay_old_text
            ) as connection:
                try:
                    await receive_until(connection, "session.created")
                    await connection.session.update(session={"type": "realtime", "nvidia": routing})
                    await receive_until(connection, "session.updated")
                    await connection.conversation.item.create(
                        item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi."}]}
                    )
                    await receive_until(connection, "conversation.item.done")
                    await connection.response.create()
                    first = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                    await asyncio.wait_for(waiting_on_old_text.wait(), timeout=3)
                    await connection.response.cancel(response_id=first)
                    cancelled = (await receive_until(connection, "response.done"))[-1]["response"]
                    self.assertEqual(
                        (cancelled["id"], cancelled["status"], cancelled["output"]), (first, "cancelled", [])
                    )

                    await connection.response.create()
                    second = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                    await asyncio.wait_for(second_provider_started.wait(), timeout=3)
                    release_old_text.set()
                    await asyncio.wait_for(observing_old_end.wait(), timeout=3)
                    release_second_provider.set()
                    await self._assert_native_reply(connection, second, "New speech.")

                    await connection.response.create()
                    third = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                    await self._assert_native_reply(connection, third, "One more reply.")
                finally:
                    release_old_text.set()
                    release_second_provider.set()

        self.assertEqual(len({first, second, third}), 3)
        self.assertEqual(request_count, 3)
        self.assertEqual(
            [frame.metadata[REALTIME_RESPONSE_OWNER] for frame in model_frames],
            [first] * 2 + [second] * 2 + [third] * 2,
        )

    async def _assert_native_reply(self, connection, response_id: str, transcript: str) -> None:
        events = await receive_until(connection, "response.done")
        terminal = events[-1]["response"]
        self.assertEqual((terminal["id"], terminal["status"]), (response_id, "completed"))
        self.assertEqual(terminal["output"][0]["content"][0]["transcript"], transcript)
        self.assertTrue(any(event["type"] == "response.output_audio.delta" for event in events))

    async def test_streaming_input_reports_sidecar_cutoffs(self) -> None:
        """Read sidecar terminals and execute the approved catalog call exactly once."""
        script = (
            ("max_output_tokens", _PARTIAL, 1),
            ("content_filter", "", 1),
            (None, "", 1),
            (None, _RECOVERY, 0),
        )
        dispatched = []
        handler = generic_pipeline.TOOL_HANDLERS["calculate_bmi"]

        async def capture_call(params):
            dispatched.append(params.tool_call_id)
            await handler(params)

        fixture = test_realtime_generic_e2e.RealtimeClientToolsEndToEndTests()
        self.addCleanup(fixture.doCleanups)
        with patch.dict(generic_pipeline.TOOL_HANDLERS, {"calculate_bmi": capture_call}):
            async with (
                _streaming_sidecar(script) as (requests, _items),
                fixture.connected_pipeline(
                    "generic-assistant", generic_pipeline, NvidiaLLMService.get_chat_completions, recipe="single-gpu"
                ) as connection,
            ):
                await _assert_native_cutoffs(connection, _STREAMING_ROUTING, catalog_tool_round=True)
        self.assertEqual(len(requests), 4)
        self.assertEqual(dispatched, ["bmi-2"])

    async def test_streaming_input_catalog_tool_continuation_keeps_its_response_owner(self) -> None:
        """Continue a healthy result, and suppress the same result after cancellation."""
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                await self._assert_streaming_catalog_tool_continuation(cancel=cancel)

    async def _assert_streaming_catalog_tool_continuation(self, *, cancel: bool) -> None:
        result_queued = asyncio.Event()
        release_result = asyncio.Event()
        result_settled = asyncio.Event()
        continuation_processed = asyncio.Event()
        handle_result = RealtimeAssistantAggregator._handle_function_call_result
        process_model_frame = nvidia_streaming_llm.NvidiaStreamingLLMService.process_frame

        async def hold_result(assistant, frame):
            if frame.function_name != "calculate_bmi":
                await handle_result(assistant, frame)
                return
            result_queued.set()
            await release_result.wait()
            await handle_result(assistant, frame)
            result_settled.set()

        async def observe_continuation(model, frame, direction):
            await process_model_frame(model, frame, direction)
            if direction == FrameDirection.UPSTREAM and isinstance(frame, LLMContextFrame):
                continuation_processed.set()

        reply = "This is the requested replacement." if cancel else "The calculation result is ready."
        script = ((None, "", 1), (None, reply, 0))
        fixture = test_realtime_generic_e2e.RealtimeClientToolsEndToEndTests()
        self.addCleanup(fixture.doCleanups)
        with (
            patch.object(RealtimeAssistantAggregator, "_handle_function_call_result", hold_result),
            patch.object(nvidia_streaming_llm.NvidiaStreamingLLMService, "process_frame", observe_continuation),
        ):
            async with (
                _streaming_sidecar(script) as (requests, items),
                fixture.connected_pipeline(
                    "generic-assistant", generic_pipeline, NvidiaLLMService.get_chat_completions, recipe="single-gpu"
                ) as connection,
            ):
                try:
                    await receive_until(connection, "session.created")
                    await connection.session.update(
                        session={
                            "type": "realtime",
                            "prompt": {"id": "generic_assistant"},
                            "nvidia": _STREAMING_ROUTING,
                        }
                    )
                    updated = (await receive_until(connection, "session.updated"))[-1]
                    self.assertIn("calculate_bmi", updated["session"]["nvidia"]["server_tools"])
                    self.assertTrue(updated["session"]["nvidia"]["llm_streaming"])
                    await connection.conversation.item.create(
                        item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "My BMI?"}]}
                    )
                    await receive_until(connection, "conversation.item.done")
                    await connection.response.create()
                    original = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                    await asyncio.wait_for(result_queued.wait(), timeout=3)

                    if cancel:
                        await connection.response.cancel(response_id=original)
                        cancelled = (await receive_until(connection, "response.done"))[-1]["response"]
                        self.assertEqual((cancelled["id"], cancelled["status"]), (original, "cancelled"))

                    release_result.set()
                    expected_id = original
                    if cancel:
                        await asyncio.wait_for(result_settled.wait(), timeout=3)
                        self.assertEqual(len(requests), 1, "A cancelled tool result restarted sidecar inference")
                        await connection.session.update(session={"type": "realtime"})
                        events = await receive_until(connection, "session.updated")
                        self.assertFalse(any(event["type"].startswith("response.") for event in events), events)
                        await connection.response.create()
                        expected_id = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                        self.assertNotEqual(expected_id, original)
                    else:
                        await asyncio.wait_for(continuation_processed.wait(), timeout=3)

                    await self._assert_native_reply(connection, expected_id, reply)
                    self.assertEqual(len(requests), 2)
                    self.assertTrue(
                        any(item["type"] == "function_call_output" and item["call_id"] == "bmi-0" for item in items)
                    )
                finally:
                    release_result.set()

    async def test_batched_catalog_results_continue_the_active_response(self) -> None:
        """Apply both results and continue the live turn even when one result was retired."""
        for streaming in (False, True):
            for order in ("retired_first", "active_first", "same_response"):
                with self.subTest(streaming=streaming, order=order):
                    await self._assert_batched_catalog_results(streaming=streaming, order=order)

    @asynccontextmanager
    async def _catalog_batch_connection(self, *, streaming, mixed_owners, call_ids, reply):
        if streaming:
            turns = ((None, "", 1), (None, "", 1)) if mixed_owners else ((None, "", 2),)
            fixture = test_realtime_generic_e2e.RealtimeClientToolsEndToEndTests()
            self.addCleanup(fixture.doCleanups)
            async with (
                _streaming_sidecar((*turns, (None, reply, 0))) as (requests, items),
                fixture.connected_pipeline(
                    "generic-assistant", generic_pipeline, NvidiaLLMService.get_chat_completions, recipe="single-gpu"
                ) as connection,
            ):
                yield connection, requests, items
            return

        first, second = (
            tool_packet(
                "calculate_bmi", call_id=call_id, arguments=_BMI_ARGUMENTS, index=index if not mixed_owners else 0
            )
            for index, call_id in enumerate(call_ids)
        )
        tool_calls_done = sse_chunk({}, "tool_calls")
        turns = (
            (ProviderTurn((first, tool_calls_done)), ProviderTurn((second, tool_calls_done)))
            if mixed_owners
            else (ProviderTurn((first, second, tool_calls_done)),)
        )
        app, requests = provider_app(*turns, ProviderTurn((sse_chunk({"content": reply}), sse_chunk({}, "stop"))))
        fixture = test_realtime_provider_policy.PipecatProviderPolicyTests()
        async with fixture.connected_provider(app) as connection:
            yield connection, requests, None

    async def _assert_batched_catalog_results(self, *, streaming: bool, order: str) -> None:
        mixed_owners = order != "same_response"
        original_call = "bmi-0"
        new_call = "bmi-1" if mixed_owners else "bmi-0-1"
        call_ids = (original_call, new_call)
        first_in_batch, second_in_batch = reversed(call_ids) if order == "active_first" else call_ids
        result_ready = {call_id: asyncio.Event() for call_id in call_ids}
        release_result = {call_id: asyncio.Event() for call_id in call_ids}
        first_result_processing = asyncio.Event()
        second_result_queued = asyncio.Event()
        release_batch = asyncio.Event()
        continuation_processed = asyncio.Event()
        model_type = nvidia_streaming_llm.NvidiaStreamingLLMService if streaming else RealtimeNvidiaLLMService
        push_model_frame = model_type.push_frame
        process_model_frame = model_type.process_frame
        handle_result = RealtimeAssistantAggregator._handle_function_call_result
        queue_assistant_frame = RealtimeAssistantAggregator.queue_frame

        async def hold_result_at_model(model, frame, direction=FrameDirection.DOWNSTREAM):
            if direction == FrameDirection.DOWNSTREAM and isinstance(frame, FunctionCallResultFrame):
                result_ready[frame.tool_call_id].set()
                await release_result[frame.tool_call_id].wait()
            await push_model_frame(model, frame, direction)

        async def hold_first_result_at_assistant(assistant, frame):
            if frame.tool_call_id == first_in_batch:
                first_result_processing.set()
                await release_batch.wait()
                self.assertTrue(assistant.has_queued_frame(FunctionCallResultFrame))
            await handle_result(assistant, frame)

        async def observe_second_result_at_assistant(
            assistant, frame, direction=FrameDirection.DOWNSTREAM, callback=None
        ):
            await queue_assistant_frame(assistant, frame, direction, callback)
            if isinstance(frame, FunctionCallResultFrame) and frame.tool_call_id == second_in_batch:
                second_result_queued.set()

        async def observe_continuation(model, frame, direction):
            await process_model_frame(model, frame, direction)
            if direction == FrameDirection.UPSTREAM and isinstance(frame, LLMContextFrame):
                continuation_processed.set()

        reply = "The active calculation is complete."
        with (
            patch.object(model_type, "push_frame", hold_result_at_model),
            patch.object(model_type, "process_frame", observe_continuation),
            patch.object(RealtimeAssistantAggregator, "_handle_function_call_result", hold_first_result_at_assistant),
            patch.object(RealtimeAssistantAggregator, "queue_frame", observe_second_result_at_assistant),
        ):
            async with self._catalog_batch_connection(
                streaming=streaming, mixed_owners=mixed_owners, call_ids=call_ids, reply=reply
            ) as (connection, requests, items):
                try:
                    await receive_until(connection, "session.created")
                    await connection.session.update(
                        session={
                            "type": "realtime",
                            "prompt": {"id": "generic_assistant"},
                            "nvidia": _STREAMING_ROUTING if streaming else {},
                        }
                    )
                    updated = (await receive_until(connection, "session.updated"))[-1]["session"]
                    self.assertIn("calculate_bmi", updated["nvidia"]["server_tools"])
                    await connection.response.create()
                    original = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                    await asyncio.wait_for(result_ready[original_call].wait(), timeout=3)

                    active = original
                    if mixed_owners:
                        await connection.response.cancel(response_id=original)
                        done = (await receive_until(connection, "response.done"))[-1]["response"]
                        self.assertEqual((done["id"], done["status"]), (original, "cancelled"))
                        await connection.response.create()
                        active = (await receive_until(connection, "response.created"))[-1]["response"]["id"]
                        self.assertNotEqual(active, original)

                    await asyncio.wait_for(result_ready[new_call].wait(), timeout=3)
                    release_result[first_in_batch].set()
                    await asyncio.wait_for(first_result_processing.wait(), timeout=3)
                    release_result[second_in_batch].set()
                    await asyncio.wait_for(second_result_queued.wait(), timeout=3)
                    release_batch.set()

                    await asyncio.wait_for(continuation_processed.wait(), timeout=3)
                    self.assertEqual(len(requests), 3 if mixed_owners else 2, "The active tool round did not continue")
                    await self._assert_native_reply(connection, active, reply)
                    if items is None:
                        results = {
                            message["tool_call_id"]: message["content"]
                            for message in requests[-1]["messages"]
                            if message["role"] == "tool"
                        }
                    else:
                        results = {
                            item["call_id"]: item["output"] for item in items if item["type"] == "function_call_output"
                        }
                    self.assertEqual(set(results), set(call_ids))
                    self.assertTrue(all("22.86" in output for output in results.values()), results)
                finally:
                    release_batch.set()
                    for release in release_result.values():
                        release.set()

    async def test_omni_reports_http_provider_cutoffs(self) -> None:
        """Read actual SSE finish reasons from Omni's supported Chat transport."""
        provider, requests = provider_app(
            ProviderTurn((sse_chunk({"content": _PARTIAL}), sse_chunk({}, "length"))),
            ProviderTurn((sse_chunk({}, "content_filter"),)),
            ProviderTurn((sse_chunk({"content": _RECOVERY}), sse_chunk({}, "stop"), sse_chunk({}, "length"))),
        )
        fixture = test_realtime_provider_policy.PipecatProviderPolicyTests()
        async with fixture.connected_provider(provider, example="omni-assistant", bot=omni_pipeline) as connection:
            await _assert_native_cutoffs(connection, {"pipeline_mode": "omni-assistant"})
        self.assertEqual(len(requests), 3)
