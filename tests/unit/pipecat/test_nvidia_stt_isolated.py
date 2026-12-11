# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103

"""Dedicated ASR stream executor and per-worker stream cap."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import nemotron_voice_agent.pipecat.runtime.examples_registry as examples_registry
import nemotron_voice_agent.pipecat.runtime.server as server
import nemotron_voice_agent.pipecat.shared.nvidia_stt_isolated as isolated


def _service(loop: asyncio.AbstractEventLoop) -> isolated.IsolatedNvidiaSTTService:
    """Build the service without the Riva client, which needs a server."""
    service = object.__new__(isolated.IsolatedNvidiaSTTService)
    service._audio_iterator = SimpleNamespace(closed=False)
    service._config = object()
    service.get_event_loop = lambda: loop
    return service


class AsrStreamSlotsTests(unittest.TestCase):
    def test_slots_stop_at_capacity_and_free_on_release(self) -> None:
        slots = isolated.AsrStreamSlots(2)

        self.assertTrue(slots.try_acquire())
        self.assertTrue(slots.try_acquire())
        self.assertFalse(slots.try_acquire())
        slots.release()
        self.assertTrue(slots.try_acquire())

    def test_extra_release_does_not_create_capacity(self) -> None:
        slots = isolated.AsrStreamSlots(1)

        slots.release()

        self.assertTrue(slots.try_acquire())
        self.assertFalse(slots.try_acquire())

    def test_capacity_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            isolated.AsrStreamSlots(0)

    def test_worker_cap_is_fixed_at_64(self) -> None:
        self.assertEqual(isolated.MAX_STREAMS_PER_WORKER, 64)
        self.assertEqual(isolated.get_asr_stream_slots().capacity, 64)


class ExecutorIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_reader_runs_on_the_dedicated_pool(self) -> None:
        service = _service(asyncio.get_running_loop())
        seen: dict[str, str] = {}

        def reader(iterator, config) -> None:
            seen["thread"] = threading.current_thread().name

        service._response_handler = reader
        with patch.object(isolated, "_executor", None):
            await service._thread_task_handler()

        self.assertTrue(seen["thread"].startswith("nva-asr-stream"), seen)

    async def test_blocked_readers_do_not_delay_default_executor_work(self) -> None:
        loop = asyncio.get_running_loop()
        service = _service(loop)
        release = threading.Event()
        started = threading.Event()

        def reader(iterator, config) -> None:
            started.set()
            release.wait(5)

        service._response_handler = reader
        with patch.object(isolated, "_executor", None):
            stream = asyncio.create_task(service._thread_task_handler())
            await asyncio.to_thread(started.wait, 5)
            # A readiness probe uses the default executor and must not queue behind the reader.
            probe = await asyncio.wait_for(asyncio.to_thread(lambda: "ready"), timeout=1)
            release.set()
            await stream

        self.assertEqual(probe, "ready")

    async def test_no_thread_is_started_without_an_iterator(self) -> None:
        service = _service(asyncio.get_running_loop())
        service._audio_iterator = None
        service._response_handler = AsyncMock()

        await service._thread_task_handler()

        service._response_handler.assert_not_called()


class WebSocketAdmissionTests(unittest.TestCase):
    """The cap is reserved before readiness and released when the session ends."""

    def refused_code(
        self,
        slots: isolated.AsrStreamSlots,
        services: dict,
        ready: AsyncMock,
        key: str = "generic-assistant",
        path: str = "/api/ws",
        resolve_config: bool = False,
    ) -> int:
        example = {"key": key, "services": services}
        real_find = examples_registry.find

        def find(value: str = "", **kwargs):
            return example if value == key else real_find(value, **kwargs)

        patches = [
            patch.object(server, "get_asr_stream_slots", return_value=slots),
            patch.object(examples_registry, "find", side_effect=find),
            patch.object(server, "_ensure_services_ready_for_connection", ready),
        ]
        if not resolve_config:
            patches.append(patch.object(server, "_resolve_config", return_value={"pipeline_mode": key}))
        with contextlib.ExitStack() as stack:
            for entered in patches:
                stack.enter_context(entered)
            client = stack.enter_context(TestClient(server.create_app()))
            with self.assertRaises(WebSocketDisconnect) as refused, client.websocket_connect(path):
                pass
        error = refused.exception
        # A denial response carries an HTTP status; an ordinary close carries a WebSocket code.
        return getattr(error, "status_code", None) or error.code

    def test_worker_at_capacity_refuses_before_readiness(self) -> None:
        slots = isolated.AsrStreamSlots(1)
        slots.try_acquire()
        ready = AsyncMock()

        code = self.refused_code(slots, {"asr": ["nemotron-asr-streaming-english"]}, ready)

        self.assertEqual(code, 503)
        ready.assert_not_awaited()
        self.assertEqual(slots.active, 1)

    def test_slot_is_released_when_readiness_fails(self) -> None:
        slots = isolated.AsrStreamSlots(1)
        ready = AsyncMock(side_effect=RuntimeError("LLM is still starting"))

        code = self.refused_code(slots, {"asr": ["nemotron-asr-streaming-english"]}, ready)

        self.assertEqual(code, 1011)
        ready.assert_awaited_once()
        self.assertEqual(slots.active, 0)

    def test_examples_without_asr_do_not_use_a_slot(self) -> None:
        slots = isolated.AsrStreamSlots(1)
        slots.try_acquire()
        ready = AsyncMock(side_effect=RuntimeError("stop here"))

        code = self.refused_code(slots, {"llm": ["nemotron-super"]}, ready, key="omni-assistant")

        self.assertEqual(code, 1011)
        ready.assert_awaited_once()
        self.assertEqual(slots.active, 1)

    def test_examples_that_keep_the_stock_asr_service_are_not_capped(self) -> None:
        slots = isolated.AsrStreamSlots(1)
        slots.try_acquire()
        ready = AsyncMock(side_effect=RuntimeError("stop here"))

        code = self.refused_code(slots, {"asr": ["nemotron-asr-streaming-english"]}, ready, key="frontend-backend-live")

        self.assertEqual(code, 1011)
        ready.assert_awaited_once()
        self.assertEqual(slots.active, 1)

    def test_refusal_keeps_the_stored_session_config_for_a_retry(self) -> None:
        slots = isolated.AsrStreamSlots(1)
        slots.try_acquire()
        stored = {"pipeline_mode": "generic-assistant", "prompt_key": "kept"}
        server._session_configs["retry-me"] = stored
        self.addCleanup(server._session_configs.pop, "retry-me", None)

        code = self.refused_code(
            slots,
            {"asr": ["nemotron-asr-streaming-english"]},
            AsyncMock(),
            path="/api/ws?session_id=retry-me",
            resolve_config=True,
        )

        self.assertEqual(code, 503)
        self.assertIs(server._session_configs.get("retry-me"), stored)


class RejectAtCapacityTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_denial_is_used_when_the_server_supports_it(self) -> None:
        websocket = SimpleNamespace(
            scope={"extensions": {"websocket.http.response": {}}},
            send_denial_response=AsyncMock(),
            close=AsyncMock(),
        )

        await isolated.reject_at_capacity(websocket, isolated.AsrStreamSlots(1))

        response = websocket.send_denial_response.await_args.args[0]
        self.assertEqual(response.status_code, 503)
        websocket.close.assert_not_awaited()

    async def test_falls_back_to_close_code_1013(self) -> None:
        websocket = SimpleNamespace(scope={}, send_denial_response=AsyncMock(), accept=AsyncMock(), close=AsyncMock())

        await isolated.reject_at_capacity(websocket, isolated.AsrStreamSlots(1))

        # Closing before accept would reach the client as HTTP 403, so the socket is accepted first.
        websocket.accept.assert_awaited_once()
        self.assertEqual(websocket.close.await_args.kwargs["code"], 1013)
        websocket.send_denial_response.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
