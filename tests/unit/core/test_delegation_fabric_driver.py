# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fabric maps exact SDK lifecycle evidence to Core without replaying effects."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from loguru import logger

from nemotron_voice_agent.core.delegation.backend.harness.bridge import McpBridge, WorkerDoor
from nemotron_voice_agent.core.delegation.backend.harness.fabric.protocol import FabricProtocol
from nemotron_voice_agent.core.delegation.backend.harness.fabric.session import FabricSession
from nemotron_voice_agent.core.delegation.backend.harness.fabric.settings import FabricSettings
from nemotron_voice_agent.core.delegation.backend.harness.protocol import (
    AppCall,
    McpServer,
    MessageChunk,
    PromptDispatched,
)
from nemotron_voice_agent.core.delegation.backend.harness.runtime import RuntimeProcess
from nemotron_voice_agent.core.delegation.backend.harness.workdir import NATIVE_OWNER, WorkFolder
from nemotron_voice_agent.core.delegation.backend.harness.worker import WorkerRun
from tests.unit.pipecat.delegation_core.harness.doubles import FakeHost, FakeTaskContext, settings
from tests.unit.pipecat.delegation_core.helpers import STEERING, answers, read_all

fabric_sdk = pytest.importorskip("nemo_fabric")

from nemotron_voice_agent.core.delegation.backend.harness.fabric import client as fabric_client  # noqa: E402


def _protocol(**settings):
    return FabricProtocol(
        FabricSettings.model_validate(
            {
                "harness": {"adapter_id": "vendor.harness"},
                "models": {"default": {"provider": "custom", "model": "fixture-model"}},
                **settings,
            }
        ),
        conductor_timeout=20,
    )


def _result(runtime, request, *, status="succeeded"):
    return SimpleNamespace(
        runtime_id=runtime.runtime_id,
        request_id=request.request_id,
        status=status,
        output={"response": "We open Tuesday at nine."},
        usage=fabric_sdk.RunUsage.from_mapping({"input_tokens": 8, "output_tokens": 4}),
    )


def test_fabric_discovers_a_custom_workflow_without_registering_it_in_core(tmp_path):
    """Let SDK discovery find the configured target's adapter and validate its settings."""
    descriptors = tmp_path / "descriptors"
    descriptors.mkdir()
    contract = "fabric.adapter/v1alpha2"
    adapter, target = "example.harness", "example.workflow"
    (descriptors / "custom.fabric-adapter.json").write_text(
        json.dumps(
            {
                "contract_version": contract,
                "adapter_id": adapter,
                "adapter_kind": "python",
                "runner": {"module": "example.runner"},
                "target_types": ["workflow"],
                "config": {"accepts": ["models", "instructions.system", "mcp"]},
            }
        ),
        encoding="utf-8",
    )
    (descriptors / "custom.fabric-target.json").write_text(
        json.dumps(
            {
                "contract_version": contract,
                "id": target,
                "adapter_id": adapter,
                "type": "workflow",
                "spec": {"entrypoint": {"kind": "factory", "ref": "create_workflow"}, "settings_schema": {}},
            }
        ),
        encoding="utf-8",
    )
    protocol = _protocol(harness=None, workflow={"target_id": target}, discovery={"local_paths": [descriptors]})
    protocol.agent.prepare(tmp_path, "Follow the assigned task.")
    config = protocol.config(tmp_path, McpServer("w1", "http://localhost/mcp", "fixture"))
    plan = fabric_sdk.Fabric().plan(config, base_dir=tmp_path)
    assert plan["adapter_descriptor"]["descriptor"]["adapter_id"] == adapter
    assert plan["adapter_target_descriptor"]["descriptor"]["id"] == target


def test_local_fabric_bridge_defaults_allow_two_cores():
    """Start both local bridges from the same profile while retaining explicit addresses."""
    profile = _protocol().settings.model_dump()
    local = settings(protocol="fabric", fabric=profile)
    assert local.bridge.port == 0 and local.bridge.advertise is None
    assert settings().bridge.port == 8791
    explicit = settings(protocol="fabric", fabric=profile, bridge={"bind": "127.0.0.1:8792"})
    assert explicit.bridge.port == 8792
    remote = settings(
        protocol="fabric",
        fabric={
            **profile,
            "environment": {"provider": "openshell", "workspace": "/workspace"},
            "attach": {"sandbox_name": "test-sandbox", "sandbox_id": "test-id"},
        },
    )
    assert remote.bridge.port == 8791

    async def run():
        first, second = McpBridge(local.bridge), McpBridge(local.bridge)
        try:
            await first.start()
            await second.start()
            assert first.url != second.url
            assert all(bridge.url.startswith("http://127.0.0.1:") for bridge in (first, second))
        finally:
            await asyncio.gather(first.aclose(), second.aclose())

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_fabric_reports_missing_response_without_emitting_adapter_metadata():
    """Missing speech leaves a confirmed terminal for a tool-only invocation."""
    recorded = []

    async def run():
        runtime = SimpleNamespace(runtime_id="fixture-runtime", status="active")

        async def invoke(*, request):
            result = _result(runtime, request)
            result.output = fabric_sdk.RunOutput.from_mapping({"notes": "internal draft"})
            return result

        runtime.invoke = invoke
        client = SimpleNamespace(alive=True, connection_id="fixture-connection", protocol=_protocol(), sdk=fabric_sdk)
        mailbox = asyncio.Queue()
        session = FabricSession(client, runtime, None, mailbox, "workers")
        number = session.prompt("Call the app tool.")
        await session.ended(number)
        assert isinstance(mailbox.get_nowait(), PromptDispatched)
        terminal = mailbox.get_nowait()
        assert terminal.terminal_confirmed and terminal.stop_reason == "end_turn"
        assert terminal.invocation_usage == {"inputTokens": 8, "outputTokens": 4}
        assert mailbox.empty()

    sink = logger.add(recorded.append, level="DEBUG")
    try:
        asyncio.run(asyncio.wait_for(run(), timeout=5))
    finally:
        logger.remove(sink)
    assert any("completed without a usable output.response" in entry for entry in recorded)
    assert all("internal draft" not in entry for entry in recorded)


@pytest.mark.parametrize(
    ("failure", "evidence", "delivery", "dispatch"),
    [
        ("host_unavailable", "terminal", "not_applied", "not_dispatched"),
        ("invoke_failed", "terminal", "unknown", "unknown"),
        (None, "terminal", "applied", "dispatched"),
        (None, "tool", "applied", "dispatched"),
    ],
)
def test_fabric_correction_settles_on_handoff_evidence(failure, evidence, delivery, dispatch):
    """Keep taken input pending while the SDK is submitting an invocation."""

    async def run():
        started, finish = asyncio.Event(), asyncio.Event()
        runtime = SimpleNamespace(runtime_id="fixture-runtime", status="active")

        async def invoke(*, request):
            if request.input == "Make it two.":
                started.set()
                await finish.wait()
                if failure is not None:
                    raise fabric_sdk.FabricRuntimeError("Invoke failed", stage="invoke", code=failure)
            return _result(runtime, request)

        runtime.invoke = invoke
        protocol = _protocol(
            environment={"provider": "openshell", "workspace": "/workspace"},
            attach={"sandbox_name": "operator-sandbox", "sandbox_id": "fixture-id"},
        )
        client = SimpleNamespace(alive=True, connection_id="fixture-connection", protocol=protocol, sdk=fabric_sdk)
        mailbox = asyncio.Queue()
        session = FabricSession(client, runtime, None, mailbox, "workers")
        task = FakeTaskContext()
        worker = WorkerRun(task, FakeHost())
        door = WorkerDoor("w1", task, (), mailbox, tool_timeout_seconds=1)
        worker.native.door, worker.native.session = door, session

        first = worker.schedule_prompt("Check Monday.")
        await session.ended(first)
        while not mailbox.empty():
            mailbox.get_nowait().apply(worker)

        task.steer_with(STEERING, "correction")
        steering = task.take_boundary_input().steering
        prompt = worker.schedule_prompt("Make it two.", (steering,))
        await started.wait()
        assert session.prompt_state(prompt).in_flight
        assert mailbox.empty() and task.settled == [] and task.pending_input_ready()

        if evidence == "tool":
            call = asyncio.create_task(door.capture_call()("get_menu", {}))
            event = await mailbox.get()
            assert isinstance(event, AppCall)
            assert task.settled == [("correction", "applied")]
            event.held.reply("Tool result")
            assert await call == "Tool result"

        finish.set()
        await session.ended(prompt)
        while not mailbox.empty():
            mailbox.get_nowait().apply(worker)
        assert session.prompt_state(prompt).terminal.dispatch == dispatch
        assert task.settled == [("correction", delivery)]
        assert session.quiescent is (dispatch != "unknown")

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("cancel_outcome", ["already_completed", "unsupported"])
def test_fabric_waits_for_the_old_invocation_before_sending_a_correction(monkeypatch, tmp_path, cancel_outcome):
    """A turn finishing around the cancel receipt must settle before the caller update is sent."""

    async def run():
        started, cancelling, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
        requests = []
        runtime = SimpleNamespace(runtime_id="fixture-runtime", status="active", stop=AsyncMock())

        async def invoke(*, request):
            requests.append(request)
            result = _result(runtime, request)
            if len(requests) == 1:
                started.set()
                await finish.wait()
                result.output = {"response": "Old answer."}
            return result

        async def cancel(*, request_id, timeout_seconds):
            assert request_id == requests[0].request_id
            cancelling.set()
            return SimpleNamespace(outcome=cancel_outcome, session_readiness="unknown", reason_code=None)

        runtime.invoke, runtime.cancel = invoke, AsyncMock(side_effect=cancel)
        sdk = SimpleNamespace(
            plan=lambda *args, **kwargs: None,
            start_runtime=AsyncMock(return_value=runtime),
            check=AsyncMock(return_value=SimpleNamespace(outcome="passed")),
        )
        monkeypatch.setattr(fabric_sdk, "Fabric", lambda: sdk)
        profile = _protocol(retain_history=True).settings.model_dump()
        host = FakeHost(settings(protocol="fabric", fabric=profile))
        client = fabric_client.FabricClient(host.settings.protocol, tmp_path, 2, 2)
        host.runtime.client = client
        task = FakeTaskContext()
        worker = WorkerRun(task, host)
        await client.open()
        reading = asyncio.create_task(read_all(worker.events()))
        try:
            await started.wait()
            task.steer_with(STEERING, "correction")
            worker.steer()
            await cancelling.wait()
            assert not worker.door.admission_open
            assert len(requests) == 1 and task.settled == []
            finish.set()
            assert answers(await reading) == ["We open Tuesday at nine."]
            assert len(requests) == 2 and "Make it two." in requests[1].input
            assert task.settled == [("correction", "applied")]
            runtime.cancel.assert_awaited_once()
            sdk.start_runtime.assert_awaited_once()
            assert sdk.check.await_count == int(cancel_outcome == "already_completed")
        finally:
            finish.set()
            if not reading.done():
                reading.cancel()
            await asyncio.gather(reading, return_exceptions=True)
            await client.close()
            assert (await client.wait_closed()).confirmed

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("readiness", ["ready", "blocked"])
def test_fabric_cancels_and_waits_for_exact_terminal(monkeypatch, tmp_path, readiness):
    """The cancel report cannot replace the matched invocation terminal."""

    async def run():
        entered, release, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def stop():
            stopped.set()

        runtime = SimpleNamespace(
            runtime_id="fixture-runtime",
            status="active",
            cancel=AsyncMock(
                return_value=SimpleNamespace(outcome="cancelled", session_readiness=readiness, reason_code=None)
            ),
            stop=AsyncMock(side_effect=stop),
        )

        async def invoke(*, request):
            entered.set()
            await release.wait()
            return _result(runtime, request, status="cancelled" if runtime.cancel.await_count else "succeeded")

        runtime.invoke = AsyncMock(side_effect=invoke)
        sdk = SimpleNamespace(plan=lambda *args, **kwargs: None, start_runtime=AsyncMock(return_value=runtime))
        monkeypatch.setattr(fabric_sdk, "Fabric", lambda: sdk)
        protocol = _protocol()
        protocol.agent.prepare(tmp_path, "Read the business hours.")
        client = fabric_client.FabricClient(protocol, tmp_path, 2, 2)
        await client.open()
        assert protocol.config(tmp_path, role="conductor").runtime.timeout_seconds == 20
        mailbox = asyncio.Queue()
        session = await client.new_session(tmp_path, McpServer("w1", "http://localhost/mcp", "fixture"), mailbox)
        assert sdk.start_runtime.call_args.args[0].runtime.timeout_seconds is None

        fenced = session.prompt("Never sent", may_dispatch=lambda: False)
        await session.ended(fenced)
        assert (await mailbox.get()).dispatch == "not_dispatched"
        runtime.invoke.assert_not_called()

        first = session.prompt("Check Monday.")
        await entered.wait()
        assert mailbox.empty()
        assert await session.cancel() == "dispatched"
        assert runtime.cancel.call_args.kwargs["request_id"] == session.prompt_state(first).invocation_id
        assert not session.quiescent
        assert session.prompt_state(first).terminal is None
        release.set()
        await session.ended(first)
        assert isinstance(await mailbox.get(), PromptDispatched)
        terminal = await mailbox.get()
        assert terminal.terminal_confirmed and terminal.stop_reason == "cancelled"
        assert session.quiescent
        assert session.alive == (readiness == "ready")

        if readiness == "blocked":
            next_prompt = session.prompt("Continue.")
            await session.ended(next_prompt)
            assert (await mailbox.get()).dispatch == "not_dispatched"
            assert runtime.invoke.await_count == 1
            await client.close()
            assert (await client.wait_closed()).confirmed
            return

        runtime.cancel.reset_mock()
        next_prompt = session.prompt("Continue.")
        await session.ended(next_prompt)
        assert isinstance(await mailbox.get(), PromptDispatched)
        assert (await mailbox.get()) == MessageChunk(
            session.prompt_state(next_prompt).invocation_id, "We open Tuesday at nine.", next_prompt
        )
        assert (await mailbox.get()).invocation_usage == {"inputTokens": 8, "outputTokens": 4}
        release.clear()
        entered.clear()
        session.prompt("Check Wednesday.")
        await entered.wait()
        assert mailbox.empty()
        await client.close()
        await stopped.wait()
        closing = asyncio.create_task(client.wait_closed())
        await asyncio.sleep(0)
        assert not closing.done()
        release.set()
        assert (await closing).confirmed
        runtime.stop.assert_awaited_once()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize(
    ("readiness", "probe", "reusable"),
    [("ready", None, True), ("unknown", "passed", True), ("unknown", "failed", False)],
)
def test_fabric_cancel_of_completed_invocation_requires_ready_session(
    monkeypatch, tmp_path, readiness, probe, reusable
):
    """A completed invocation was not cancelled and must be ready before reuse."""

    async def run():
        entered, finish, cancelling = asyncio.Event(), asyncio.Event(), asyncio.Event()
        environment = _openshell_environment("exact-id")
        runtime = SimpleNamespace(runtime_id="fixture-runtime", status="active")
        sdk = SimpleNamespace(check=AsyncMock(return_value=SimpleNamespace(outcome=probe)))
        monkeypatch.setattr(fabric_sdk, "Fabric", lambda: sdk)
        client = fabric_client.FabricClient(_protocol(), tmp_path, 2, 1)
        client._alive = True
        session = FabricSession(client, runtime, environment, asyncio.Queue(), "worker")

        async def invoke(*, request):
            entered.set()
            await finish.wait()
            return _result(runtime, request)

        async def cancel(*, request_id, timeout_seconds):
            assert request_id == session.prompt_state(prompt).invocation_id
            cancelling.set()
            return SimpleNamespace(outcome="already_completed", session_readiness=readiness, reason_code=None)

        runtime.invoke, runtime.cancel = invoke, cancel
        prompt = session.prompt("Check Monday.")
        await entered.wait()
        stop = asyncio.create_task(session.cancel())
        await cancelling.wait()
        sdk.check.assert_not_awaited()
        assert await stop == "not_dispatched"
        assert not session.quiescent
        finish.set()
        await session.ended(prompt)
        await session.idle()
        assert session.prompt_state(prompt).terminal.stop_reason == "end_turn"
        assert session.alive is reusable
        if probe is not None:
            sdk.check.assert_awaited_once()
            checked = sdk.check.await_args.kwargs
            assert checked["environment"] is environment
            assert (checked["request"].runtime_id, checked["request"].level) == (runtime.runtime_id, "ready")
        else:
            sdk.check.assert_not_awaited()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_fabric_closes_before_a_queued_local_start(monkeypatch, tmp_path):
    """A queued startup ends cleanly when its client closes before SDK dispatch."""

    async def run():
        runtime = SimpleNamespace(runtime_id="fixture-local", status="active", stop=AsyncMock())
        sdk = SimpleNamespace(plan=lambda *args, **kwargs: None, start_runtime=AsyncMock(return_value=runtime))
        monkeypatch.setattr(fabric_sdk, "Fabric", lambda: sdk)
        protocol = _protocol()
        protocol.agent.prepare(tmp_path, "Run the task.")
        client = fabric_client.FabricClient(protocol, tmp_path, 2, 2)
        await client.open()
        server = McpServer("w1", "http://localhost/mcp", "fixture")
        opening = asyncio.create_task(client.new_session(tmp_path, server, asyncio.Queue()))
        await asyncio.sleep(0)
        assert client._starts
        sdk.start_runtime.assert_not_awaited()
        await client.close()
        try:
            with pytest.raises(RuntimeError, match="closed before runtime startup"):
                await opening
        finally:
            assert (await client.wait_closed()).workspace_safe
        sdk.start_runtime.assert_not_awaited()
        runtime.stop.assert_not_awaited()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize(
    ("startup_times_out", "cleanup_confirmed", "retry_count"),
    [(True, True, 0), (False, True, 0), (False, False, 0), (True, True, 2)],
)
def test_fabric_worker_keeps_its_slot_through_abandoned_startup_cleanup(
    monkeypatch, tmp_path, startup_times_out, cleanup_confirmed, retry_count
):
    """A worker's stop receipt waits for the exact unclaimed runtime to retire."""

    async def run():
        starting, finish_start = asyncio.Event(), asyncio.Event()
        stopping, finish_stop = asyncio.Event(), asyncio.Event()
        invocation = AsyncMock()

        async def start(*args, **kwargs):
            if start_runtime.await_count > 1:
                raise fabric_sdk.FabricConfigError("linked startup observed")
            starting.set()
            await finish_start.wait()
            return SimpleNamespace(runtime_id="unclaimed", status="active", invoke=invocation, stop=stop_runtime)

        async def stop():
            if stop_runtime.await_count <= retry_count:
                raise fabric_sdk.FabricRuntimeError("temporary stop failure", stage="stop", retryable=True)
            stopping.set()
            await finish_stop.wait()
            if not cleanup_confirmed:
                raise OSError("native shutdown could not be confirmed")

        stop_runtime = AsyncMock(side_effect=stop)
        start_runtime = AsyncMock(side_effect=start)
        sdk = SimpleNamespace(plan=lambda *args, **kwargs: None, start_runtime=start_runtime)
        monkeypatch.setattr(fabric_sdk, "Fabric", lambda: sdk)
        host = FakeHost(settings(protocol="fabric", fabric=_protocol().settings.model_dump(), stop_timeout_seconds=0.2))
        client = fabric_client.FabricClient(host.settings.protocol, tmp_path, 2, 2)
        host.runtime.client = client
        await client.open()
        if startup_times_out:
            client.start_timeout = 0.1
        worker = WorkerRun(FakeTaskContext(), host)
        reading = asyncio.create_task(read_all(worker.events()))
        linked_reading = None
        try:
            await starting.wait()
            assert host.runtime.places == 1
            if startup_times_out:
                with pytest.raises(TimeoutError):
                    await reading
                assert host.bridge.closed
                assert await worker.stop() == "unconfirmed"
                assert host.runtime.places == 1
                if retry_count:
                    linked = WorkerRun(FakeTaskContext(task_id="linked", continues=worker.execution_ref), host)
                    assert worker.retirement in linked.retirement.ancestors
                    linked_reading = asyncio.create_task(read_all(linked.events()))
                finish_start.set()
            else:
                stopper = asyncio.create_task(worker.stop())
                while not worker.native._releasing:
                    await asyncio.sleep(0)
                finish_start.set()
                await stopping.wait()
                assert await stopper == "unconfirmed"
            await asyncio.wait_for(stopping.wait(), timeout=1)
            assert host.runtime.places == 1
            assert not worker.retirement.local_ready
            start_runtime.assert_awaited_once()
            finish_stop.set()
            assert await asyncio.shield(worker.retirement.receipt) is cleanup_confirmed
            if linked_reading is not None:
                with pytest.raises(RuntimeError, match="Fabric could not start"):
                    await linked_reading
                assert start_runtime.await_count == 2
                assert client.alive
            assert host.runtime.places == int(not cleanup_confirmed)
            assert stop_runtime.await_count == retry_count + 1
            invocation.assert_not_awaited()
        finally:
            finish_start.set()
            finish_stop.set()
            await asyncio.gather(reading, return_exceptions=True)
            assert (await client.wait_closed()).confirmed is cleanup_confirmed
            if linked_reading is not None:
                linked_reading.cancel()
                await asyncio.gather(linked_reading, return_exceptions=True)

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize(
    ("provider", "attach_fails", "retry_count"),
    [
        ("local", False, 1),
        ("openshell", False, 1),
        ("openshell", True, 0),
        ("local", False, 2),
        ("openshell", False, 2),
    ],
)
def test_fabric_failed_start_unblocks_linked_work_without_closing(
    monkeypatch, tmp_path, provider, attach_fails, retry_count
):
    """Release the slot after an attachment rejection or confirmed cleanup of a failed startup."""

    async def run():
        stopping, finish_stop = asyncio.Event(), asyncio.Event()

        async def stop_runtime():
            if stop.await_count <= retry_count:
                raise fabric_sdk.FabricRuntimeError("temporary stop failure", stage="stop", retryable=True)
            stopping.set()
            if retry_count == 2:
                await finish_stop.wait()

        stop = AsyncMock(side_effect=stop_runtime)
        failed = fabric_sdk.FabricRuntimeError("startup failed with a cleanup handle", stage="start")
        failed._cleanup_runtime = SimpleNamespace(runtime_id="failed-startup", stop=stop)
        next_start = fabric_sdk.FabricConfigError("reject after observing the linked startup")
        start = AsyncMock(side_effect=[next_start] if attach_fails else [failed, next_start])
        environment = _openshell_environment("test-sandbox")
        attach = AsyncMock(return_value=environment)
        if attach_fails:
            attach.side_effect = [
                fabric_sdk.FabricRuntimeError("attach failed", stage="environment_attach"),
                environment,
            ]
        sdk = SimpleNamespace(
            plan=lambda *args, **kwargs: None,
            start_runtime=start,
            attach_environment=attach,
            start_runtime_in=start,
            release_environment=AsyncMock(),
        )
        protocol = (
            _protocol(
                environment={"provider": "openshell", "workspace": "/workspace"},
                attach={"sandbox_name": "operator-sandbox", "sandbox_id": "test-sandbox"},
            )
            if provider == "openshell"
            else _protocol()
        )
        monkeypatch.setattr(fabric_client, "_SANDBOXES", {})
        monkeypatch.setattr(fabric_sdk, "Fabric", lambda: sdk)
        host = FakeHost(settings(protocol="fabric", fabric=protocol.settings.model_dump()))
        client = fabric_client.FabricClient(host.settings.protocol, tmp_path, 2, 2)
        host.runtime.client = client
        await client.open()
        linked_reading = None
        try:
            worker = WorkerRun(FakeTaskContext(task_id="initial"), host)
            with pytest.raises(RuntimeError, match="Fabric could not start"):
                await read_all(worker.events())
            assert start.await_count == int(not attach_fails)
            linked = WorkerRun(FakeTaskContext(task_id="linked", continues=worker.execution_ref), host)
            if retry_count == 2:
                assert worker.retirement in linked.retirement.ancestors
            linked_reading = asyncio.create_task(read_all(linked.events()))
            if retry_count == 2:
                await asyncio.wait_for(stopping.wait(), timeout=1)
                assert host.runtime.places == 1
                assert not worker.retirement.local_ready
                start.assert_awaited_once()
                sdk.release_environment.assert_not_awaited()
            finish_stop.set()
            assert await asyncio.shield(worker.retirement.receipt) is True
            with pytest.raises(RuntimeError, match="Fabric could not start"):
                await linked_reading
            assert host.runtime.places == 0
            assert start.await_count == (1 if attach_fails else 2)
            assert stop.await_count == (0 if attach_fails else retry_count + 1)
            assert client.alive
        finally:
            finish_stop.set()
            assert (await client.wait_closed()).confirmed
            if linked_reading is not None:
                linked_reading.cancel()
                await asyncio.gather(linked_reading, return_exceptions=True)

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_fabric_retires_abandoned_openshell_start_and_detaches(monkeypatch, tmp_path):
    """A cancelled opener retains SDK ownership until stop and detach finish."""

    async def run():
        starting, complete = asyncio.Event(), asyncio.Event()
        calls = []
        runtime = SimpleNamespace(runtime_id="owned-runtime", status="active")
        environment = _openshell_environment("exact-id")

        async def start(config, handle, *, base_dir):
            assert base_dir == tmp_path and handle is environment
            starting.set()
            await complete.wait()
            return runtime

        async def stop():
            calls.append("stop owned runtime")

        async def detach(handle):
            assert handle is environment
            calls.append("detach borrowed sandbox")

        runtime.stop = stop
        sdk = SimpleNamespace(
            plan=lambda *args, **kwargs: None,
            attach_environment=AsyncMock(return_value=environment),
            start_runtime_in=start,
            release_environment=detach,
        )
        monkeypatch.setattr(fabric_sdk, "Fabric", lambda: sdk)
        protocol = _protocol(
            environment={"provider": "openshell", "workspace": "/workspace"},
            attach={"sandbox_name": "operator-sandbox", "sandbox_id": "exact-id"},
        )
        protocol.agent.prepare(tmp_path, "Read the business hours.")
        client = fabric_client.FabricClient(protocol, tmp_path, 2, 2)
        await client.open()
        opening = asyncio.create_task(
            client.new_session(tmp_path, McpServer("w1", "https://localhost/mcp", "fixture"), asyncio.Queue())
        )
        await starting.wait()
        opening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await opening
        close = asyncio.create_task(client.wait_closed())
        await asyncio.sleep(0)
        assert not close.done()
        complete.set()
        assert (await close).workspace_safe
        assert sdk.attach_environment.call_args.args[1].resource == {
            "sandbox_name": "operator-sandbox",
            "sandbox_id": "exact-id",
        }
        assert calls == ["stop owned runtime", "detach borrowed sandbox"]

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def _openshell_environment(sandbox_id, *, gateway="https://fixture.invalid", workspace=None):
    connection = {"gateway": gateway, "sandbox_id": sandbox_id}
    if workspace is not None:
        connection["workspace"] = workspace
    return fabric_sdk.EnvironmentHandle.from_mapping(
        {
            "environment_id": f"environment-{sandbox_id}",
            "provider": "openshell",
            "ownership": "caller_owned",
            "control_location": "in_env_control",
            "connection": connection,
        }
    )


@pytest.mark.parametrize("separate_clients", [False, True])
def test_fabric_serializes_openshell_starts_and_detaches_after_last_runtime(monkeypatch, tmp_path, separate_clients):
    """Launch both runtimes and detach only after the second runtime stops."""

    async def run():
        starting, start_released, second_attached = asyncio.Event(), asyncio.Event(), asyncio.Event()
        second_starting, second_start_released = asyncio.Event(), asyncio.Event()
        attachments = iter(
            (
                _openshell_environment("shared-id"),
                _openshell_environment("shared-id", gateway="https://fixture.invalid/", workspace="default"),
            )
        )
        start_calls = []
        active = set()
        releases = []

        async def attach(*args, **kwargs):
            handle = next(attachments)
            if "workspace" in handle.connection:
                second_attached.set()
            return handle

        async def start(config, handle, *, base_dir):
            start_calls.append(handle)
            if len(start_calls) == 1:
                starting.set()
                await start_released.wait()
            else:
                second_starting.set()
                await second_start_released.wait()
            runtime = SimpleNamespace(runtime_id=f"runtime-{len(start_calls)}", status="active")

            async def stop():
                active.remove(runtime.runtime_id)
                runtime.status = "stopped"

            active.add(runtime.runtime_id)
            runtime.stop = stop
            return runtime

        async def detach(handle):
            assert not active
            releases.append(handle)

        def sdk():
            return SimpleNamespace(
                plan=lambda *args, **kwargs: None,
                attach_environment=attach,
                start_runtime_in=start,
                release_environment=detach,
            )

        monkeypatch.setattr(fabric_sdk, "Fabric", sdk)
        protocol = _protocol(
            environment={"provider": "openshell", "workspace": "/workspace"},
            attach={"sandbox_name": "operator-sandbox", "sandbox_id": "shared-id"},
        )
        protocol.agent.prepare(tmp_path, "Run the task.")
        first_client = fabric_client.FabricClient(protocol, tmp_path, 2, 2)
        second_client = fabric_client.FabricClient(protocol, tmp_path, 2, 2) if separate_clients else first_client
        await first_client.open()
        if separate_clients:
            await second_client.open()

        server = McpServer("w1", "https://localhost/mcp", "fixture")
        first_start = asyncio.create_task(first_client.new_session(tmp_path, server, asyncio.Queue()))
        await starting.wait()
        second_start = asyncio.create_task(second_client.new_session(tmp_path, server, asyncio.Queue()))
        await second_attached.wait()
        assert len(start_calls) == 1
        start_released.set()
        first = await first_start
        await second_starting.wait()
        first.retire()
        await asyncio.sleep(0)
        assert first.runtime.status == "active"
        second_start_released.set()
        second = await second_start
        await first.wait_closed()
        assert first.runtime.status == "stopped"
        assert not releases
        if separate_clients:
            assert (await first_client.wait_closed()).workspace_safe

        assert second.runtime.status == "active"
        await second.wait_closed()
        assert (await second_client.wait_closed()).workspace_safe
        assert releases == [second.environment]

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize(("shared_sandbox", "busy"), [(True, False), (True, True), (False, False)])
def test_fabric_openshell_start_waits_for_owned_stop_rpc(monkeypatch, tmp_path, shared_sandbox, busy):
    """Wait for a same-sandbox stop RPC only, without blocking live work."""

    async def run():
        stop_entered, stop_can_end, second_attached = asyncio.Event(), asyncio.Event(), asyncio.Event()
        invocation_entered, invocation_can_end = asyncio.Event(), asyncio.Event()
        first_environment = _openshell_environment("stop-overlap")
        second_id = "stop-overlap" if shared_sandbox else "independent-sandbox"
        second_environment = _openshell_environment(second_id, workspace="default")
        environments = iter((first_environment, second_environment))
        first_runtime = SimpleNamespace(runtime_id="old-runtime", status="active")
        second_runtime = SimpleNamespace(runtime_id="new-runtime", status="active", stop=AsyncMock())

        async def attach(*args, **kwargs):
            environment = next(environments)
            if environment is second_environment:
                second_attached.set()
            return environment

        async def stop():
            stop_entered.set()
            await stop_can_end.wait()
            if busy and not invocation_can_end.is_set():
                raise fabric_sdk.FabricRuntimeError("invocation in progress", stage="stop", code="runtime_busy")

        async def invoke(*, request):
            invocation_entered.set()
            await invocation_can_end.wait()
            return _result(first_runtime, request)

        first_runtime.stop = AsyncMock(side_effect=stop)
        first_runtime.invoke = invoke
        sdk = SimpleNamespace(
            plan=lambda *args, **kwargs: None,
            attach_environment=attach,
            start_runtime_in=AsyncMock(side_effect=[first_runtime, second_runtime]),
            release_environment=AsyncMock(),
        )
        monkeypatch.setattr(fabric_sdk, "Fabric", lambda: sdk)
        protocol = _protocol(
            environment={"provider": "openshell", "workspace": "/workspace"},
            attach={"sandbox_name": "operator-sandbox", "sandbox_id": "stop-overlap"},
        )
        protocol.agent.prepare(tmp_path, "Run the task.")
        second_protocol = _protocol(
            environment={"provider": "openshell", "workspace": "/workspace"},
            attach={"sandbox_name": "operator-sandbox", "sandbox_id": second_id},
        )
        first_client = fabric_client.FabricClient(protocol, tmp_path, 2, 2)
        second_client = fabric_client.FabricClient(second_protocol, tmp_path, 2, 2)
        await asyncio.gather(first_client.open(), second_client.open())
        server = McpServer("w1", "https://localhost/mcp", "fixture")
        first = await first_client.new_session(tmp_path, server, asyncio.Queue())
        if busy:
            first.prompt("Keep the first invocation active.")
            await invocation_entered.wait()
        first.retire()
        await stop_entered.wait()
        opening = asyncio.create_task(second_client.new_session(tmp_path, server, asyncio.Queue()))
        await second_attached.wait()
        try:
            if shared_sandbox:
                sdk.start_runtime_in.assert_awaited_once()
            else:
                await opening
                assert sdk.start_runtime_in.await_count == 2
        finally:
            stop_can_end.set()
        second = await opening
        assert second.runtime is second_runtime
        if busy:
            first_runtime.stop.assert_awaited_once()
            invocation_can_end.set()
        assert (await first_client.wait_closed()).workspace_safe
        if shared_sandbox:
            sdk.release_environment.assert_not_awaited()
        else:
            sdk.release_environment.assert_awaited_once_with(first_environment)
        assert (await second_client.wait_closed()).workspace_safe
        assert [release.args[0] for release in sdk.release_environment.await_args_list] == (
            [second_environment] if shared_sandbox else [first_environment, second_environment]
        )
        assert first_runtime.stop.await_count == (2 if busy else 1)

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize(("failed_stops", "busy"), [(1, False), (2, False), (1, True)])
def test_fabric_retries_owned_runtime_stop(monkeypatch, tmp_path, failed_stops, busy):
    """Retain the exact runtime until a retry can stop it and release the attachment."""

    async def run():
        environment = _openshell_environment("stop-retry")
        first_stop, invocation_entered, invocation_can_end = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def stop():
            first_stop.set()
            if busy and not invocation_can_end.is_set():
                raise fabric_sdk.FabricRuntimeError("invocation in progress", stage="stop", code="runtime_busy")
            if runtime.stop.await_count <= failed_stops:
                raise fabric_sdk.FabricRuntimeError("temporary stop failure", stage="stop", retryable=True)
            invocation_can_end.set()

        async def invoke(*, request):
            invocation_entered.set()
            await invocation_can_end.wait()
            return _result(runtime, request, status="cancelled")

        runtime = SimpleNamespace(runtime_id="owned-runtime", status="active", stop=AsyncMock(side_effect=stop))
        runtime.invoke = AsyncMock(side_effect=invoke)
        sdk = SimpleNamespace(
            plan=lambda *args, **kwargs: None,
            attach_environment=AsyncMock(return_value=environment),
            start_runtime_in=AsyncMock(return_value=runtime),
            release_environment=AsyncMock(),
        )
        monkeypatch.setattr(fabric_sdk, "Fabric", lambda: sdk)
        protocol = _protocol(
            environment={"provider": "openshell", "workspace": "/workspace"},
            attach={"sandbox_name": "operator-sandbox", "sandbox_id": "stop-retry"},
        )
        protocol.agent.prepare(tmp_path, "Run the task.")
        client = fabric_client.FabricClient(protocol, tmp_path, 2, 2)
        await client.open()
        mailbox = asyncio.Queue()
        session = await client.new_session(tmp_path, McpServer("w1", "https://localhost/mcp", "fixture"), mailbox)
        prompt = session.prompt("Check Monday.")
        await invocation_entered.wait()
        assert mailbox.empty()

        if failed_stops == 1:
            session.retire()
            if busy:
                await first_stop.wait()
                runtime.stop.assert_awaited_once()
                sdk.release_environment.assert_not_awaited()
                invocation_can_end.set()
            await session.ended(prompt)
        receipts = await asyncio.gather(client.wait_closed(), client.wait_closed())
        assert all(receipt.workspace_safe for receipt in receipts)
        assert runtime.stop.await_count == failed_stops + 1
        assert session.prompt_state(prompt).terminal.terminal_confirmed
        runtime.invoke.assert_awaited_once()
        sdk.release_environment.assert_awaited_once_with(environment)

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("stop_behavior", ["busy", "pending_stop", "pending_invocation", "unconfirmed"])
def test_fabric_bounds_close_while_native_cleanup_is_pending(monkeypatch, tmp_path, stop_behavior):
    """Return an unconfirmed receipt while retaining the exact runtime and workspace ownership."""

    async def run():
        environment = _openshell_environment("pending-cleanup")
        invocation_started, finish_invocation, stop_started = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def invoke(*, request):
            invocation_started.set()
            await finish_invocation.wait()
            return _result(runtime, request, status="cancelled")

        async def stop():
            stop_started.set()
            if stop_behavior == "busy" and not finish_invocation.is_set():
                raise fabric_sdk.FabricRuntimeError("invocation in progress", stage="stop", code="runtime_busy")
            if stop_behavior == "pending_stop":
                await finish_invocation.wait()
            if stop_behavior == "unconfirmed":
                raise fabric_sdk.FabricRuntimeError("shutdown unconfirmed", stage="stop", code="stop_failed")

        runtime = SimpleNamespace(runtime_id="owned-runtime", status="active", stop=AsyncMock(side_effect=stop))
        runtime.invoke = AsyncMock(side_effect=invoke)
        sdk = SimpleNamespace(
            plan=lambda *args, **kwargs: None,
            attach_environment=AsyncMock(return_value=environment),
            start_runtime_in=AsyncMock(return_value=runtime),
            release_environment=AsyncMock(),
        )
        monkeypatch.setattr(fabric_client, "_SANDBOXES", {})
        monkeypatch.setattr(fabric_sdk, "Fabric", lambda: sdk)
        protocol = _protocol(
            environment={"provider": "openshell", "workspace": "/workspace"},
            attach={"sandbox_name": "operator-sandbox", "sandbox_id": "pending-cleanup"},
        )
        protocol.agent.prepare(tmp_path, "Run the task.")
        client = fabric_client.FabricClient(protocol, tmp_path, 2, 0.1)
        await client.open()
        session = await client.new_session(
            tmp_path, McpServer("w1", "https://localhost/mcp", "fixture"), asyncio.Queue()
        )
        prompt = session.prompt("Keep the invocation active.")
        await invocation_started.wait()
        session.retire()
        await stop_started.wait()
        try:
            receipts = await asyncio.wait_for(asyncio.gather(client.wait_closed(), client.wait_closed()), timeout=0.75)
            assert all(not receipt.confirmed and not receipt.workspace_safe for receipt in receipts)
            assert not (await asyncio.wait_for(client.wait_closed(), timeout=0.75)).workspace_safe
            assert session in client._sessions and not session.quiescent
            sdk.release_environment.assert_not_awaited()
            runtime.stop.assert_awaited_once()
        finally:
            finish_invocation.set()
            await session.ended(prompt)
            receipt = await client.wait_closed()
        if stop_behavior == "unconfirmed":
            assert not receipt.confirmed and not receipt.workspace_safe
            assert session in client._sessions
            sdk.release_environment.assert_not_awaited()
        else:
            assert receipt.confirmed and receipt.workspace_safe
            sdk.release_environment.assert_awaited_once_with(environment)
        assert runtime.stop.await_count == (2 if stop_behavior == "busy" else 1)

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_fabric_reclaims_workspace_after_late_confirmed_stop(monkeypatch, tmp_path):
    """A slow native stop retains its workspace and releases it automatically when confirmed."""

    async def run():
        stop_started, finish_stop, workspace_removed = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def stop():
            stop_started.set()
            await finish_stop.wait()

        runtime = SimpleNamespace(runtime_id="slow-stop", status="active", stop=AsyncMock(side_effect=stop))
        sdk = SimpleNamespace(plan=lambda *args, **kwargs: None, start_runtime=AsyncMock(return_value=runtime))
        monkeypatch.setattr(fabric_sdk, "Fabric", lambda: sdk)
        workspace = WorkFolder.make(tmp_path / "workspaces")
        workspace.protect_native_owner()
        remove = workspace.remove

        def remove_workspace():
            remove()
            workspace_removed.set()

        monkeypatch.setattr(workspace, "remove", remove_workspace)
        protocol = _protocol()
        protocol.agent.prepare(workspace.path, "Run the task.")
        client = fabric_client.FabricClient(protocol, workspace.path, 2, 0.1)
        process = RuntimeProcess(client, workspace)
        await client.open()
        await client.new_session(workspace.path, McpServer("w1", "https://localhost/mcp", "fixture"), asyncio.Queue())
        process.places = 1

        closing = asyncio.create_task(process.wait_closed())
        await stop_started.wait()
        try:
            receipt = await asyncio.wait_for(closing, timeout=0.75)
            assert not receipt.confirmed and not receipt.workspace_safe
            assert (workspace.path / NATIVE_OWNER).is_file()
            assert WorkFolder.sweep(workspace.path.parent) == 0
            assert process.places == 1
            runtime.stop.assert_awaited_once()
        finally:
            finish_stop.set()

        await asyncio.wait_for(workspace_removed.wait(), timeout=1)
        assert not workspace.path.exists()
        assert process.cleanup_receipt.confirmed and process.cleanup_receipt.workspace_safe
        assert process.places == 0
        runtime.stop.assert_awaited_once()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize(
    "lifecycle",
    [
        "stopped",
        "unconfirmed_stop",
        "unconfirmed_start",
        "retryable_start_cleanup",
        "unconfirmed_start_cleanup",
        "rejected_start",
        "openshell_not_ready",
        "openshell_storage_unavailable",
        "openshell_state_in_use",
        "openshell_validation_failed",
        "openshell_cleaned_up_start",
        "openshell_cleaned_up_deadline",
        "local_runtime_limit",
        "guest_runtime_limit",
    ],
)
def test_fabric_detaches_openshell_only_after_confirmed_cleanup(monkeypatch, tmp_path, lifecycle):
    """Retry detach after known settlement and retain ownership when start or stop is uncertain."""

    async def run():
        environment = _openshell_environment("retry-id")
        retry = fabric_sdk.FabricRuntimeError("temporary stop failure", retryable=True)
        stop_error = {
            "unconfirmed_stop": fabric_sdk.FabricRuntimeError("unconfirmed stop"),
            "retryable_start_cleanup": [retry, retry, None],
            "unconfirmed_start_cleanup": fabric_sdk.FabricRuntimeError("unconfirmed stop"),
        }.get(lifecycle)
        stop = AsyncMock(side_effect=stop_error)
        cleanup_handle = lifecycle in {"retryable_start_cleanup", "unconfirmed_start_cleanup"}
        runtime = SimpleNamespace(runtime_id="owned-runtime", status="active", stop=stop)
        detach = AsyncMock(side_effect=[fabric_sdk.FabricRuntimeError("temporary detach failure"), None])
        detach_started, finish_detach, detach_finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def slow_detach(handle):
            assert handle is environment
            detach_started.set()
            await finish_detach.wait()
            detach_finished.set()

        if lifecycle == "retryable_start_cleanup":
            detach.side_effect = slow_detach
        start_error = (
            fabric_sdk.FabricRuntimeError("unconfirmed startup with a handle", stage="start")
            if cleanup_handle
            else {
                "rejected_start": fabric_sdk.FabricConfigError("rejected configuration"),
                "unconfirmed_start": fabric_sdk.FabricRuntimeError(
                    "unconfirmed startup", stage="start", code="invalid_response"
                ),
                "openshell_not_ready": fabric_sdk.FabricRuntimeError(
                    "Fabric server did not become ready", stage="start", code="host_unavailable"
                ),
                "openshell_storage_unavailable": fabric_sdk.FabricRuntimeError(
                    "Artifact storage rejected startup", stage="start", code="invocation_storage_unavailable"
                ),
                "openshell_state_in_use": fabric_sdk.FabricRuntimeError(
                    "Runtime state is in use", stage="start", code="state_in_use"
                ),
                "openshell_validation_failed": fabric_sdk.FabricRuntimeError(
                    "Guest rejected the runtime configuration", stage="start", code="validation_failed"
                ),
                "openshell_cleaned_up_start": fabric_sdk.FabricRuntimeError(
                    "Adapter startup failed and was cleaned up",
                    stage="start",
                    code="adapter_start_failed",
                    details={"cause_code": "adapter_start_failed"},
                ),
                "openshell_cleaned_up_deadline": fabric_sdk.FabricRuntimeError(
                    "Adapter startup timed out and was cleaned up",
                    stage="start",
                    code="timeout",
                    details={"cause_code": "host_timeout"},
                ),
                "local_runtime_limit": fabric_sdk.FabricStateError(
                    "runtime records are occupied", stage="start", code="runtime_limit_reached"
                ),
                "guest_runtime_limit": fabric_sdk.FabricRuntimeError(
                    "runtime records are occupied", stage="start", code="runtime_limit_reached"
                ),
            }.get(lifecycle)
        )
        if cleanup_handle:
            start_error._cleanup_runtime = runtime
        monkeypatch.setattr(fabric_client, "_SANDBOXES", {})
        monkeypatch.setattr(
            fabric_sdk,
            "Fabric",
            lambda: SimpleNamespace(
                plan=lambda *args, **kwargs: None,
                attach_environment=AsyncMock(return_value=environment),
                start_runtime_in=AsyncMock(return_value=runtime, side_effect=start_error),
                release_environment=detach,
            ),
        )
        protocol = _protocol(
            environment={"provider": "openshell", "workspace": "/workspace"},
            attach={"sandbox_name": "operator-sandbox", "sandbox_id": "retry-id"},
        )
        protocol.agent.prepare(tmp_path, "Run the task.")
        client = fabric_client.FabricClient(protocol, tmp_path, 2, 2)
        await client.open()
        server = McpServer("w1", "https://localhost/mcp", "fixture")
        if start_error is None:
            session = await client.new_session(tmp_path, server, asyncio.Queue())
            await session.wait_closed()
            stop.assert_awaited_once()
        else:
            with pytest.raises(RuntimeError, match="Fabric could not start"):
                await client.new_session(tmp_path, server, asyncio.Queue())
            if lifecycle != "retryable_start_cleanup":
                assert stop.await_count == int(cleanup_handle)
        if lifecycle == "retryable_start_cleanup":
            closing = asyncio.create_task(client.wait_closed())
            await detach_started.wait()
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await closing
            finish_detach.set()
            assert (await client.wait_closed()).workspace_safe and detach_finished.is_set()
            assert stop.await_count == 3
            detach.assert_awaited_once_with(environment)
            return
        settled = lifecycle in {
            "stopped",
            "rejected_start",
            "openshell_not_ready",
            "openshell_storage_unavailable",
            "openshell_state_in_use",
            "openshell_validation_failed",
            "openshell_cleaned_up_start",
            "openshell_cleaned_up_deadline",
            "local_runtime_limit",
            "guest_runtime_limit",
        }
        assert (await client.wait_closed()).workspace_safe is settled
        assert detach.await_count == (2 if settled else 0)
        if cleanup_handle:
            stop.assert_awaited_once()

    asyncio.run(asyncio.wait_for(run(), timeout=5))
