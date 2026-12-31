# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D103

"""Operator profiles and model selection for the optional Fabric backend."""

import asyncio
import json

import pytest

from nemotron_voice_agent.core.delegation.api.service import InvalidRequest
from nemotron_voice_agent.core.delegation.app import build_core, configured_conversation_model
from nemotron_voice_agent.core.delegation.backend.harness import source
from nemotron_voice_agent.core.delegation.backend.harness.adapter import HarnessAdapter
from nemotron_voice_agent.core.delegation.backend.harness.fabric.settings import FabricSettings
from nemotron_voice_agent.core.delegation.backend.harness.settings import HarnessSettings
from nemotron_voice_agent.core.delegation.config import BackendChoice, CoreSettings
from nemotron_voice_agent.core.delegation.im.input import BackendTask
from nemotron_voice_agent.core.delegation_contract import ModelEndpoint
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.factory import core_client, example_config, ui_bot_core
from tests.unit.pipecat.core_helpers import CORE_TEXTS
from tests.unit.pipecat.delegation_core.harness.doubles import PROMPTS, settings, vocabulary
from tests.unit.pipecat.delegation_core.helpers import MENU, ScriptedAdapter, answer, app_call

MODEL = {"provider": "custom", "model": "native/model", "api_key_env": "TEST_WORKER_API_KEY"}
TARGET = {"harness": {"adapter_id": "example.fabric.worker"}}
PROFILE = {**TARGET, "models": {"default": MODEL}}
OPENSHELL = {"provider": "openshell", "workspace": "/workspace"}
SANDBOX = {"sandbox_name": "test-worker", "sandbox_id": "test-owned-sandbox-id"}
DIRECT = ModelEndpoint(model="direct/model", base_url="https://direct.example/v1", api_key="test-direct-secret")


@pytest.mark.parametrize("target", [TARGET, {"workflow": {"target_id": "example.fabric.worker"}}])
def test_configured_target_selects_fabric_instead_of_the_inherited_acp_agent(target):
    parsed = settings(protocol="fabric", fabric={**target, "models": PROFILE["models"]})
    assert parsed.describe()["protocol"] == "fabric"
    assert parsed.agent.name == "example.fabric.worker"
    assert not parsed.agent.capabilities.continuation
    assert parsed.fabric.environment.provider == "local"
    assert parsed.fabric.models.default.model == "native/model"


def test_retained_history_can_be_enabled_for_a_fabric_target():
    parsed = settings(protocol="fabric", fabric={**PROFILE, "retain_history": True})
    assert parsed.agent.capabilities.continuation


@pytest.mark.parametrize(
    ("field", "value"),
    [("pass_env", []), ("pass_env", None), ("pass_env", ["PATH"]), ("env", {}), ("env", {"TOKEN": "fixture-value"})],
)
def test_fabric_rejects_acp_environment_controls(field, value):
    with pytest.raises(ValueError, match=rf"Remove backend\.harness\.{field} for Fabric") as refused:
        settings(protocol="fabric", fabric=PROFILE, **{field: value})
    assert "input_value=" not in str(refused.value)


def test_shipped_ui_bot_can_select_fabric_with_a_partial_override():
    config = example_config()
    config.ui_bot.core["backend"].update(adapter="harness", harness={"protocol": "fabric", "fabric": PROFILE})
    block = ui_bot_core(config).backend.blocks["harness"]
    assert "pass_env" not in block
    assert HarnessSettings.model_validate(block).fabric.models.default.model == MODEL["model"]


def test_fabric_keeps_adapter_model_extensions():
    extensions = {"api": "openai-completions", "input": ["text"]}
    parsed = FabricSettings.model_validate({**TARGET, "models": {"default": {**MODEL, **extensions}}})
    assert parsed.model_dump(exclude_none=True)["models"]["default"] == {**MODEL, "settings": {}, **extensions}


def test_openshell_profile_requires_and_keeps_exact_borrowed_identity():
    parsed = FabricSettings.model_validate({**PROFILE, "environment": OPENSHELL, "attach": SANDBOX})
    assert parsed.environment.provider == "openshell"
    assert parsed.environment.workspace == "/workspace"
    assert parsed.attach.model_dump() == SANDBOX


@pytest.mark.parametrize(
    ("profile", "reason"),
    [
        ({"models": PROFILE["models"]}, "select exactly one of harness or workflow"),
        ({**PROFILE, "workflow": {"target_id": "other"}}, "select exactly one of harness or workflow"),
        ({**PROFILE, "environment": OPENSHELL}, "attach is required for OpenShell"),
        ({**PROFILE, "attach": SANDBOX}, "only applies to OpenShell"),
        ({**PROFILE, "environment": OPENSHELL, "attach": {"sandbox_name": "test-worker"}}, "sandbox_id"),
        (
            {**PROFILE, "environment": {**OPENSHELL, "workspace": "../workspace"}, "attach": SANDBOX},
            "absolute POSIX task path",
        ),
        ({**TARGET, "models": {"default": {**MODEL, "api_key": "raw-secret"}}}, "use api_key_env"),
    ],
)
def test_profile_rejects_ambiguous_target_or_credentials(profile, reason):
    with pytest.raises(ValueError, match=reason):
        FabricSettings.model_validate(profile)


@pytest.mark.parametrize("protocol, packages", [("fabric", ("nemo_fabric", "mcp")), ("acp", ("acp", "mcp"))])
def test_only_the_selected_protocol_dependencies_are_required(monkeypatch, tmp_path, protocol, packages):
    checked = []

    def installed(name):
        checked.append(name)
        return object() if name in packages else None

    monkeypatch.setattr(source, "find_spec", installed)
    block = {"protocol": protocol, "prompts": PROMPTS, "work_root": str(tmp_path)}
    block.update({"fabric": PROFILE} if protocol == "fabric" else {"command": ["test-acp"]})
    built = source.HarnessSource.from_settings(block, endpoints=lambda _: DIRECT, tools=tuple, vocabulary=vocabulary())
    assert tuple(checked) == packages
    assert built.settings.protocol_name == protocol


@pytest.mark.parametrize(
    ("adapter", "harness"),
    [
        ("harness", {"protocol": "acp", "fabric": None}),
        ("llm", {"protocol": "fabric", "fabric": PROFILE}),
    ],
)
def test_fabric_preflight_skips_inactive_profiles_without_checking_dependencies(monkeypatch, adapter, harness):
    monkeypatch.setattr(source, "find_spec", lambda name: pytest.fail(f"Unexpected dependency check for {name}"))
    backend = BackendChoice.model_validate(
        {"adapter": adapter, "slot": "thinker-llm", "prompt": "generic", "harness": harness}
    )
    assert configured_conversation_model(backend) is None


@pytest.fixture
def fabric_core(monkeypatch, tmp_path):
    monkeypatch.setattr(source, "find_spec", lambda _: object())

    def endpoints(model):
        if model not in (None, DIRECT.model):
            raise LookupError(model)
        return DIRECT

    core_settings = CoreSettings.parse(
        {
            "backend": {
                "adapter": "harness",
                "slot": "thinker-llm",
                "prompt": "generic",
                "harness": {"protocol": "fabric", "fabric": PROFILE, "max_running": 1, "work_root": str(tmp_path)},
            }
        },
        CORE_TEXTS,
    )
    return build_core(core_settings, endpoints=endpoints, defaults=BackendTask(DIRECT.model, "Test instructions", []))


def test_fabric_conversations_use_the_profile_model_and_stateless_calls_keep_the_direct_model(fabric_core):
    built = fabric_core
    description = built.describe()
    assert (description["model"], description["one_shot_adapter"]) == (MODEL["model"], "llm")
    assert description["restricted_execution"] == "llm"
    assert MODEL["api_key_env"] not in json.dumps(description)
    assert DIRECT.api_key not in json.dumps(description)
    assert built.session().defaults.model == MODEL["model"]
    assert built.one_shot_session().defaults.model == DIRECT.model

    async def check_models():
        try:
            await built.check_model(MODEL["model"])
            await built.stateless_backend.check_model(DIRECT.model)
            with pytest.raises(ValueError, match="not in the model catalog"):
                await built.stateless_backend.check_model(MODEL["model"])
        finally:
            await built.aclose()

    asyncio.run(check_models())


def test_a_wrong_model_cannot_start_or_steer_fabric_work_but_owed_results_are_accepted(fabric_core, monkeypatch):
    async def verify():
        worker = ScriptedAdapter([app_call(call_id="fixture-call"), answer("The menu is ready.")])
        monkeypatch.setattr(HarnessAdapter, "_warm", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(HarnessAdapter, "_start_native", lambda _adapter, task: worker.start(task))
        client = core_client(fabric_core)
        try:
            conversation = (await client.create_conversation({}))["id"]
            user = {"type": "message", "role": "user", "content": "Please read the menu."}
            request = {"conversation": conversation, "model": DIRECT.model, "input": [user], "tools": [MENU]}
            with pytest.raises(InvalidRequest, match="native/model") as refused:
                await client.create_response(request)
            assert refused.value.param == "model"
            assert worker.runs == []

            stream = await client.create_response({**request, "model": ""})
            async with asyncio.timeout(3):
                events = [event async for event in stream]
            call = next(item for item in events[-1]["response"]["output"] if item["type"] == "function_call")
            receipt = {"type": "function_call_output", "call_id": call["call_id"], "output": '{"items": ["chai"]}'}
            for inputs in ([user], [receipt, user]):
                with pytest.raises(InvalidRequest, match="native/model"):
                    await client.create_response({**request, "input": inputs})

            stream = await client.create_response({**request, "input": [receipt]})
            async with asyncio.timeout(3):
                events = [event async for event in stream]
            assert events[-1]["type"] == "response.completed"
            assert events[-1]["response"]["model"] == MODEL["model"]
            assert len(worker.runs) == 1
            history = (await client.list_conversation_items(conversation))["data"]
            returned = [item for item in history if item.get("type") == "function_call_output"]
            assert [item["call_id"] for item in returned] == [receipt["call_id"]]
        finally:
            await client.aclose()

    asyncio.run(verify())
