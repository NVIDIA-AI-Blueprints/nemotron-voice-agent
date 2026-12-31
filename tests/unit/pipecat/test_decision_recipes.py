# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check how the enabled decision sidecars are launched and selected."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import yaml

from nemotron_voice_agent.core import fbl_decision_models
from nemotron_voice_agent.core.catalog import load_yaml_file
from nemotron_voice_agent.core.fbl_decision_models import (
    AudioDecisionEndpoint,
    DecisionModelEndpoints,
    DecisionModelsConfig,
    TextDecisionEndpoint,
)
from nemotron_voice_agent.core.paths import REPO_ROOT
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.decision_models import frontend_decision_models
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.models.endpoints import ExampleCatalog
from nemotron_voice_agent.pipecat.runtime import utils

SIDECARS = REPO_ROOT / "docker" / "sidecars"


def test_audio_decision_profiles() -> None:
    """Only recipes with headroom start audio decisions by default; others opt in via audio-decisions."""
    filename = "docker-compose.dialog-dcn.yaml"
    compose = load_yaml_file(REPO_ROOT / "docker" / "pipecat" / "docker-compose.yaml")
    assert f"../sidecars/{filename}" in {item["path"] for item in compose["include"]}
    (service,) = load_yaml_file(SIDECARS / filename)["services"].values()
    assert set(service["profiles"]) == {
        "audio-decisions",
        "generic-assistant/single-gpu",
        "vision-assistant-subagents/server",
        "vision-assistant-subagents/single-gpu",
    }
    assert "generic-assistant/server" not in service["profiles"]
    perf_env = compose["services"]["generic-assistant-server-perf"]["environment"]
    assert set(perf_env["DISABLED_SERVICE_SLOTS"].split(",")) == {"audio-decisions"}


def test_text_decision_profiles() -> None:
    """Only the Vision Assistant Single GPU recipe and opt-in profile start the text decision service."""
    filename = "docker-compose.nemotron35-decision.yaml"
    compose = load_yaml_file(REPO_ROOT / "docker" / "pipecat" / "docker-compose.yaml")
    assert f"../sidecars/{filename}" in {item["path"] for item in compose["include"]}
    (service,) = load_yaml_file(SIDECARS / filename)["services"].values()
    assert set(service["profiles"]) == {
        "vision-assistant-subagents/single-gpu",
        "nemotron-35-decision-single-gpu",
    }


def test_fbl_decisions_use_the_primary_slots_auto_recipe(tmp_path: Path, monkeypatch) -> None:
    """Two healthy decision catalogs cannot override the recipe selected for the Talker."""
    catalog = {
        recipe: {
            "llm": {"talker": {"base_url": f"http://127.0.0.1:{port}/v1", "model_id": "talker"}},
            "audio-decisions": {
                "dialog-dcn-1": {
                    "backend": "dialog-dcn",
                    "base_url": f"http://127.0.0.1:{port + 1}",
                    "threshold": threshold,
                },
            },
            "text-decisions": {
                "nemotron-decision-8b": {
                    "base_url": f"http://127.0.0.1:{port + 2}/v1",
                    "model_id": "decision",
                },
            },
        }
        for recipe, port, threshold in (("server", 18100, 0.7), ("single-gpu", 18200, 0.9))
    }
    path = tmp_path / "services.yaml"
    path.write_text(yaml.safe_dump(catalog), encoding="utf-8")
    (tmp_path / "settings.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("SERVICES_PATH", str(path))
    monkeypatch.setenv("SERVICE_RECIPE", "auto")
    monkeypatch.setenv("NVIDIA_API_KEY", "")
    monkeypatch.delenv("DISABLED_SERVICE_SLOTS", raising=False)
    server_url = "http://127.0.0.1:18100/v1"
    talker_url = "http://127.0.0.1:18200/v1"
    config = DecisionModelsConfig.model_validate({"audio": {"enabled": True}, "text": {"mode": "shadow"}})
    binding = utils._example_binding({"services": {"llm": ["talker"]}})

    with (
        patch.object(utils, "_effective_binding", return_value=binding),
        patch.object(utils, "is_endpoint_reachable", side_effect=lambda url: url != server_url) as discovery,
        patch.object(fbl_decision_models, "_ready", new_callable=AsyncMock, return_value=True) as ready,
    ):
        selected = ExampleCatalog.read()
        endpoints = asyncio.run(frontend_decision_models(config, selected.self_hosted_recipe))

    assert set(selected.offered) == {"llm"}
    assert selected.model("llm").base_url == talker_url
    assert {item.args[0] for item in discovery.call_args_list} == {server_url, talker_url}
    assert endpoints == DecisionModelEndpoints(
        AudioDecisionEndpoint("http://127.0.0.1:18201", 0.9),
        TextDecisionEndpoint("http://127.0.0.1:18202/v1", "decision", "shadow", 0.95, 0.3),
    )
    assert {item.args[0] for item in ready.await_args_list} == {
        "http://127.0.0.1:18201",
        "http://127.0.0.1:18202/v1",
    }


def test_fbl_decisions_skip_load_without_a_local_recipe() -> None:
    """A Cloud-only deployment falls back to the ordinary turn and routing behavior."""
    enabled = DecisionModelsConfig.model_validate({"audio": {"enabled": True}, "text": {"mode": "shadow"}})
    with patch.object(utils, "load_yaml_file") as load:
        assert asyncio.run(frontend_decision_models(enabled, None)) == DecisionModelEndpoints()
    load.assert_not_called()
