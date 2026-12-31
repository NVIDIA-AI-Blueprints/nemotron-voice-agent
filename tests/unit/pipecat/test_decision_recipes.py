# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the decision sidecar defaults without requiring a GPU or Docker daemon."""

from nemotron_voice_agent.core.catalog import load_yaml_file
from nemotron_voice_agent.core.paths import REPO_ROOT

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
