# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the audio-decision sidecar defaults without requiring a GPU or Docker daemon."""

from nemotron_voice_agent.core.catalog import load_yaml_file
from nemotron_voice_agent.core.paths import REPO_ROOT

SIDECARS = REPO_ROOT / "docker" / "sidecars"


def test_audio_decision_profiles() -> None:
    """Only the two standard self-hosted Generic Assistant recipes start the audio decision service."""
    filename = "docker-compose.dialog-dcn.yaml"
    compose = load_yaml_file(REPO_ROOT / "docker" / "pipecat" / "docker-compose.yaml")
    assert f"../sidecars/{filename}" in {item["path"] for item in compose["include"]}
    (service,) = load_yaml_file(SIDECARS / filename)["services"].values()
    assert set(service["profiles"]) == {"generic-assistant/server", "generic-assistant/single-gpu"}
    perf_env = compose["services"]["generic-assistant-server-perf"]["environment"]
    assert set(perf_env["DISABLED_SERVICE_SLOTS"].split(",")) == {"audio-decisions"}
