# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check explicitly enabled FBL decision services and the optional health handoff."""

import asyncio
from unittest.mock import AsyncMock, call

import pytest
import yaml
from pydantic import ValidationError

import nemotron_voice_agent.core.fbl_decision_models as models

CATALOG = {
    "audio-decisions": {
        "dialog-dcn-1": {
            "backend": "dialog-dcn",
            "base_url": "http://dialog-dcn:8610",
            "health_path": "/docs",
            "threshold": 0.8,
        },
    },
    "text-decisions": {
        "nemotron-decision-8b": {
            "base_url": "http://nemotron-35-decision-vllm:8000/v1",
            "health_path": "/health",
            "model_id": "nvidia/nemotron-3.5-decision-8b",
        },
    },
}


def test_text_decision_rejects_infinite_timeout_from_yaml():
    """Keep the Talker fallback bounded if a configured classifier never replies."""
    config = yaml.safe_load("text: {mode: backchannel, timeout_seconds: .inf}")

    with pytest.raises(ValidationError, match="Input should be a finite number"):
        models.DecisionModelsConfig.model_validate(config)


def test_healthy_catalog_services_are_off_by_default(monkeypatch):
    """A ready sidecar alone must not opt the example into a model."""
    monkeypatch.delenv("DISABLED_SERVICE_SLOTS", raising=False)
    probe = AsyncMock(return_value=True)
    monkeypatch.setattr(models, "_ready", probe)

    endpoints = asyncio.run(models.ready_decision_models(models.DecisionModelsConfig(), CATALOG))

    assert endpoints == models.DecisionModelEndpoints()
    probe.assert_not_called()


def test_unavailable_audio_keeps_ready_text_in_its_configured_mode(monkeypatch):
    """An unavailable service does not prevent using the other model."""
    monkeypatch.delenv("DISABLED_SERVICE_SLOTS", raising=False)
    probe = AsyncMock(side_effect=[False, True])
    monkeypatch.setattr(models, "_ready", probe)
    config = models.DecisionModelsConfig(
        audio=models.AudioDecisionConfig(enabled=True),
        text=models.TextDecisionConfig(mode="shadow", threshold=0.97, timeout_seconds=0.2),
    )

    endpoints = asyncio.run(models.ready_decision_models(config, CATALOG))

    assert endpoints.audio is None
    assert endpoints.text == models.TextDecisionEndpoint(
        "http://nemotron-35-decision-vllm:8000/v1", "nvidia/nemotron-3.5-decision-8b", "shadow", 0.97, 0.2
    )
    probe.assert_has_awaits(
        [
            call("http://dialog-dcn:8610", "/docs"),
            call("http://nemotron-35-decision-vllm:8000/v1", "/health"),
        ],
        any_order=True,
    )


def test_yaml_block_urls_are_normalized_for_health_and_inference(monkeypatch):
    """Use the same clean URL for the health check and model calls."""
    monkeypatch.delenv("DISABLED_SERVICE_SLOTS", raising=False)
    probe = AsyncMock(return_value=True)
    monkeypatch.setattr(models, "_ready", probe)
    config = models.DecisionModelsConfig.model_validate({"audio": {"enabled": True}, "text": {"mode": "backchannel"}})
    catalog = yaml.safe_load(
        """\
audio-decisions:
  dialog-dcn-1:
    backend: dialog-dcn
    base_url: |
      http://detector:8610
text-decisions:
  nemotron-decision-8b:
    model_id: classifier
    base_url: |
      http://classifier:8000/v1
"""
    )

    endpoints = asyncio.run(models.ready_decision_models(config, catalog))

    assert endpoints.audio == models.AudioDecisionEndpoint("http://detector:8610", 0.8)
    assert endpoints.text == models.TextDecisionEndpoint(
        "http://classifier:8000/v1", "classifier", "backchannel", 0.95, 0.3
    )
    probe.assert_has_awaits([call("http://detector:8610", "/docs"), call("http://classifier:8000/v1", "/health")])


@pytest.mark.parametrize(
    ("slot", "service"),
    [("audio-decisions", "dialog-dcn-1"), ("text-decisions", "nemotron-decision-8b")],
)
@pytest.mark.parametrize("invalid_value", [None, ["invalid"]])
@pytest.mark.parametrize("blank_slot", [True, False])
def test_invalid_optional_catalog_entry_keeps_the_other_service(monkeypatch, slot, service, invalid_value, blank_slot):
    """A blank or malformed YAML slot or entry must not block session startup or disable its peer."""
    monkeypatch.delenv("DISABLED_SERVICE_SLOTS", raising=False)
    probe = AsyncMock(side_effect=lambda url, _path: bool(url))
    monkeypatch.setattr(models, "_ready", probe)
    config = models.DecisionModelsConfig(
        audio=models.AudioDecisionConfig(enabled=True),
        text=models.TextDecisionConfig(mode="shadow"),
    )
    catalog = {**CATALOG, slot: invalid_value if blank_slot else {service: invalid_value}}

    endpoints = asyncio.run(models.ready_decision_models(config, catalog))

    if slot == "audio-decisions":
        assert endpoints.audio is None
        assert endpoints.text == models.TextDecisionEndpoint(
            "http://nemotron-35-decision-vllm:8000/v1", "nvidia/nemotron-3.5-decision-8b", "shadow", 0.95, 0.3
        )
    else:
        assert endpoints.audio == models.AudioDecisionEndpoint("http://dialog-dcn:8610", 0.8)
        assert endpoints.text is None


def test_operator_can_disable_text_independently_of_audio(monkeypatch):
    """The deployment override disables only the named service slot."""
    monkeypatch.setenv("DISABLED_SERVICE_SLOTS", "text-decisions")

    async def ready(url, _path):
        return bool(url)

    monkeypatch.setattr(models, "_ready", ready)
    config = models.DecisionModelsConfig(
        audio=models.AudioDecisionConfig(enabled=True, threshold=0.87),
        text=models.TextDecisionConfig(mode="backchannel"),
    )

    endpoints = asyncio.run(models.ready_decision_models(config, CATALOG))

    assert endpoints.audio == models.AudioDecisionEndpoint("http://dialog-dcn:8610", 0.87)
    assert endpoints.text is None
