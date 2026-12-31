# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deployment options for the optional Frontend/Backend Live decision models."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, StrictBool

from nemotron_voice_agent.core.strict_settings import Seconds, StrictSettings, Text

Probability = Annotated[float, Field(strict=True, ge=0, le=1)]
TextDecisionMode = Literal["shadow", "backchannel", "route"]


class AudioDecisionConfig(StrictSettings):
    """Select a catalog detector for the end of a caller's turn."""

    enabled: StrictBool = False
    service: Text = "dialog-dcn-1"
    threshold: Probability | None = None


class TextDecisionConfig(StrictSettings):
    """Select a catalog classifier and the effect its choices can have on routing."""

    mode: Literal["off"] | TextDecisionMode = "off"
    service: Text = "nemotron-decision-8b"
    threshold: Probability = 0.95
    timeout_seconds: Seconds = Field(default=0.3, allow_inf_nan=False)


class DecisionModelsConfig(StrictSettings):
    """Enable Audio and Text Decisions independently for new sessions."""

    audio: AudioDecisionConfig = Field(default_factory=AudioDecisionConfig)
    text: TextDecisionConfig = Field(default_factory=TextDecisionConfig)

    def services(self) -> dict[str, list[str]]:
        """Return the enabled catalog slots and their selected service keys."""
        disabled = {slot.strip() for slot in os.getenv("DISABLED_SERVICE_SLOTS", "").split(",")}
        selected = {}
        if self.audio.enabled and "audio-decisions" not in disabled:
            selected["audio-decisions"] = [self.audio.service]
        if self.text.mode != "off" and "text-decisions" not in disabled:
            selected["text-decisions"] = [self.text.service]
        return selected


@dataclass(frozen=True)
class AudioDecisionEndpoint:
    """A Dialog-DCN endpoint and its completion threshold."""

    base_url: str
    threshold: float


@dataclass(frozen=True)
class TextDecisionEndpoint:
    """A System One endpoint and its frontend routing settings."""

    base_url: str
    model_id: str
    mode: TextDecisionMode
    threshold: float
    timeout_seconds: float


@dataclass(frozen=True)
class DecisionModelEndpoints:
    """The optional decision endpoints resolved for one session."""

    audio: AudioDecisionEndpoint | None = None
    text: TextDecisionEndpoint | None = None


def _optional_entry(catalog: Mapping[str, object], slot: str, service: str) -> Mapping[str, object]:
    """Treat blank or malformed optional slots and entries as unavailable."""
    section = catalog.get(slot)
    entry = section.get(service) if isinstance(section, Mapping) else None
    return entry if isinstance(entry, Mapping) else {}


async def ready_decision_models(config: DecisionModelsConfig, catalog: Mapping[str, object]) -> DecisionModelEndpoints:
    """Select opted-in endpoints that answer their health checks for this session."""
    services = config.services()
    if not services:
        return DecisionModelEndpoints()

    audio = _optional_entry(catalog, "audio-decisions", config.audio.service) if "audio-decisions" in services else {}
    text = _optional_entry(catalog, "text-decisions", config.text.service) if "text-decisions" in services else {}
    audio_url = str(audio.get("base_url") or "").strip() if audio.get("backend") == "dialog-dcn" else ""
    threshold = config.audio.threshold
    if threshold is None:
        value = audio.get("threshold", 0.8)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1:
            threshold = float(value)
        else:
            audio_url = ""
    text_model = str(text.get("model_id") or "")
    text_url = str(text.get("base_url") or "").strip() if text_model else ""
    if not (audio_url or text_url):
        return DecisionModelEndpoints()

    audio_ready, text_ready = await asyncio.gather(
        _ready(audio_url, str(audio.get("health_path") or "/docs")),
        _ready(text_url, str(text.get("health_path") or "/health")),
    )
    return DecisionModelEndpoints(
        AudioDecisionEndpoint(audio_url, threshold) if audio_ready and threshold is not None else None,
        TextDecisionEndpoint(text_url, text_model, config.text.mode, config.text.threshold, config.text.timeout_seconds)
        if text_ready and config.text.mode != "off"
        else None,
    )


async def _ready(base_url: str, health_path: str) -> bool:
    """Bound an optional health probe, falling back when the service is unavailable."""
    if not base_url:
        return False

    import httpx

    try:
        parsed = urlsplit(base_url)
        url = urlunsplit((parsed.scheme, parsed.netloc, health_path, "", ""))
        async with asyncio.timeout(0.3), httpx.AsyncClient() as client:
            return (await client.get(url)).is_success
    except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, ValueError):
        return False
