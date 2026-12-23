# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure the shared delegation Core for the LiveKit example."""

from __future__ import annotations

import os

from nemotron_voice_agent.core.catalog import load_catalog
from nemotron_voice_agent.core.delegation.api.local import LocalResponsesClient
from nemotron_voice_agent.core.delegation.api.service import ResponsesService
from nemotron_voice_agent.core.delegation.app import build_core, tool_sources
from nemotron_voice_agent.core.delegation.config import CoreSettings
from nemotron_voice_agent.core.delegation.im.input import BackendTask
from nemotron_voice_agent.core.delegation_contract import ModelEndpoint
from nemotron_voice_agent.core.fbl_prompts import load_prompts
from nemotron_voice_agent.core.fbl_settings import AppWaitConfig, ContextConfig, SpeechHoldConfig
from nemotron_voice_agent.core.registry import framework_section
from nemotron_voice_agent.livekit.examples.generic_assistant.config import (
    available_services,
    load_config,
    resolve_entry,
)

EXAMPLE = "frontend-backend-live"


def example_config() -> dict:
    """Read the example's model and Core settings from the registry."""
    return framework_section("livekit")["examples"][EXAMPLE]


def core_settings(*, cafe: bool = False) -> CoreSettings:
    """Use the shared Core defaults, with local café tools for the native browser path."""
    config = example_config()
    return CoreSettings.parse(config["cafe_core"] if cafe else config["core"], load_prompts().core)


def frontend_settings(*, cafe: bool = False) -> dict:
    """Read the frontend presentation settings for room and Live API sessions."""
    cascade = example_config().get("frontend", {}).get("cascade", {})
    delegation = core_settings(cafe=cafe).delegation
    return {
        "memory": ContextConfig.model_validate(cascade.get("memory") or {}),
        "delegation_settings": AppWaitConfig.model_validate(cascade.get("delegation") or {}),
        "speech_hold": SpeechHoldConfig.model_validate(cascade.get("speech") or {}),
        "client_tool_timeout_seconds": delegation.client_tool_timeout_seconds,
        "display_label": delegation.display_label,
    }


def _backend_entries(catalog: dict, recipe: str, keys: list[str]) -> dict[str, dict]:
    available = available_services(catalog, recipe)["llm"]
    return {key: resolve_entry(catalog, recipe, "llm", key) for key in keys if key in available}


def backend_models(recipe: str) -> list[str]:
    """List the backend model IDs accepted by the configured recipe."""
    config = example_config()
    entries = _backend_entries(load_catalog(), recipe, config["services"][core_settings().backend.slot])
    return list(dict.fromkeys(entry["model_id"] for entry in entries.values()))


def create_core(recipe: str, *, cafe: bool = False) -> LocalResponsesClient:
    """Use the same Core, tools, and private caller evidence in both framework entry points."""
    config, catalog = example_config(), load_catalog()
    settings = core_settings(cafe=cafe)
    entries = _backend_entries(catalog, recipe, config["services"][settings.backend.slot])
    preferred = (os.getenv("LLM_SERVICE"), config.get("llm_defaults", {}).get(recipe), *entries)
    default = next((key for key in preferred if key in entries), None)
    if default is None:
        raise ValueError(f"No configured LiveKit backend model is available for the {recipe} recipe")
    models = {entry["model_id"]: key for key, entry in reversed(entries.items())}
    models[entries[default]["model_id"]] = default
    options = config.get("settings", {}).get(settings.backend.slot, {})

    def endpoint(model: str | None) -> ModelEndpoint:
        key = default if model is None else models.get(model, model)
        if key not in entries:
            raise LookupError(f"Unknown backend model {model!r}")
        chosen = load_config(recipe, catalog=catalog, choices={"llm": {"key": key, "settings": options.get(key, {})}})
        params = {**chosen.llm_options, "extra_body": chosen.llm_extra_body}
        return ModelEndpoint(
            chosen.llm_model,
            chosen.llm_base_url,
            os.environ["NVIDIA_API_KEY"] if chosen.slot_hosted("llm") else "local",
            params,
            entries[key].get("api", "chat-completions"),
        )

    prompts = load_prompts()
    instructions = prompts.text("Backend", settings.backend.prompt)
    if cafe:
        instructions = f"{instructions}\n\n{prompts.text('Channel', 'cafe')}"
    defaults = BackendTask(model=endpoint(None).model, instructions=instructions, tools=[])
    core = build_core(settings, endpoints=endpoint, defaults=defaults)
    service = ResponsesService(core.session, stateless_session=core.one_shot_session, backend=core)
    return LocalResponsesClient(service, close_seconds=core.close_seconds, close_core=core.aclose, work_status=True)


def cafe_tools() -> list[dict]:
    """Return the configured café tool descriptors for the existing browser UI."""
    sources = tool_sources(core_settings(cafe=True).backend.tools)
    return [tool for source in sources() for tool in source.tools()]
