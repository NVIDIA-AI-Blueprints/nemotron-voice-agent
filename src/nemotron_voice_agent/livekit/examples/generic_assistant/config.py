# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic Assistant service selection and its configuration CLI."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nemotron_voice_agent.core.catalog import RECIPES, load_catalog
from nemotron_voice_agent.core.registry import framework_section
from nemotron_voice_agent.core.settings import load_settings_profiles
from nemotron_voice_agent.livekit.shared.config import AgentConfig, available_services, resolve_entry, settings_schema
from nemotron_voice_agent.livekit.shared.config import load_config as resolve_config

REGISTRY_EXAMPLE = "generic-assistant"
SOURCES = {"cloud": "cloud-nim", "server": "self-hosted", "single-gpu": "self-hosted"}


def registry_services(path: Path | None = None) -> dict[str, list[str]]:
    """Return the services that the registry's `livekit` section offers for this example, per slot, in UI order."""
    services = framework_section("livekit", path)["examples"][REGISTRY_EXAMPLE]["services"]
    return {slot: list(keys) for slot, keys in services.items()}


REGISTRY_SERVICES = registry_services()
DEFAULT_SERVICES = {slot: keys[0] for slot, keys in REGISTRY_SERVICES.items()}


def offered_services(
    catalog: Mapping[str, Any], recipe: str, env: Mapping[str, str] | None = None
) -> dict[str, list[str]]:
    """Return the registry's services that the recipe can serve, per slot. The configured default comes first."""
    env = os.environ if env is None else env
    available = available_services(catalog, recipe)
    offered = {}
    for slot, keys in REGISTRY_SERVICES.items():
        default = env.get(f"{slot.upper()}_SERVICE") or DEFAULT_SERVICES[slot]
        listed = [key for key in keys if key in available[slot]]
        offered[slot] = [default, *(key for key in listed if key != default)] if default in available[slot] else listed
    return offered


def load_config(
    recipe: str | None = None,
    env: Mapping[str, str] | None = None,
    catalog: Mapping[str, Any] | None = None,
    choices: Mapping[str, Mapping[str, Any]] | None = None,
    profiles: Mapping[str, dict] | None = None,
    *,
    llm_defaults: Mapping[str, str] | None = None,
) -> AgentConfig:
    """Resolve a session using the Generic Assistant service defaults."""
    return resolve_config(
        recipe, env, catalog, choices, profiles, services=REGISTRY_SERVICES, llm_defaults=llm_defaults
    )


def service_options(
    recipe: str,
    catalog: Mapping[str, Any] | None = None,
    profiles: Mapping[str, dict] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return the services that the UI offers for the recipe, per slot, with their editable settings.

    The first entry of each slot is the default. Entries carry the fields that the Services tab shows, and `source`
    is `cloud-nim` or `self-hosted`, the values that the Pipecat UI uses.
    """
    catalog = load_catalog() if catalog is None else catalog
    profiles = load_settings_profiles() if profiles is None else profiles
    shown = ("base_url", "model_id", "server", "model", "voice_id", "function_id", "language_code", "health_path")
    options: dict[str, list[dict[str, Any]]] = {}
    for slot, keys in offered_services(catalog, recipe, env).items():
        options[slot] = []
        for index, key in enumerate(keys):
            entry = resolve_entry(catalog, recipe, slot, key)
            options[slot].append(
                {
                    "id": key,
                    "name": entry["name"],
                    "source": SOURCES[recipe],
                    "default": index == 0,
                    **{name: entry[name] for name in shown if entry.get(name)},
                    "settings": settings_schema(slot, entry, profiles),
                }
            )
    return options


def main(argv: list[str] | None = None) -> int:
    """List the services that each recipe offers, marking the defaults: `python -m ...config [recipe]`."""
    import sys

    args = sys.argv[1:] if argv is None else argv
    recipes = args or list(RECIPES)
    catalog = load_catalog()
    for recipe in recipes:
        try:
            services = available_services(catalog, recipe)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        print(recipe)
        for slot, keys in services.items():
            listed = ", ".join(f"{key} (default)" if key == DEFAULT_SERVICES[slot] else key for key in keys)
            print(f"  {slot.upper()}_SERVICE: {listed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
