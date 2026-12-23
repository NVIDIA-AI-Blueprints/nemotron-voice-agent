# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Café scenario registration for native LiveKit rooms."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from nemotron_voice_agent.core.fbl_prompts import load_prompts
from nemotron_voice_agent.livekit.examples.generic_assistant.scenarios import Scenario

from .backend import cafe_tools, create_core, example_config, frontend_settings

if TYPE_CHECKING:
    from livekit.agents import JobContext

    from nemotron_voice_agent.core.fbl_prompts import Prompts
    from nemotron_voice_agent.livekit.examples.generic_assistant.config import AgentConfig

    from .frontend import Frontend


def cafe_scenario() -> Scenario:
    """Return the prompt and tools for the registered delegated room scenario."""
    prompts = load_prompts()
    default = example_config().get("llm_defaults", {}).get("server")
    return Scenario(
        id="cafe",
        name="Bluebird Cafe",
        description="Menu, cart, and checkout with a separate delegation backend.",
        instructions=prompts.entries["cafe"]["content"].strip(),
        greeting="",
        greeting_text=prompts.lines.greeting,
        examples=("What's on the menu?", "Add a medium cold brew."),
        make_tools=list,
        prepare_frontend=partial(_prepare_frontend, prompts=prompts),
        delegated_tools=cafe_tools,
        llm_defaults={"server": default} if default else {},
    )


async def _prepare_frontend(
    ctx: JobContext,
    config: AgentConfig,
    *,
    instructions: str,
    prompts: Prompts,
    voice: str | None,
    emit: Callable[..., object],
) -> Frontend:
    from nemotron_voice_agent.core.live.server_delegation import ServerDelegation

    from .frontend import Frontend

    client = create_core(config.recipe, cafe=True)
    delegation = ServerDelegation(client)
    frontend: Frontend | None = None

    async def close_room(_reason: str) -> None:
        try:
            if frontend is not None:
                await frontend.aclose()
        finally:
            try:
                await delegation.close()
            finally:
                await client.aclose()

    def display(_event, item: dict) -> None:
        emit("display", content=item["output"])

    ctx.add_shutdown_callback(close_room)
    await delegation.open(None)
    frontend = Frontend(
        config,
        delegation,
        instructions=f"{instructions}\n\n{prompts.text('Channel', 'cafe')}",
        preset_routing=prompts.preset_routing("cafe"),
        prompts=prompts,
        voice=voice,
        display=display,
        **frontend_settings(cafe=True),
    )
    return frontend
