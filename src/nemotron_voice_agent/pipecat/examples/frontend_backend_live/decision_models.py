# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve optional decision services for the Pipecat frontend's deployment."""

import asyncio

from nemotron_voice_agent.core.fbl_decision_models import (
    DecisionModelEndpoints,
    DecisionModelsConfig,
    ready_decision_models,
)
from nemotron_voice_agent.pipecat.runtime.utils import self_hosted_services


async def frontend_decision_models(config: DecisionModelsConfig, recipe: str | None) -> DecisionModelEndpoints:
    """Resolve enabled decision services from the frontend's selected local recipe."""
    services = config.services()
    if recipe is None or not services:
        return DecisionModelEndpoints()

    catalog = await asyncio.to_thread(self_hosted_services, recipe, services)
    return await ready_decision_models(config, catalog)
