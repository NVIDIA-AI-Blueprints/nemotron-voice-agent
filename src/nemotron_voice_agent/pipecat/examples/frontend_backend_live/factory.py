# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The composition root of live sessions: the hooks that the registry's ``live:`` block names for this example."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache, wraps
from typing import TYPE_CHECKING, Any

import nemotron_voice_agent.pipecat.runtime.examples_registry as examples_registry
from nemotron_voice_agent.core.delegation.api.local import LocalResponsesClient
from nemotron_voice_agent.core.delegation.api.service import ResponsesService
from nemotron_voice_agent.core.delegation.app import (
    DelegationCore,
    build_core,
    configured_conversation_model,
    describe_backend_models,
    tool_sources,
)
from nemotron_voice_agent.core.delegation.backend.port import EndpointLookup
from nemotron_voice_agent.core.delegation.config import CoreSettings
from nemotron_voice_agent.core.delegation.im.input import BackendTask
from nemotron_voice_agent.core.delegation.items import message_text
from nemotron_voice_agent.core.delegation.tables import pick
from nemotron_voice_agent.core.delegation_contract import ModelEndpoint as CoreEndpoint
from nemotron_voice_agent.core.fbl_prompts import (
    Prompts,
    catalog_hint,
    load_prompts,
)
from nemotron_voice_agent.core.live.ports import SessionParts
from nemotron_voice_agent.core.live.protocol import ProtocolError, SessionConfig
from nemotron_voice_agent.core.live.server_delegation.responses_client import require_conversation_model
from nemotron_voice_agent.core.strict_settings import ConfigurationError
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.contract import ServiceStarting
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.config_manager.schema import (
    ExampleConfig,
    ModelEndpoint,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.models.endpoints import ExampleCatalog

# Imported for its setup: it loads .env and, with ENABLE_TRACING on, starts OpenTelemetry.
from nemotron_voice_agent.pipecat.runtime import tracing  # noqa: F401
from nemotron_voice_agent.pipecat.runtime.utils import resolve_prompt_catalog_path

if TYPE_CHECKING:
    from nemotron_voice_agent.core.live.ports import MediaConnection
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.contract import (
        AdapterSettings,
        FrontendAdapterClass,
        ServiceReadiness,
    )

EXAMPLE_KEY = "frontend-backend-live"

# Reentrant: the core's build reads the root's state.
_BUILDING = threading.RLock()


def once[T](build: Callable[[], T]) -> Callable[[], T]:
    """Return ``build`` run once: later calls get its result, and concurrent first calls wait for the one build.

    A build that raises is not kept, so the next call runs it again; ``cache_clear`` starts over.
    """
    cached = cache(build)

    @wraps(build)
    def built() -> T:
        with _BUILDING:
            return cached()

    built.cache_clear = cached.cache_clear
    return built


@dataclass(frozen=True)
class Root:
    """What the root reads once: the example's settings, the core's, the adapter's class and settings, the catalog."""

    config: ExampleConfig
    core: CoreSettings
    adapter: FrontendAdapterClass
    settings: AdapterSettings
    readiness: ServiceReadiness
    catalog: ExampleCatalog
    prompts: Prompts


def example_config() -> ExampleConfig:
    """Return the example's settings: the validated ``config`` block of its ``examples_registry.yaml`` entry."""
    return ExampleConfig.model_validate(examples_registry.example_config(EXAMPLE_KEY))


def example_prompts() -> Prompts:
    """Load the catalog selected for this example by the registry and environment."""
    example = examples_registry.find(EXAMPLE_KEY, ignore_lock=True)
    return load_prompts(resolve_prompt_catalog_path(examples_registry.example_prompt_source(example)))


def core_settings(data: Mapping[str, Any], prompts: Prompts | None = None) -> CoreSettings:
    """Return the core's settings from ``data``, with the core's texts from the example's prompt file."""
    prompts = prompts if prompts is not None else example_prompts()
    try:
        return CoreSettings.parse(data, prompts.core)
    except ValueError as error:
        hint = catalog_hint(prompts.path)
        if not hint:
            raise
        error_type = ConfigurationError if isinstance(error, ConfigurationError) else ValueError
        raise error_type(f"{error}{hint}") from None


def ui_bot_core(config: ExampleConfig) -> CoreSettings:
    """Return the UI bot's core settings: the core's, with ``ui_bot.core`` merged over them."""
    return core_settings(config.ui_bot_core)


def ui_backend_tools() -> list[dict]:
    """List the browser bot's configured business tool schemas."""
    sources = tool_sources(ui_bot_core(example_config()).backend.tools)
    tools: dict[str, dict] = {}
    for source in sources():
        for tool in source.tools():
            tools.setdefault(tool["name"], tool)
    return list(tools.values())


def frontend_adapters() -> Mapping[str, FrontendAdapterClass]:
    """Return the frontend adapters a deployment chooses by name (``adapter/registry.py``)."""
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.registry import FRONTEND_ADAPTERS

    return FRONTEND_ADAPTERS


def webrtc_peer(ice_servers: list[dict]) -> MediaConnection:
    """Return a WebRTC session's peer connection on the ICE servers the gateway hands over."""
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.connection import LivePeer

    return LivePeer.from_ice_servers(ice_servers)


def adapter_block(config: ExampleConfig) -> Mapping[str, Any]:
    """Return the block the chosen frontend adapter reads: ``frontend.<adapter>``."""
    return config.frontend.block


def with_display_label(block: Mapping[str, Any], core: CoreSettings) -> dict[str, Any]:
    """Return ``block`` with the core's display label and app-output deadline, so each is written once."""
    delegation = core.delegation
    return {
        **block,
        "display_label": delegation.display_label,
        "client_tool_timeout_seconds": delegation.client_tool_timeout_seconds,
    }


@once
def root() -> Root:
    """Read the settings and the catalog and settle the frontend adapter, once; it blocks, so callers use a thread."""
    config = example_config()
    prompts = example_prompts()
    core = core_settings(config.core, prompts)
    catalog = ExampleCatalog.read()
    adapter = pick(frontend_adapters(), config.frontend.adapter, "frontend adapter")
    block = with_display_label(adapter_block(config), core)
    settings = adapter.Settings.parse(block, pick=pick, message_text=message_text, prompts=prompts)
    return Root(config, core, adapter, settings, adapter.readiness(settings, catalog), catalog, prompts)


def core_endpoint(endpoint: ModelEndpoint) -> CoreEndpoint:
    """Return a resolved endpoint as the delegation core takes it, without the frontend's own fields."""
    return CoreEndpoint(
        endpoint.model,
        endpoint.base_url,
        endpoint.api_key,
        dict(endpoint.extra_params),
        endpoint.api,
    )


def endpoint_lookup(catalog: ExampleCatalog, slot: str, overrides: dict | None = None) -> EndpointLookup:
    """Return the core's ``EndpointLookup`` for a backend slot.

    ``None`` or the slot's model gives the slot's endpoint with ``overrides``; another model gives the catalog entry
    that serves it, and an unlisted one raises ``LookupError``, which the backend reports.
    """
    default = catalog.model(slot, overrides)

    def endpoints(model: str | None) -> CoreEndpoint:
        return core_endpoint(default if model in (None, default.model) else catalog.named(slot, model))

    return endpoints


def backend_defaults(core: CoreSettings, endpoints: EndpointLookup, instructions: Callable[[str], str]) -> BackendTask:
    """Return what a request leaves out: the default model of ``backend.slot`` and the ``backend.prompt`` text."""
    return BackendTask(model=endpoints(None).model, instructions=instructions(core.backend.prompt), tools=[])


def ui_bot_instructions(prompts: Prompts, channel: str) -> Callable[[str], str]:
    """Return the UI bot's backend instructions: the backend prompt ``name``, then the channel context."""
    return lambda name: f"{prompts.text('Backend', name)}\n\n{channel}"


def core_client(core: DelegationCore) -> LocalResponsesClient:
    """Return the in-process client with the Core's close budget and shutdown callback."""
    service = ResponsesService(
        core.session,
        stateless_session=core.one_shot_session,
        backend=core,
        stateless_backend=core.stateless_backend,
    )
    return LocalResponsesClient(service, close_seconds=core.close_seconds, close_core=core.aclose, work_status=True)


@once
def delegation_core() -> DelegationCore:
    """Build the process's one delegation core on first use, from the core's settings; it blocks."""
    state = root()
    endpoints = endpoint_lookup(state.catalog, state.core.backend.slot)
    defaults = backend_defaults(state.core, endpoints, lambda name: state.prompts.text("Backend", name))
    return build_core(state.core, endpoints=endpoints, defaults=defaults)


@once
def responses_client() -> LocalResponsesClient:
    """Return the client of the process's one delegation core; it blocks while the core is built."""
    return core_client(delegation_core())


@once
def conversation_model() -> str | None:
    """Validate the configured backend's fixed model once before reporting or serving it."""
    return configured_conversation_model(root().core.backend)


async def create_frontend_adapter(
    config: SessionConfig, transport: str, ice_servers: list[dict] | None
) -> SessionParts:
    """Build one session's parts once its services are ready: its frontend adapter and WebRTC peer (``live.factory``).

    A service still starting raises ``ProtocolError`` with code ``server_error``, so the client can try again.
    """

    def session_root() -> Root:
        state = root()
        if config.delegation.responses is not None:
            require_conversation_model(config.delegation.responses, conversation_model())
        return state

    state = await asyncio.to_thread(session_root)
    try:
        await state.readiness.ensure_ready()
    except ServiceStarting as exc:
        raise ProtocolError(f"{exc}. Try again in a moment.", "server_error") from exc
    prompts = await asyncio.to_thread(example_prompts)
    connection = None if ice_servers is None else webrtc_peer(ice_servers)
    try:
        adapter = await asyncio.to_thread(
            state.adapter.from_config, config, transport, connection, state.settings, state.catalog, prompts
        )
    except BaseException:
        if connection is not None:
            await connection.close_after_drain()
        raise
    return SessionParts(frontend=adapter, connection=connection)


async def core() -> LocalResponsesClient:
    """Return the client of the one delegation core, built on first use off the event loop (``live.core``)."""
    return await asyncio.to_thread(responses_client)


async def describe() -> dict:
    """Describe the example as plain JSON, with no credentials (``live.describe``)."""
    return await asyncio.to_thread(_describe)


def _describe() -> dict:
    """Return the adapter's half, the core's half and the backend's models."""
    conversation_model()
    state, built = root(), delegation_core()
    backend = state.core.backend
    default = endpoint_lookup(state.catalog, backend.slot)(None)
    frontend = state.adapter.describe(state.settings, state.catalog)
    direct_models = list(dict.fromkeys([default.model, *state.catalog.models(backend.slot)]))
    direct = (
        {"direct_model": default.model} if built.fixed_model else {"model": default.model, "base_url": default.base_url}
    )
    return {
        **frontend,
        "warnings": list(frontend.get("warnings", [])),
        **describe_backend_models(direct_models, built.fixed_model),
        "backend": {
            **built.describe(),
            "slot": backend.slot,
            **direct,
            "prompt": backend.prompt,
        },
    }
