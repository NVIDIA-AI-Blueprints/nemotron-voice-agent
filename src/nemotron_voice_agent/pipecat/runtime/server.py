# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastAPI server: serves the client UI and handles WebRTC/WebSocket signaling.

Routes:
  POST      /api/session-config - Validate a session config, return an encrypted session ticket
  POST      /api/offer       - WebRTC SDP offer
  PATCH     /api/offer       - WebRTC ICE candidate trickle
  WebSocket /api/ws          - WebSocket transport (RTVI / Pipecat)
  WebSocket /v1/realtime     - OpenAI Realtime–shaped JSON (session + pipeline handoff)
  GET       /api/deployment  - Active example metadata
  GET       /api/prompts     - Prompt catalog
  GET       /api/prompt-layout - Optional prompt groups for the active example
  GET       /api/services    - Service catalog (LLM, TTS, ASR)
  GET       /api/tts-config  - TTS voices & languages (optional ASR params for ASR∩TTS intersection)
  GET       /                - Built client UI (from clients/pipecat/dist/)

Pipeline / example selection lives in ``examples_registry.yaml`` (the
``selection`` and ``transports`` fields). To change which examples or
transports the UI exposes, edit the YAML. ``EXAMPLE_SELECTION`` and
``TRANSPORT_SELECTION`` env vars exist as compose-profile pinning hooks
(used by ``docker-compose.yml``) but are intentionally not surfaced in
``.env.example`` or host-native run instructions — day-to-day deployments
should configure them via YAML or compose profile.

Run:
  uv run nva-pipecat                                              # use selection/transports from YAML
  PIPELINE_TLS=false uv run nva-pipecat                           # plain HTTP
  uv run nva-pipecat --tls-cert c --tls-key k                     # custom TLS cert/key
  uv run nva-pipecat --prompt-file benchmarking_tools/scaling-perf/perf_prompts.yaml
"""

from dotenv import load_dotenv

from nemotron_voice_agent.core.catalog import NVCF_LLM_BASE_URL
from nemotron_voice_agent.core.paths import REPO_ROOT
from nemotron_voice_agent.core.service_status import ServiceStatus, probe_http, probe_tcp
from nemotron_voice_agent.pipecat.runtime.utils import parse_env_bool, parse_env_int

load_dotenv(override=False)

import argparse
import asyncio
import contextlib
import inspect
import os
import secrets
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import uvicorn
from fastapi import APIRouter, BackgroundTasks, FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger
from pipecat.runner.types import SmallWebRTCRunnerArguments
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)

import nemotron_voice_agent.pipecat.runtime.config_store as config_store
import nemotron_voice_agent.pipecat.runtime.examples_registry as examples_registry
import nemotron_voice_agent.pipecat.runtime.session_ticket as session_ticket
from nemotron_voice_agent.pipecat.runtime.service_readiness import ServiceNotReadyError
from nemotron_voice_agent.pipecat.runtime.utils import (
    _CONNECT_HEALTH_TIMEOUT_SECS,
    _SLOT_CONFIG_KEYS,
    SELF_HOSTED_SOURCE,
    _llm_health_url,
    _local_speech_ready_url,
    _run_blocking,
    build_services_api_response,
    default_prompt_key,
    filter_session_config,
    is_nvcf,
    is_streaming_llm_url,
    load_prompt_catalog,
    load_service_entry,
    load_service_entry_by_id,
    load_tools_catalog,
    resolve_prompt,
    resolve_tools_available,
    service_recipe,
    set_active_services,
    set_listed_services,
    set_service_context,
)
from nemotron_voice_agent.pipecat.runtime.webcam_frame_store import webcam_client_config
from nemotron_voice_agent.pipecat.runtime.worker_balance import (
    BalanceMiddleware,
    balancing_enabled,
    start_balancer,
)
from nemotron_voice_agent.pipecat.shared.pipeline_utils import (
    PIPELINE_AUDIO_IN_SAMPLE_RATE,
    PIPELINE_AUDIO_OUT_SAMPLE_RATE,
)
from nemotron_voice_agent.pipecat.shared.prewarm import (
    build_session_languages,
    peek_cached_tts_config,
    prewarm_tts,
    warmup_tts_synthesis,
)
from nemotron_voice_agent.pipecat.shared.speaker import speaker_diarization_requested
from nemotron_voice_agent.pipecat.shared.subagents import load_subagent_registry

CLIENT_DIST = REPO_ROOT / "clients" / "pipecat" / "dist"
_DEFAULT_EXECUTOR_THREADS = 512
_CONNECT_PREWARM_TIMEOUT_SECS = parse_env_int("CONNECT_PREWARM_TIMEOUT_SECS", 45)
_STATUS_PROBE_TIMEOUT_SECS = 2
_seen_service_targets: set[str] = set()
_failed_service_targets: set[str] = set()
_TURN_LISTEN_PORT = 3478
# Each LLM slot: the session field that holds its base URL, and its name in readiness messages.
_LLM_SLOTS = {"llm": ("base_url", "LLM"), "thinker-llm": ("thinker_base_url", "Thinker LLM")}
_INDEX_NO_CACHE_HEADERS = {"Cache-Control": "no-store"}


_TRANSPORT_OPTIONS: tuple[dict[str, str], ...] = (
    {"id": "webrtc", "label": "WebRTC"},
    {"id": "websocket", "label": "WebSocket"},
)


@dataclass(frozen=True)
class WorkerAppConfig:
    """App-factory config reconstructed from server CLI args."""

    host: str = "localhost"
    prompt_file: str = ""
    realtime_only: bool = False

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "WorkerAppConfig":
        """Build a config from an already-parsed argparse namespace."""
        return cls(host=args.host, prompt_file=args.prompt_file, realtime_only=getattr(args, "realtime_only", False))

    @classmethod
    def from_argv(cls, argv: list[str]) -> "WorkerAppConfig":
        """Build a config by parsing a raw argv list (used by worker subprocesses)."""
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--host", type=str, default="localhost")
        parser.add_argument("--prompt-file", type=str, default="")
        parser.add_argument("--realtime-only", action="store_true")
        args, _ = parser.parse_known_args(argv)
        return cls.from_args(args)


def _parse_min_int(value: str, minimum: int = 1) -> int:
    """Parse an integer CLI argument and enforce a minimum value."""
    parsed = int(value)
    if parsed < minimum:
        raise argparse.ArgumentTypeError(f"must be >= {minimum}")
    return parsed


def _run_single_worker(args: argparse.Namespace, app: FastAPI, ssl_kwargs: dict) -> None:
    """Run uvicorn with a pre-built app instance."""
    uvicorn.run(app, host=args.host, port=args.port, workers=1, ws_per_message_deflate=False, **ssl_kwargs)


def _run_multi_worker(args: argparse.Namespace, workers: int, ssl_kwargs: dict) -> None:
    """Run uvicorn in multi-worker mode via the importable app factory."""
    session_ticket.share_secret_with_workers()
    uvicorn.run(
        "nemotron_voice_agent.pipecat.runtime.server:app_factory",
        host=args.host,
        port=args.port,
        workers=workers,
        factory=True,
        loop="asyncio" if balancing_enabled(workers) else "auto",
        ws_per_message_deflate=False,
        **ssl_kwargs,
    )


def _served_capabilities(capabilities: list[str] | None, slots: list[str] | tuple[str, ...] | None = None) -> list[str]:
    """Return an example's capabilities whose required slots are available."""
    slot_set = set(slots or ())
    return [
        capability
        for capability in capabilities or []
        if capability not in _SLOT_GATED_CAPABILITIES
        or any(slot in slot_set for slot in _SLOT_GATED_CAPABILITIES[capability])
    ]


def _deployment_response(active: dict, options: list[dict]) -> dict:
    """Build the metadata payload consumed by the client selector page.

    Visibility (examples, transports) is driven entirely by the YAML
    registry plus its environment overrides, so this function just packages
    what the registry has already resolved.
    """
    active_deployment = dict(active)
    active_deployment.setdefault("slots", [])
    active_deployment["capabilities"] = _served_capabilities(
        active_deployment.get("capabilities"), active_deployment.get("slots")
    )
    options = [
        {**option, "capabilities": _served_capabilities(option["capabilities"], option.get("slots"))}
        if "capabilities" in option
        else option
        for option in options
    ]
    transports = set(examples_registry.visible_transports())
    return {
        "active": active_deployment,
        "selectable": not examples_registry.is_locked(),
        "options": options,
        "transports": [option for option in _TRANSPORT_OPTIONS if option["id"] in transports],
        "audio": {
            "input_sample_rate": PIPELINE_AUDIO_IN_SAMPLE_RATE,
            "output_sample_rate": PIPELINE_AUDIO_OUT_SAMPLE_RATE,
        },
    }


# Session config keys that need an example capability. The session allowlist is
# shared across examples, so enforce per example features here.
_CAPABILITY_CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "speaker_labels": ("asr_speaker_diarization",),
    "audio_turns": (
        "audio_turn_detection",
        "audio_turn_fallback_secs",
        "audio_turn_threshold",
    ),
}

_SLOT_GATED_CAPABILITIES: dict[str, tuple[str, ...]] = {
    "audio_turns": ("audio-decisions",),
}


def _asr_supports_diarization(config: dict) -> bool:
    entry = (
        load_service_entry_by_id("asr", str(config["asr_id"]))
        if config.get("asr_id")
        else load_service_entry("asr", "")
    )
    return entry.get("speaker_diarization_supported") is True


def _speaker_prompt_requires_fallback(prompt: object, config: dict, *, speaker_labels: bool) -> bool:
    """Check whether the prompt's speaker requirement exceeds the session's ASR settings."""
    return (
        isinstance(prompt, dict)
        and prompt.get("multi_speaker_support") is True
        and (not speaker_diarization_requested(config) or not speaker_labels or not _asr_supports_diarization(config))
    )


def _speaker_prompt_fallback_key(example_key: str, catalog: dict, *, realtime: bool) -> str | None:
    """Prefer a usable Realtime default when a speaker-dependent preset cannot run."""
    if realtime:
        key = examples_registry.prompt_default_key(example_key, realtime=True)
        prompt = catalog.get(key or "")
        if isinstance(prompt, dict) and "content" in prompt and prompt.get("multi_speaker_support") is not True:
            return key
    return examples_registry.prompt_default_key(example_key)


def _sanitize_session_config(data: dict, fallback_example_key: str = "", *, realtime: bool = False) -> dict:
    """Bind the catalog for the requested pipeline_mode and drop unknown slot keys."""
    if not isinstance(data, dict):
        raise ValueError("session config must be a JSON object")
    example = _bind_example_context_by_key(str(data.get("pipeline_mode", "")) or fallback_example_key)
    config = dict(data)
    if realtime:
        config["pipeline_mode"] = example["key"]
    if config.get("prompt_key") in ("", None) and not config.get("prompt_content"):
        prompt_key = examples_registry.prompt_default_key(example["key"], realtime=realtime)
        if prompt_key:
            config["prompt_key"] = prompt_key
    capabilities = set(_served_capabilities(example.get("capabilities"), list(example.get("services", ()))))
    for capability, keys in _CAPABILITY_CONFIG_KEYS.items():
        if capability not in capabilities:
            for key in keys:
                config.pop(key, None)
    if "session_languages" in capabilities and not config.get("asr_language_code"):
        config["asr_language_code"] = examples_registry.default_session_language(example["key"])
    config = filter_session_config(config)
    if not example["ui_prompt_layout"]:
        config.pop("prompt_overrides", None)
    elif "prompt_overrides" in config:
        overrides = config["prompt_overrides"]
        if not isinstance(overrides, dict) or not all(
            isinstance(key, str) and isinstance(value, str) and value.strip() for key, value in overrides.items()
        ):
            raise ValueError("prompt_overrides must map prompt keys to non-empty text")
    catalog = load_prompt_catalog(examples_registry.example_prompt_source(example))
    prompt = catalog.get(config.get("prompt_key", ""), {})
    if _speaker_prompt_requires_fallback(prompt, config, speaker_labels="speaker_labels" in capabilities):
        fallback_key = _speaker_prompt_fallback_key(example["key"], catalog, realtime=realtime)
        if fallback_key:
            config["prompt_key"] = fallback_key
        config.pop("prompt_content", None)
    return config


def _example_with_module_file(example_key: str = "") -> tuple[dict, Path]:
    """Return ``(registry_entry, module_file)`` for a registry example key."""
    selected = examples_registry.find(example_key)
    return selected, examples_registry.example_module_file(selected)


def _bind_example_context_by_key(example_key: str = "") -> dict:
    """Bind one example's catalog services to the current request without mutating globals."""
    example = examples_registry.find(example_key)
    set_service_context(example)
    return example


def _ui_prompt_layout(example: dict, llm_id: str) -> list[dict]:
    if spec := example["ui_prompt_layout"]:
        layout = examples_registry.resolve_hook(spec, "ui_prompt_layout")
        return layout(llm_id=llm_id)
    return []


def _activate_example_catalog_by_key(example_key: str = "") -> dict:
    """Activate one example's catalog services process-wide for startup defaults."""
    example = examples_registry.find(example_key)
    set_active_services(example)
    return example


def _session_from_ticket(ticket: str) -> tuple[str, dict]:
    """Redeem a session ticket into ``(session_id, config)`` and bind its example's catalog to this request."""
    redeemed = session_ticket.redeem(ticket)
    _bind_example_context_by_key(str(redeemed.config.get("pipeline_mode", "")))
    return f"{redeemed.session_id}-{secrets.token_hex(3)}", redeemed.config


def _resolve_config(fallback_example_key: str = "", **query_params: str) -> dict:
    """Sanitize and hydrate the query params of a connection that carries no ticket."""
    query_config = {k: v for k, v in query_params.items() if v}
    return _sanitize_session_config(query_config, fallback_example_key=fallback_example_key)


def _get_default_tts_selection() -> tuple[str, str, str, str]:
    """Return default TTS ``(server, voice_id, function_id, model)`` from the catalog."""
    default_tts = load_service_entry("tts", "")
    return (
        default_tts.get("server", "grpc.nvcf.nvidia.com:443"),
        default_tts.get("voice_id", ""),
        default_tts.get("function_id", ""),
        default_tts.get("model", ""),
    )


def _resolve_tts_selection(
    server: str = "",
    voice_id: str = "",
    function_id: str = "",
    model: str = "",
) -> tuple[str, str, str, str]:
    """Bind server + metadata as one selection.

    When ``server`` is omitted, fall back to the catalog default for server,
    voice, function_id, and model together. When ``server`` is explicit, keep
    empty function_id/model (do not borrow Magpie defaults for another NIM).
    """
    default_server, default_voice, default_function_id, default_model = _get_default_tts_selection()
    if server:
        return server, voice_id or default_voice, function_id, model
    return (
        default_server,
        voice_id or default_voice,
        function_id or default_function_id,
        model or default_model,
    )


def _get_default_asr_selection() -> str:
    default_asr = load_service_entry("asr", "")
    return default_asr.get("server", "grpc.nvcf.nvidia.com:443")


def _get_default_asr_catalog() -> tuple[str, str, str]:
    default_asr = load_service_entry("asr", "")
    return (
        default_asr.get("server", "grpc.nvcf.nvidia.com:443"),
        default_asr.get("model", ""),
        default_asr.get("function_id", ""),
    )


def _get_default_llm_base_url(slot: str = "llm") -> str:
    """Return the base URL of the default catalog entry of an LLM slot (``llm``, ``thinker-llm``)."""
    return load_service_entry(slot, "").get("base_url", NVCF_LLM_BASE_URL)


def _build_ice_servers(request: Request) -> list[dict]:
    """Build ICE server config for the WebRTC client.

    Coturn (compose `turn` profile) runs with long-term credentials matching
    TURN_USERNAME / TURN_PASSWORD. Set TURN_URL when TURN is hosted separately;
    otherwise derive the host from the request for same-host deployments.
    """
    username = os.environ.get("TURN_USERNAME", "").strip()
    password = os.environ.get("TURN_PASSWORD", "").strip()
    if not username or not password:
        return []

    turn_url = (os.environ.get("TURN_URL") or os.environ.get("TURN_SERVER_URL") or "").strip()
    if turn_url:
        base = turn_url.split("?", 1)[0].rstrip("/")
        if not base.startswith(("turn:", "turns:")):
            base = f"turn:{base}"
    else:
        host = request.headers.get("x-forwarded-host", request.url.hostname or "")
        host = host.split(",")[0].strip().split(":")[0]
        if not host or host in ("localhost", "127.0.0.1", "::1"):
            return []
        base = f"turn:{host}:{_TURN_LISTEN_PORT}"

    return [
        {
            "urls": [f"{base}?transport=udp", f"{base}?transport=tcp"],
            "username": username,
            "credential": password,
        }
    ]


def _should_skip_tts_prewarm(example: dict) -> bool:
    """Skip TTS warm-up for examples without a ``tts`` slot."""
    return "tts" not in example["services"]


def _check_service_port(label: str, server: str) -> None:
    _raise_unless_ready(label, server, _remembered_status(server, probe_tcp(server, _CONNECT_HEALTH_TIMEOUT_SECS)))


def _service_starting_message(label: str) -> str:
    return f"Selected {label} service is still starting. Wait for it to become ready, then try again."


def _remembered_status(target: str, status: ServiceStatus) -> ServiceStatus:
    """Turn a probe result into the UI status: a service that vanishes after being seen is ``error`` until ready."""
    if status == "offline":
        if target not in _seen_service_targets:
            return "offline"
        _failed_service_targets.add(target)
        return "error"
    _seen_service_targets.add(target)
    if status == "ready":
        _failed_service_targets.discard(target)
        return "ready"
    return "error" if target in _failed_service_targets else "starting"


def _raise_unless_ready(label: str, target: str, status: ServiceStatus) -> None:
    if status == "starting":
        raise ServiceNotReadyError(label, "starting", _service_starting_message(label))
    if status != "ready":
        raise ServiceNotReadyError(
            label,
            "unavailable",
            f"Selected {label} service is not running at {target}. "
            f"Start it, or pick another {label} in the Services tab.",
        )


def _check_http_health(label: str, target: str, health_url: str, expects_ready_json: bool = False) -> None:
    status = _remembered_status(health_url, probe_http(health_url, expects_ready_json, _CONNECT_HEALTH_TIMEOUT_SECS))
    if status != "ready":
        logger.warning(f"{label} health check for {target} via {health_url}: {status}")
    _raise_unless_ready(label, target, status)


def _status_probe(slot: str, entry: dict) -> tuple[str, bool] | None:
    """Return ``(target, expects_ready_json)`` for a self-hosted entry; targets without a scheme use TCP."""
    if entry.get("source") != SELF_HOSTED_SOURCE:
        return None
    if base_url := entry.get("base_url"):
        health_url = _llm_health_url(str(base_url))
        return (health_url, False) if health_url else None
    if server := entry.get("server"):
        ready_url = _local_speech_ready_url(slot, str(server))
        return (ready_url, True) if ready_url else (str(server), False)
    return None


def _probe_status(address: str, expects_ready_json: bool) -> ServiceStatus:
    timeout = _STATUS_PROBE_TIMEOUT_SECS
    status = probe_http(address, expects_ready_json, timeout) if "://" in address else probe_tcp(address, timeout)
    return _remembered_status(address, status)


async def _with_service_status(catalog: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Add ``status`` to self-hosted entries and hide offline ones, unless a slot has nothing else to offer."""
    probes = {
        (slot, index): probe
        for slot, entries in catalog.items()
        for index, entry in enumerate(entries)
        if (probe := _status_probe(slot, entry))
    }
    targets = list(set(probes.values()))
    results = await asyncio.gather(*(_run_blocking(_probe_status, *target) for target in targets))
    statuses = dict(zip(targets, results, strict=True))
    result = {}
    for slot, entries in catalog.items():
        annotated = [
            {**entry, "status": statuses[probes[slot, index]]} if (slot, index) in probes else entry
            for index, entry in enumerate(entries)
        ]
        visible = [entry for entry in annotated if entry.get("status") != "offline"] or annotated
        result[slot] = [{**entry, "selected": index == 0} for index, entry in enumerate(visible)]
    return result


async def _run_http_readiness_check(
    label: str,
    target: str,
    health_url: str,
    expects_ready_json: bool = False,
) -> None:
    try:
        await _run_blocking(
            _check_http_health,
            label,
            target,
            health_url,
            expects_ready_json,
            timeout=_CONNECT_HEALTH_TIMEOUT_SECS + 1,
        )
    except TimeoutError as exc:
        raise ServiceNotReadyError(
            label,
            "timeout",
            f"Selected {label} service is still starting. "
            f"Health check timed out after {_CONNECT_HEALTH_TIMEOUT_SECS}s.",
        ) from exc


async def _ensure_llm_ready_for_connection(config: dict, example: dict) -> None:
    """Run a local readiness check of every LLM slot the example uses, at the base URL the session will use."""
    for slot, (base_url_field, label) in _LLM_SLOTS.items():
        if slot not in example["services"]:
            continue
        base_url = config.get(base_url_field, "") or _get_default_llm_base_url(slot)
        health_url = _llm_health_url(base_url)
        if health_url:
            await _run_http_readiness_check(label, base_url, health_url)


async def _ensure_asr_ready_for_connection(config: dict, example: dict) -> None:
    """Run an ASR readiness check before starting the session (examples with an ``asr`` slot)."""
    if "asr" not in example["services"]:
        return

    asr_server = config.get("asr_server", "") or _get_default_asr_selection()
    ready_url = _local_speech_ready_url("ASR", asr_server)
    if ready_url:
        await _run_http_readiness_check("ASR", asr_server, ready_url, expects_ready_json=True)
        return

    try:
        await _run_blocking(
            _check_service_port,
            "ASR",
            asr_server,
            timeout=_CONNECT_HEALTH_TIMEOUT_SECS + 1,
        )
    except TimeoutError as exc:
        raise ServiceNotReadyError(
            "ASR",
            "timeout",
            f"Selected ASR service is still starting. Health check timed out after {_CONNECT_HEALTH_TIMEOUT_SECS}s.",
        ) from exc


async def _ensure_tts_ready_for_connection(config: dict, example: dict) -> None:
    """Warm up TTS unless the selected pipeline handles it internally."""
    if _should_skip_tts_prewarm(example):
        return

    tts_server, voice_id, tts_function_id, tts_model = _resolve_tts_selection(
        config.get("tts_server", ""),
        config.get("tts_voice_id", ""),
        config.get("tts_function_id", ""),
        config.get("tts_model", ""),
    )

    ready_url = _local_speech_ready_url("TTS", tts_server)
    if ready_url:
        await _run_http_readiness_check("TTS", tts_server, ready_url, expects_ready_json=True)
        return

    if not is_nvcf(tts_server):
        try:
            await _run_blocking(
                _check_service_port,
                "TTS",
                tts_server,
                timeout=_CONNECT_HEALTH_TIMEOUT_SECS + 1,
            )
            return
        except TimeoutError as exc:
            raise ServiceNotReadyError(
                "TTS",
                "timeout",
                "Selected TTS service is still starting. "
                f"Health check timed out after {_CONNECT_HEALTH_TIMEOUT_SECS}s.",
            ) from exc

    try:
        is_ready = await _run_blocking(
            warmup_tts_synthesis,
            tts_server,
            voice_id,
            tts_function_id,
            tts_model,
            timeout=_CONNECT_PREWARM_TIMEOUT_SECS,
        )
    except TimeoutError as exc:
        raise ServiceNotReadyError(
            "TTS",
            "timeout",
            f"Selected TTS service is not available at {tts_server}; "
            f"health check timed out after {_CONNECT_PREWARM_TIMEOUT_SECS}s.",
        ) from exc

    if not is_ready:
        raise ServiceNotReadyError(
            "TTS",
            "unavailable",
            f"Selected TTS service is not available at {tts_server}. "
            "Check that the TTS service is running and healthy.",
        )


async def _select_unnamed_slots(config: dict, example: dict) -> None:
    """Fill ``config`` in place with the entries ``GET /api/services`` selects for the example's unnamed slots.

    A slot is unnamed when a Realtime ``session.nvidia`` does not take its id key.
    """
    from nemotron_voice_agent.pipecat.runtime.gateways.realtime.session import unnamed_slot_ids

    unnamed = unnamed_slot_ids(example["services"].keys() - set(example["optional_services"]))
    if unnamed:
        listed = await _with_service_status(build_services_api_response())
        selected = {id_field: entries[0]["id"] for slot, id_field in unnamed.items() if (entries := listed.get(slot))}
        config.update(filter_session_config(selected))


async def _select_optional_services(config: dict, example: dict) -> None:
    """Hydrate only ready optional built-ins, including when a UI selection has gone offline."""
    slots = example["optional_services"]
    if not slots:
        return
    audio = "audio_turns" in example["capabilities"] and config.get("audio_turn_detection") != "false"
    catalog = build_services_api_response()
    candidates = {}
    for slot in slots:
        if slot == "audio-decisions" and not audio:
            candidates[slot] = []
            continue
        field = slot.replace("-", "_")
        entry_id = config.get(f"{field}_id", "")
        if entry_id.startswith("custom-") or (not entry_id and config.get(f"{field}_url")):
            continue
        candidates[slot] = [entry for entry in catalog.get(slot, []) if entry_id in ("", entry["id"], entry["key"])]
    listed = await _with_service_status(candidates)
    defaults = {}
    for slot, entries in listed.items():
        ready = next((entry for entry in entries if entry.get("status") == "ready"), None)
        id_field = f"{slot.replace('-', '_')}_id"
        if not ready:
            for key in _SLOT_CONFIG_KEYS[slot]:
                config.pop(key, None)
        elif id_field not in config:
            defaults[id_field] = ready["id"]
    if defaults:
        for key, value in filter_session_config(defaults).items():
            config.setdefault(key, value)
    if audio and "audio-decisions" in slots:
        config["audio_turn_detection"] = "true" if config.get("audio_decisions_url") else "false"


async def _ensure_services_ready_for_connection(config: dict, example: dict) -> None:
    """Verify selected services before the UI starts a session."""
    await _ensure_llm_ready_for_connection(config, example)
    await _ensure_asr_ready_for_connection(config, example)
    await _ensure_tts_ready_for_connection(config, example)
    await _select_optional_services(config, example)


def _live_served() -> bool:
    """Return whether to serve the Live API (``/v1/live``).

    ``LIVE_ENABLED`` decides when set (``1``, ``true``, ``yes`` or ``on`` serve it). Otherwise it is served only with a
    ``LIVE_API_TOKEN``, since without one its routes are open to anyone who can reach the server.
    """
    explicit = os.getenv("LIVE_ENABLED", "").strip().lower()
    if explicit:
        return explicit in {"1", "true", "yes", "on"}
    return bool(os.getenv("LIVE_API_TOKEN", "").strip())


def _live_listing():
    """Return a reader of the services as ``GET /api/services`` lists them, which probes them at its first call only.

    The Live hooks share one; their root reads its catalog once per process, so later calls need no probe.
    """
    listed: dict | None = None

    async def listing() -> dict:
        nonlocal listed
        if listed is None:
            listed = await _with_service_status(build_services_api_response())
        return listed

    return listing


def _live_hook(example: dict, spec: str, what: str, listing):
    """Return the Live hook ``spec`` names, imported on its first call and called with ``example``'s services bound.

    The hook reads the catalog as ``GET /api/services`` lists it, so each slot's default is the one the UI selects.
    """

    async def hook(*args):
        set_service_context(example)
        set_listed_services(await listing())
        result = examples_registry.resolve_hook(spec, what)(*args)
        return await result if inspect.isawaitable(result) else result

    return hook


def _mount_live(app: FastAPI) -> None:
    """Mount the Live API's routes when the selected example's ``live:`` block names its hooks and they are served.

    Raises:
        ValueError: ``UVICORN_WORKERS`` is not a whole number of at least 1.
    """
    from nemotron_voice_agent.core.live.gateway import LiveSettings
    from nemotron_voice_agent.core.live.mount import mount_live

    example = examples_registry.live_example()
    if example is None or not _live_served():
        if example is not None:
            logger.info(
                "The Live routes under /v1/live are not served. Set LIVE_API_TOKEN to serve them, or LIVE_ENABLED=true "
                "to serve them without a token on a trusted network; when LIVE_ENABLED is set, it decides."
            )
        mount_live(app)
        return
    hooks, listing = example["live"], _live_listing()
    mount_live(
        app,
        factory=_live_hook(example, hooks["factory"], "live.factory", listing),
        core=_live_hook(example, hooks["core"], "live.core", listing),
        describe=_live_hook(example, hooks["describe"], "live.describe", listing),
        settings=LiveSettings.from_env(hooks["settings"]),
        ice_servers=_build_ice_servers,
    )


def _create_realtime_router(fallback_example_key: str) -> APIRouter:
    """Mount the same Realtime gateway in either Pipecat server mode."""
    router = APIRouter()

    @router.websocket("/v1/realtime")
    async def realtime_websocket_endpoint(websocket: WebSocket):
        """OpenAI Realtime–compatible session endpoint (no REST bootstrap).

        After ``session.update`` + the same readiness checks as ``/api/ws``,
        hands the socket to the selected example bot (``protocol=realtime``).
        A slot whose id key ``session.nvidia`` does not take gets the entry
        that ``GET /api/services`` selects, as the UI sends it, so the
        readiness checks and the bot use that entry.
        """
        from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError
        from nemotron_voice_agent.core.realtime.settings import REASONING_EVENTS_PARAM
        from nemotron_voice_agent.pipecat.runtime.gateways.realtime import handle_realtime_websocket
        from nemotron_voice_agent.pipecat.runtime.gateways.realtime.client_tools import CLIENT_TOOLS_CAPABILITY
        from nemotron_voice_agent.pipecat.runtime.gateways.realtime.session import REASONING_EVENTS_CAPABILITY

        def _sanitize_realtime_config(config: dict, *, fallback_example_key: str) -> dict:
            return _sanitize_session_config(config, fallback_example_key, realtime=True)

        async def _ensure_ready(config: dict) -> None:
            example = examples_registry.find(config.get("pipeline_mode", fallback_example_key))
            await _select_unnamed_slots(config, example)
            if config.get("reasoning_events") and (
                REASONING_EVENTS_CAPABILITY not in (example.get("capabilities") or ())
                or is_streaming_llm_url(config.get("base_url") or _get_default_llm_base_url())
            ):
                raise RealtimeProtocolError(
                    "This pipeline does not support Realtime reasoning summaries",
                    "invalid_session",
                    param=REASONING_EVENTS_PARAM,
                )
            if (config.get("client_tools") or "parallel_tool_calls" in config) and is_streaming_llm_url(
                config.get("base_url") or _get_default_llm_base_url()
            ):
                feature = "session.tools" if config.get("client_tools") else "session.parallel_tool_calls"
                raise RealtimeProtocolError(
                    f"{feature} requires an HTTP LLM endpoint", "invalid_session", param=feature
                )
            await _ensure_services_ready_for_connection(config, example)

        def _resolve_session_prompt(config: dict) -> tuple[str | None, list[str]]:
            example = examples_registry.find(config.get("pipeline_mode", fallback_example_key))
            source = examples_registry.example_prompt_source(example)
            catalog = load_prompt_catalog(source)
            if not catalog:
                return None, []
            requested_key = config.get("prompt_key", "")
            prompt_content = config.get("prompt_content", "")
            requested_prompt = catalog.get(requested_key)
            selected_key = requested_key
            if not prompt_content and (not isinstance(requested_prompt, dict) or "content" not in requested_prompt):
                selected_key = examples_registry.prompt_default_key(example["key"], realtime=True) or requested_key
            try:
                prompt_key, _ = resolve_prompt(source, prompt_content, selected_key, catalog=catalog)
                if (
                    not prompt_content
                    and prompt_key != requested_key
                    and _speaker_prompt_requires_fallback(
                        catalog.get(prompt_key), config, speaker_labels="speaker_labels" in example["capabilities"]
                    )
                ):
                    fallback_key = _speaker_prompt_fallback_key(example["key"], catalog, realtime=True)
                    if fallback_key:
                        prompt_key, _ = resolve_prompt(source, prompt_key=fallback_key, catalog=catalog)
            except KeyError:
                return None, []
            return prompt_key, resolve_tools_available(source, prompt_key, catalog=catalog)

        def _resolve_initial_prompt_key() -> str | None:
            config = _sanitize_realtime_config({}, fallback_example_key=fallback_example_key)
            prompt_key, _ = _resolve_session_prompt(config)
            return prompt_key

        def _validate_client_tools(config: dict) -> None:
            example = examples_registry.find(config.get("pipeline_mode", fallback_example_key))
            feature = "session.tools" if config.get("client_tools") else "session.parallel_tool_calls"
            if CLIENT_TOOLS_CAPABILITY not in (example.get("capabilities") or ()):
                message = (
                    f"session.tools: pipeline {example['key']!r} does not run client tools"
                    if config.get("client_tools")
                    else f"{feature}: pipeline {example['key']!r} does not support this tool setting"
                )
                raise RealtimeProtocolError(message, "invalid_session", param=feature)

        async def _start_bot(ws: WebSocket, config: dict, session_view: dict) -> None:
            selected = examples_registry.find(config.get("pipeline_mode", fallback_example_key))
            bot_fn = examples_registry.resolve_bot(selected)
            _bind_example_context_by_key(selected["key"])
            session_id = str(session_view.get("id") or "")
            runner_args = SimpleNamespace(
                websocket=ws,
                body={
                    **config,
                    "protocol": "realtime",
                    "realtime_session_view": session_view,
                    "session_id": session_id,
                },
                handle_sigint=False,
                pipeline_idle_timeout_secs=parse_env_int("PIPELINE_IDLE_TIMEOUT_SECS", 600, min_value=300),
            )
            await bot_fn(runner_args)
            with contextlib.suppress(RuntimeError, WebSocketDisconnect):
                await ws.close()

        initial_prompt_key = await asyncio.to_thread(_resolve_initial_prompt_key)
        await handle_realtime_websocket(
            websocket,
            sanitize_session_config=_sanitize_realtime_config,
            ensure_services_ready=_ensure_ready,
            start_bot=_start_bot,
            resolve_session_prompt=_resolve_session_prompt,
            validate_client_tools=_validate_client_tools,
            fallback_example_key=fallback_example_key,
            default_pipeline_mode=fallback_example_key,
            default_prompt_key=initial_prompt_key,
        )

    return router


def create_app(host: str = "localhost", prompt_file: str = "", *, realtime_only: bool = False) -> FastAPI:
    """Build and return the FastAPI application with all routes."""
    if prompt_file:
        os.environ["PROMPT_FILE_PATH"] = prompt_file

    service_recipe()
    selected_example = examples_registry.find()
    fallback_example_key = selected_example["key"]
    _activate_example_catalog_by_key(fallback_example_key)
    logger.info(
        f"Active selection: {fallback_example_key} "
        f"(locked={examples_registry.is_locked()}, "
        f"examples={examples_registry.visible_example_keys()}, "
        f"transports={examples_registry.visible_transports()})"
    )

    handler = None if realtime_only else SmallWebRTCRequestHandler(host=host)
    workers = parse_env_int("UVICORN_WORKERS", 1, min_value=1)
    balancing = balancing_enabled(workers)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        executor = ThreadPoolExecutor(max_workers=_DEFAULT_EXECUTOR_THREADS, thread_name_prefix="nva-default")
        asyncio.get_running_loop().set_default_executor(executor)
        try:
            await asyncio.to_thread(examples_registry.resolve_bot, selected_example)
        except Exception as exc:
            logger.warning(f"Could not import the {fallback_example_key} pipeline at start: {exc}")
        app.state.worker_balancer = await start_balancer(workers) if balancing else None
        yield
        if app.state.worker_balancer is not None:
            await app.state.worker_balancer.stop()
        if handler is not None:
            await handler.close()
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(lifespan=lifespan, openapi_url=None if realtime_only else "/openapi.json")
    app.state.worker_balancer = None
    if balancing:
        app.add_middleware(BalanceMiddleware, balancer_ref=lambda: app.state.worker_balancer)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    app.include_router(_create_realtime_router(fallback_example_key))
    if realtime_only:
        return app
    assert handler is not None

    # ---- Live session protocol (/v1/live) ----
    _mount_live(app)

    def _resolve_example(config: dict) -> dict:
        """Return the active registry entry. ``examples_registry.find()`` honors any selection lock."""
        return examples_registry.find(config.get("pipeline_mode", ""))

    async def _read_session_config(request: Request) -> dict:
        config = _sanitize_session_config(await request.json(), fallback_example_key=fallback_example_key)
        if overrides := config.get("prompt_overrides"):
            layout = await asyncio.to_thread(_ui_prompt_layout, _resolve_example(config), config.get("llm_id", ""))
            editable = {
                part["key"] for group in layout for part in group["parts"] if "key" in part and part.get("editable")
            }
            invalid = sorted(overrides.keys() - editable)
            if invalid:
                raise ValueError(f"Prompt {invalid[0]!r} is not editable for this session")
        return config

    async def _readiness_check_or_503(config: dict, log_label: str) -> JSONResponse | None:
        """Return a 503 response if any selected service is not ready, else ``None``."""
        try:
            await _ensure_services_ready_for_connection(config, _resolve_example(config))
        except RuntimeError as exc:
            logger.warning(f"Rejecting {log_label} during service readiness check: {exc}")
            return JSONResponse(status_code=503, content={"info": str(exc)})
        return None

    @app.get("/api/deployment")
    async def get_deployment():
        try:
            deployment = examples_registry.metadata(examples_registry.find(fallback_example_key))
            selector_options = examples_registry.visible_options()
        except RuntimeError as exc:
            logger.warning(f"Returning 503 for /api/deployment: {exc}")
            return JSONResponse(status_code=503, content={"detail": str(exc)})
        return _deployment_response(deployment, selector_options)

    @app.post("/api/session-config")
    async def create_session_config(request: Request):
        """Validate a session config and return an encrypted ticket carrying it.

        The client presents the ticket on ``POST /api/offer`` (``request_data.session_ticket``) or
        ``WS /api/ws?ticket=``, so the session can start on any worker.
        """
        try:
            config = await _read_session_config(request)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        if (failure := await _readiness_check_or_503(config, "session config")) is not None:
            return failure
        try:
            token, ticket = session_ticket.issue(config)
        except session_ticket.TicketError as exc:
            return JSONResponse(status_code=413, content={"detail": str(exc)})
        return {"ticket": token, "session_id": ticket.session_id}

    @app.get("/api/webcam-config")
    async def get_webcam_config():
        """Return browser webcam capture defaults for capability-driven UI."""
        return webcam_client_config()

    # ---- WebRTC signaling ----

    @app.post("/api/offer")
    async def offer(
        http_request: Request,
        background_tasks: BackgroundTasks,
        pipeline_mode: str = Query(default=""),
    ):
        # Only SmallWebRTCRequest.from_dict maps the client's camelCase requestData to request_data.
        try:
            body = await http_request.json()
            request = SmallWebRTCRequest.from_dict(dict(body))
        except (ValueError, TypeError) as exc:
            return JSONResponse(status_code=422, content={"info": f"Invalid offer request: {exc}"})
        if request.pc_id and request.pc_id in handler._pcs_map:

            async def renegotiated(connection: SmallWebRTCConnection) -> None:
                return None

            return await handler.handle_web_request(request=request, webrtc_connection_callback=renegotiated)
        request_data = request.request_data if isinstance(request.request_data, dict) else {}
        ticket = request_data.get("session_ticket")
        try:
            if isinstance(ticket, str) and ticket:
                session_id, config = _session_from_ticket(ticket)
            else:
                session_id, config = "", _resolve_config(fallback_example_key, pipeline_mode=pipeline_mode)
        except session_ticket.TicketError as exc:
            return JSONResponse(status_code=400, content={"info": str(exc)})
        example = _resolve_example(config)
        if not session_id:
            if "audio_turn_detection" in request_data:
                raw_audio_turn = request_data["audio_turn_detection"]
                if isinstance(raw_audio_turn, bool):
                    config["audio_turn_detection"] = "true" if raw_audio_turn else "false"
                elif isinstance(raw_audio_turn, str) and raw_audio_turn.strip().lower() in ("true", "false"):
                    config["audio_turn_detection"] = raw_audio_turn.strip().lower()
            await _select_optional_services(config, example)
        selected = examples_registry.find(config.get("pipeline_mode", fallback_example_key))
        bot_fn = examples_registry.resolve_bot(selected)
        decision_keys = {
            "audio_decisions_id",
            "audio_decisions_url",
            "audio_decisions_backend",
            "audio_decisions_settings",
            "audio_turn_detection",
            "audio_turn_threshold",
            "audio_turn_fallback_secs",
            "audio_turn_history_messages",
            "audio_emotion_min_confidence",
            "text_decisions_id",
            "text_decisions_url",
            "text_decisions_model_id",
            "text_decisions_threshold",
            "text_decisions_settings",
        }

        async def on_connection(connection: SmallWebRTCConnection):
            body = {k: v for k, v in request_data.items() if k != "session_ticket" and k not in decision_keys}
            body.update(config)
            body["session_id"] = session_id
            _bind_example_context_by_key(example["key"])
            runner_args = SmallWebRTCRunnerArguments(webrtc_connection=connection, body=body)
            runner_args.pipeline_idle_timeout_secs = parse_env_int("PIPELINE_IDLE_TIMEOUT_SECS", 600, min_value=300)
            background_tasks.add_task(bot_fn, runner_args)

        return await handler.handle_web_request(
            request=request,
            webrtc_connection_callback=on_connection,
        )

    @app.patch("/api/offer")
    async def ice_candidate(request: SmallWebRTCPatchRequest):
        await handler.handle_patch_request(request)
        return {"status": "success"}

    # ---- WebSocket transport ----

    @app.websocket("/api/ws")
    async def websocket_endpoint(
        websocket: WebSocket,
        ticket: str = Query(default=""),
        pipeline_mode: str = Query(default=""),
    ):
        try:
            if ticket:
                session_id, config = _session_from_ticket(ticket)
            else:
                session_id, config = "", _resolve_config(fallback_example_key, pipeline_mode=pipeline_mode)
        except session_ticket.TicketError as exc:
            await websocket.close(code=1008, reason=str(exc))
            return
        with logger.contextualize(stream_id=session_id or "-"):
            example = _resolve_example(config)
            if not session_id:
                try:
                    await _ensure_services_ready_for_connection(config, example)
                except RuntimeError as exc:
                    logger.warning(f"Rejecting WebSocket start during service readiness check: {exc}")
                    await websocket.close(code=1011, reason=str(exc))
                    return

            await websocket.accept()
            selected = examples_registry.find(config.get("pipeline_mode", fallback_example_key))
            bot_fn = examples_registry.resolve_bot(selected)
            _bind_example_context_by_key(example["key"])

            runner_args = SimpleNamespace(
                websocket=websocket,
                body={**config, "session_id": session_id},
                handle_sigint=False,
                pipeline_idle_timeout_secs=parse_env_int("PIPELINE_IDLE_TIMEOUT_SECS", 600, min_value=300),
            )
            try:
                await bot_fn(runner_args)
            except Exception as e:
                logger.error(f"WebSocket session error: {e}")
            finally:
                with contextlib.suppress(Exception):
                    await websocket.close()

    # ---- OpenAI Realtime–shaped JSON WebSocket ----

    # ---- Prompt catalog (read-only, scoped to the active example) ----

    @app.get("/api/prompts")
    async def get_prompts(
        pipeline_mode: str = Query(default=""),
        asr_id: str = Query(default=""),
    ):
        example_key = pipeline_mode or fallback_example_key
        example = _bind_example_context_by_key(example_key)
        catalog = load_prompt_catalog(examples_registry.example_prompt_source(example))
        diarization_supported = _asr_supports_diarization({"asr_id": asr_id})
        speaker_labels_supported = "speaker_labels" in set(example.get("capabilities") or [])
        registry_default_key = examples_registry.prompt_default_key(example_key)
        default_key = registry_default_key if registry_default_key in catalog else default_prompt_key(catalog)
        hidden_prompt_keys = examples_registry.agent_prompt_keys(example_key)
        prompts = [
            {
                "key": key,
                "description": val.get("description", ""),
                "content": val.get("content", ""),
                "default": key == default_key,
                "builtIn": True,
                "selectable": key not in hidden_prompt_keys,
                "scope": "agent" if key in hidden_prompt_keys else "session",
                "tools": [t for t in (val.get("tools_available") or []) if isinstance(t, str)],
                "multiSpeakerSupport": val.get("multi_speaker_support") is True,
            }
            for key, val in catalog.items()
            if isinstance(val, dict)
            and "content" in val
            and val.get("internal") is not True
            and (val.get("multi_speaker_support") is not True or (speaker_labels_supported and diarization_supported))
        ]
        agent_prompts = catalog.get("agent_prompts")
        if isinstance(agent_prompts, dict):
            for agent_key, agent_entries in agent_prompts.items():
                if not isinstance(agent_entries, dict):
                    continue
                for prompt_key, val in agent_entries.items():
                    if not isinstance(val, dict) or "content" not in val:
                        continue
                    prompts.append(
                        {
                            "key": f"{agent_key}.{prompt_key}",
                            "description": val.get("description", ""),
                            "content": val.get("content", ""),
                            "default": False,
                            "builtIn": True,
                            "selectable": False,
                            "scope": "agent",
                            "agent": agent_key,
                            "promptName": prompt_key,
                            "tools": [],
                        }
                    )
        return prompts

    @app.get("/api/prompt-layout")
    def get_prompt_layout(pipeline_mode: str = Query(default=""), llm_id: str = Query(default="")):
        example = _bind_example_context_by_key(pipeline_mode or fallback_example_key)
        return _ui_prompt_layout(example, llm_id)

    @app.get("/api/tools")
    def get_tools(pipeline_mode: str = Query(default="")):
        example, module_file = _example_with_module_file(pipeline_mode or fallback_example_key)
        catalog = load_tools_catalog(module_file)
        tools: list[dict] = []
        for name, entry in catalog.items():
            if not isinstance(entry, dict):
                continue
            fn = entry.get("function") if isinstance(entry.get("function"), dict) else {}
            tools.append(
                {
                    "name": name,
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {}),
                }
            )
        if spec := example["ui_backend_tools"]:
            backend_tools = examples_registry.resolve_hook(spec, "ui_backend_tools")
            tools.extend(
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("parameters", {}),
                    "scope": "backend",
                }
                for tool in backend_tools()
            )
        return tools

    @app.get("/api/subagents")
    async def get_subagents(pipeline_mode: str = Query(default="")):
        """Subagents the example declares in ``subagents.yaml`` (empty if none)."""
        _, module_file = _example_with_module_file(pipeline_mode or fallback_example_key)
        registry = load_subagent_registry(Path(module_file).parent / "subagents.yaml")
        return registry.to_payload()

    # ---- Service catalog (services.yaml) ----

    @app.get("/api/services")
    async def get_services(pipeline_mode: str = Query(default="")):
        _bind_example_context_by_key(pipeline_mode or fallback_example_key)
        return await _with_service_status(build_services_api_response())

    # ---- TTS config (voices & languages from the TTS service) ----

    @app.get("/api/tts-config")
    async def tts_config(
        pipeline_mode: str = Query(default=""),
        llm_id: str = Query(default=""),
        server: str = Query(default=""),
        voice_id: str = Query(default=""),
        function_id: str = Query(default=""),
        model: str = Query(default=""),
        asr_id: str = Query(default=""),
        asr_server: str = Query(default=""),
        asr_model: str = Query(default=""),
        asr_function_id: str = Query(default=""),
    ):
        _bind_example_context_by_key(pipeline_mode or fallback_example_key)
        if asr_id or asr_server or asr_model or asr_function_id:
            asr_entry = load_service_entry_by_id("asr", asr_id) if asr_id else load_service_entry("asr", "")
            if asr_id and asr_entry:
                default_asr_server = asr_entry.get("server", "grpc.nvcf.nvidia.com:443")
                default_asr_model = asr_entry.get("model", "")
                default_asr_function_id = asr_entry.get("function_id", "")
            else:
                default_asr_server, default_asr_model, default_asr_function_id = _get_default_asr_catalog()
            if llm_id.startswith("custom-"):
                llm_entry = {}
            elif llm_id:
                llm_entry = load_service_entry_by_id("llm", llm_id) or load_service_entry("llm", "")
            else:
                llm_entry = load_service_entry("llm", "")
            llm_supported_languages = llm_entry.get("supported_languages") if llm_entry else None
            tts_server, tts_voice, tts_function_id, tts_model = _resolve_tts_selection(
                server, voice_id, function_id, model
            )
            try:
                return await _run_blocking(
                    build_session_languages,
                    asr_server or default_asr_server,
                    asr_model or default_asr_model,
                    asr_function_id or default_asr_function_id,
                    tts_server,
                    tts_voice,
                    tts_function_id,
                    tts_model,
                    llm_supported_languages,
                    asr_entry.get("supported_languages", []) if asr_entry.get("asr_type") == "transcribe" else None,
                    timeout=_CONNECT_PREWARM_TIMEOUT_SECS,
                )
            except TimeoutError:
                logger.warning(
                    "tts-config ASR/TTS/LLM intersection timed out after {}s",
                    _CONNECT_PREWARM_TIMEOUT_SECS,
                )
                return JSONResponse(
                    status_code=504,
                    content={"detail": f"Language catalog timed out after {_CONNECT_PREWARM_TIMEOUT_SECS}s"},
                )

        if server:
            tts_server, tts_voice, tts_function_id, tts_model = _resolve_tts_selection(
                server, voice_id, function_id, model
            )
            # Cache-first (sync): only prewarm_tts when this TTS routing key is cold.
            cached = peek_cached_tts_config(tts_server, tts_voice, tts_function_id, tts_model)
            if cached is not None:
                config_store.set("tts", cached)
                return cached
            return await _run_blocking(
                prewarm_tts,
                tts_server,
                tts_voice,
                tts_function_id,
                tts_model,
            )
        return config_store.get("tts", {"languages": [], "voices": []})

    # ---- WebRTC ICE servers (TURN credentials) ----

    @app.get("/api/ice-servers")
    async def ice_servers(request: Request):
        """Return ICE server config for the WebRTC client.

        Empty list when TURN is not configured (client falls back to host-only
        candidates, which is fine for local/LAN deployments).
        """
        return {"iceServers": _build_ice_servers(request)}

    # ---- Static client UI ----

    if CLIENT_DIST.is_dir():
        logger.info(f"Serving client UI from {CLIENT_DIST}")
        index_path = CLIENT_DIST / "index.html"

        @app.get("/")
        async def root():
            return FileResponse(index_path, headers=_INDEX_NO_CACHE_HEADERS)

        @app.get("/{path:path}")
        async def client_files(path: str = ""):
            if path.startswith("api/"):
                return
            file = CLIENT_DIST / path
            if file.is_file():
                return FileResponse(file)
            return FileResponse(index_path, headers=_INDEX_NO_CACHE_HEADERS)
    else:
        logger.warning(
            f"Client build not found at {CLIENT_DIST}. Run 'npm run build' in clients/pipecat/ to enable the UI."
        )

        @app.get("/")
        async def root():
            return {
                "status": "running",
                "hint": "Build the client UI: cd clients/pipecat && npm run build",
            }

    return app


def main():
    """Parse CLI args and start the uvicorn server."""
    parser = argparse.ArgumentParser(description="Pipeline NVIDIA Server")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--prompt-file",
        type=str,
        default="",
        help="Optional prompt catalog YAML path to use instead of the active example's local prompts.yaml",
    )
    parser.add_argument("--tls-cert", type=str, help="Path to TLS certificate file")
    parser.add_argument("--tls-key", type=str, help="Path to TLS key file")
    parser.add_argument(
        "--workers",
        type=lambda value: _parse_min_int(value, 1),
        default=None,
        help="Number of workers to use for the server",
    )
    parser.add_argument("--realtime-only", action="store_true", help="Serve only the Realtime WebSocket and health")
    parser.add_argument("-v", "--verbose", action="count", default=0)
    args = parser.parse_args()

    logger.remove()
    logger.configure(extra={"stream_id": "-"})
    logger.add(
        sys.stderr,
        level="TRACE" if args.verbose else "DEBUG",
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "{name}:{function}:{line} - "
            "[stream_id={extra[stream_id]}] "
            "<level>{message}</level>"
        ),
    )

    workers = args.workers if args.workers is not None else parse_env_int("UVICORN_WORKERS", 1, min_value=1)
    os.environ["UVICORN_WORKERS"] = str(workers)

    app = None
    if workers == 1:
        app = create_app(host=args.host, prompt_file=args.prompt_file, realtime_only=args.realtime_only)

    tls_enabled = parse_env_bool("PIPELINE_TLS", default=True)
    ssl_kwargs: dict = {}
    scheme = "http"
    if tls_enabled:
        if args.tls_cert and args.tls_key:
            ssl_kwargs = {"ssl_certfile": args.tls_cert, "ssl_keyfile": args.tls_key}
        else:
            cert_dir = REPO_ROOT / ".certs"
            from nemotron_voice_agent.pipecat.runtime.utils import ensure_self_signed_cert

            cert_file, key_file = ensure_self_signed_cert(cert_dir)
            ssl_kwargs = {"ssl_certfile": cert_file, "ssl_keyfile": key_file}
        scheme = "https"

    ui_url = f"{scheme}://{args.host}:{args.port}/"
    if args.realtime_only:
        realtime_scheme = "wss" if tls_enabled else "ws"
        logger.info(f"Realtime ready -> {realtime_scheme}://{args.host}:{args.port}/v1/realtime (workers={workers})")
    elif CLIENT_DIST.is_dir():
        logger.info(f"Server ready -> {ui_url} (workers={workers})")
    else:
        logger.info(f"Server ready (API only) -> {ui_url} (workers={workers})")
        logger.info("Build the client: cd clients/pipecat && npm run build")

    if workers > 1:
        _run_multi_worker(args, workers, ssl_kwargs)
    else:
        _run_single_worker(args, app, ssl_kwargs)


def app_factory():
    """Build an app instance for uvicorn multi-worker mode."""
    config = WorkerAppConfig.from_argv(sys.argv[1:])
    return create_app(host=config.host, prompt_file=config.prompt_file, realtime_only=config.realtime_only)


if __name__ == "__main__":
    main()
