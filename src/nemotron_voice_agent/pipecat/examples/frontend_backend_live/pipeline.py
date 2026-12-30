# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frontend/Backend Live pipeline: STT -> the talker (Pipecat's LLM service) -> TTS, with its own delegation core."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
from typing import Any

from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import TTSUpdateSettingsFrame
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.runner.types import RunnerArguments
from pipecat.services.nvidia.tts import NvidiaTTSSettings
from pipecat.workers.runner import WorkerRunner

import nemotron_voice_agent.pipecat.runtime.examples_registry as examples_registry
from nemotron_voice_agent.core.delegation.app import build_core, log_trace
from nemotron_voice_agent.core.delegation.config import CoreSettings
from nemotron_voice_agent.core.delegation.items import message_text
from nemotron_voice_agent.core.delegation.tables import pick
from nemotron_voice_agent.core.fbl_prompts import PromptSet
from nemotron_voice_agent.core.live.server_delegation import ServerDelegation
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.config_manager.schema import LiveConfig
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.factory import (
    adapter_block,
    backend_defaults,
    core_client,
    endpoint_lookup,
    example_config,
    example_prompts,
    frontend_adapters,
    once,
    ui_bot_core,
    ui_bot_instructions,
    with_display_label,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.frontend import (
    FrontendEdges,
    FrontendSpec,
    build_frontend,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.media.output import playback_output
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.media.services import build_stt, build_tts
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.media.task_cards import RtviTaskCards
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.media.turns import SmartTurn
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.models.endpoints import ExampleCatalog
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.prompt_layout import backend_layout, frontend_layout
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.talker import LLM_SERVICES, RESPONSE_FORMATS
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.session import apply_realtime_generation_settings
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.stt import ResettableNvidiaSTTService
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transport import (
    bind_realtime_synthesis,
    bind_realtime_user_input,
    realtime_deferred_speech,
)
from nemotron_voice_agent.pipecat.runtime.tracing import IS_TRACING_ENABLED
from nemotron_voice_agent.pipecat.runtime.utils import (
    normalize_lang_code,
    resolve_prompt,
)
from nemotron_voice_agent.pipecat.shared.audio_recorder import create_audio_recorder
from nemotron_voice_agent.pipecat.shared.pipeline_utils import (
    build_pipeline_params,
    create_transport,
    latency_metric_group,
    register_session_start_handlers,
    turn_taking_latency_secs,
    with_realtime_observers,
)
from nemotron_voice_agent.pipecat.shared.speaker import finalized_turn_payloads, send_rtvi_payloads

load_dotenv(override=False)

BACKEND_BODY_PREFIX = "thinker_"


@dataclass(frozen=True)
class BotRoot:
    """What the UI bot reads once: the cascade's settings, its core and channel, and the catalog."""

    cascade: LiveConfig
    core: CoreSettings
    channel: str
    catalog: ExampleCatalog


@once
def bot_root() -> BotRoot:
    """Read the bot's settings and the bound example's catalog, once; it blocks, so the bot calls it in a thread."""
    config = example_config()
    # Refuse an unknown frontend.adapter.
    pick(frontend_adapters(), config.frontend.adapter, "frontend adapter")
    core = ui_bot_core(config)
    cascade = LiveConfig.model_validate(with_display_label(adapter_block(config), core))
    return BotRoot(cascade, core, config.ui_bot.channel, ExampleCatalog.read())


def ui_prompt_layout(*, llm_id: str = "") -> list[dict[str, Any]]:
    """Show the prompt parts for this browser configuration and its selected routing style."""
    state = bot_root()
    entry = state.catalog.entry(state.cascade.slot, llm_id)
    style = state.cascade.style_of(str(entry.get("key") or ""))
    return _prompt_layout(state, example_prompts().cascade, style)


def _prompt_layout(state: BotRoot, prompts: PromptSet, style: str) -> list[dict[str, Any]]:
    talker = pick(LLM_SERVICES, style, "talker_style")
    backend = state.core.backend
    return [
        *frontend_layout(prompts, routing_entries=talker.routing_entries, channel=state.channel),
        *backend_layout(
            prompt=backend.prompt,
            channel=state.channel,
            result_format=state.core.delegation.result_format,
            model_conductor=_has_model_conductor(backend.adapter, backend.blocks.get(backend.adapter, {})),
            harness=backend.adapter == "harness",
        ),
    ]


def _has_model_conductor(adapter: str, settings: dict[str, Any]) -> bool:
    if adapter == "llm-agent":
        from nemotron_voice_agent.core.delegation.backend.agent.settings import AgentSettings

        return settings.get("max_running", AgentSettings.model_fields["max_running"].default) > 1
    if adapter == "harness":
        from nemotron_voice_agent.core.delegation.backend.harness.settings import HarnessSettings

        return settings.get("max_running", HarnessSettings.model_fields["max_running"].default) > 1
    return False


def backend_overrides(body: dict) -> dict:
    """Return the session body's settings of the backend's model, without their prefix."""
    return {
        key.removeprefix(BACKEND_BODY_PREFIX): value
        for key, value in body.items()
        if key.startswith(BACKEND_BODY_PREFIX)
    }


async def bot(runner_args: RunnerArguments) -> None:
    """Build and run the Frontend/Backend Live pipeline for one session."""
    logger.info("Starting Frontend/Backend Live cascaded pipeline")
    transport = await create_transport(runner_args)
    body = runner_args.body if isinstance(runner_args.body, dict) else {}
    welcome_enabled = examples_registry.welcome_message_enabled(body.get("pipeline_mode", ""))
    state, prompts = await asyncio.to_thread(lambda: (bot_root(), example_prompts()))
    cascade, catalog = state.cascade, state.catalog

    prompt_key, talker_prompt = resolve_prompt(
        prompts.path, body.get("prompt_content", ""), body.get("prompt_key", ""), catalog=prompts.entries
    )
    selected = str(body.get("llm_id") or "")
    frontend_endpoint = catalog.model(cascade.slot, body)
    talker_style = cascade.style_of(frontend_endpoint.service_key)
    if overrides := body.get("prompt_overrides"):
        layout = _prompt_layout(state, prompts.cascade, talker_style)
        editable = {
            part["key"] for group in layout for part in group["parts"] if "key" in part and part.get("editable")
        }
        prompts = prompts.with_overrides(overrides, editable=editable)
    channel = prompts.text("Channel", state.channel)
    core_settings, backend_instructions = state.core, ui_bot_instructions(prompts, channel)

    talker = pick(LLM_SERVICES, talker_style, "talker_style")
    response_format = pick(RESPONSE_FORMATS, frontend_endpoint.response_format, "response_format")
    endpoints = endpoint_lookup(catalog, core_settings.backend.slot, backend_overrides(body))
    logger.info(
        f"Frontend: talker_style={talker_style}, model={frontend_endpoint.model}, "
        f"prompt={prompt_key}, extra_params={frontend_endpoint.extra_params or '(none)'}"
    )
    logger.info(f"Backend: adapter={core_settings.backend.adapter}, model={endpoints(None).model}")
    turn_end = SmartTurn(cascade.speech)
    deferred_speech = realtime_deferred_speech(transport)
    stt = build_stt(
        body,
        catalog.service("asr"),
        service=ResettableNvidiaSTTService if deferred_speech is not None else None,
    )
    tts = build_tts(body, catalog.service("tts"), expand_currency_amounts=state.channel == "cafe")
    talker_service = talker.from_config(
        frontend_endpoint,
        cascade.reliability,
        response_format,
        configure_settings=partial(apply_realtime_generation_settings, session_view=body.get("realtime_session_view")),
    )
    if deferred_speech is not None:
        talker_service.bind_frame_scope(deferred_speech)
        bind_realtime_synthesis(transport, tts)

    talker_entry = catalog.entry(cascade.slot, selected)
    system_prompt = body.get("system_prompt", "") or talker_entry.get("system_prompt", "")
    # System messages, which the talker's memory pins; a user message would be a caller turn that compaction drops.
    seed = (system_prompt, f"{talker_prompt}\n\n{channel}")
    messages = [{"role": "system", "content": text} for text in seed if text]

    cards = RtviTaskCards(lambda frame: task.queue_frame(frame))

    def observe_core(kind: str, **fields: Any) -> None:
        log_trace(kind, **fields)
        cards.observe(kind, **fields)

    defaults = backend_defaults(core_settings, endpoints, backend_instructions)
    core = build_core(core_settings, endpoints=endpoints, defaults=defaults, observe=observe_core)
    delegation = ServerDelegation(core_client(core))
    audio_recorder = create_audio_recorder()

    latency_observer = UserBotLatencyObserver()
    latency_turn = 1
    latest_latency: float | None = None

    @latency_observer.event_handler("on_first_bot_speech_latency")
    async def on_first_bot_speech(observer, latency):
        logger.info(f"First bot speech latency: {latency:.3f}s")
        await task.queue_frame(
            RTVIServerMessageFrame(data={"type": "user-bot-latency", "latency": round(latency, 3), "first": True})
        )

    @latency_observer.event_handler("on_latency_measured")
    async def on_latency(observer, latency):
        nonlocal latest_latency
        latest_latency = latency
        logger.info(f"User-to-bot latency: {latency:.3f}s")
        await task.queue_frame(
            RTVIServerMessageFrame(data={"type": "user-bot-latency", "latency": round(latency, 3), "first": False})
        )

    @latency_observer.event_handler("on_latency_breakdown")
    async def on_breakdown(observer, breakdown):
        nonlocal latency_turn, latest_latency
        if latest_latency is not None:
            group = latency_metric_group(latency_turn, latest_latency, breakdown)
            await task.queue_frame(RTVIServerMessageFrame(data=group))
            latency_turn += 1
            latest_latency = None
        events = breakdown.turn_contribution_lines()
        await task.queue_frame(
            RTVIServerMessageFrame(
                data={
                    "type": "latency-breakdown",
                    "turn_taking_latency": round(turn_taking_latency, 3)
                    if (turn_taking_latency := turn_taking_latency_secs(breakdown)) is not None
                    else None,
                    "events": events,
                }
            )
        )
        if events:
            logger.info(f"Latency breakdown: {' | '.join(events)}")

    frontend = build_frontend(
        FrontendSpec(
            config=cascade,
            talker=talker_service,
            prompts=prompts.cascade,
            lines=prompts.lines,
            seed=messages,
            stt=stt,
            tts=tts,
            user_params=turn_end.user_params(welcome_enabled),
            delegation=delegation,
            item_text=message_text,
            display=lambda worker: cards,
            preset_routing=prompts.preset_routing(prompt_key),
        ),
        FrontendEdges(
            inputs=[transport.input(), *audio_recorder.inputs],
            outputs=[*audio_recorder.outputs, playback_output(transport)],
            worker={
                "params": build_pipeline_params(enable_metrics=True, enable_usage_metrics=True),
                "idle_timeout_secs": runner_args.pipeline_idle_timeout_secs,
                "observers": with_realtime_observers(latency_observer, transport=transport),
                "enable_tracing": IS_TRACING_ENABLED,
            },
            after=audio_recorder.after,
        ),
    )
    task, voice = frontend.worker, frontend.voice
    bind_realtime_user_input(transport, frontend.user_aggregator, streaming_asr=True)

    voice_open = True

    async def close_voice() -> None:
        """Close the voice once (its tasks and timers); a failed close is logged."""
        nonlocal voice_open
        if not voice_open:
            return
        voice_open = False
        try:
            await voice.close()
        except Exception:
            logger.exception("The voice could not close")

    @task.event_handler("on_pipeline_finished")
    async def on_pipeline_finished(task, frame):
        await close_voice()

    @frontend.user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        await send_rtvi_payloads(task, finalized_turn_payloads(None, message))

    async def _on_session_start() -> None:
        await audio_recorder.start_recording()

    async def _greet() -> None:
        voice.greet(prompts.lines.intro)

    register_session_start_handlers(
        transport=transport,
        task=task,
        context=frontend.context,
        runner_args=runner_args,
        on_start=_on_session_start,
        welcome_enabled=welcome_enabled,
        intro=_greet,
    )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await task.cancel()

    async def _apply_set_voice(payload: dict) -> None:
        voice_id = payload.get("voice_id", "")
        language = payload.get("language", "")
        if not voice_id:
            return
        settings_kwargs: dict = {"voice": voice_id}
        if language:
            settings_kwargs["language"] = normalize_lang_code(language)
        await task.queue_frame(TTSUpdateSettingsFrame(delta=NvidiaTTSSettings(**settings_kwargs), service=tts))
        logger.info(f"Voice switched to {voice_id}, language={settings_kwargs.get('language', '(unchanged)')}")

    @task.rtvi.event_handler("on_client_message")
    async def on_client_message(rtvi, message):
        payload = message.data if isinstance(message.data, dict) else {}
        if message.type == "set-voice":
            await _apply_set_voice(payload)

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    try:
        await delegation.open(None)
        voice.start()
        await runner.add_workers(task)
        await runner.run()
    finally:
        # Close in a live session's order, each even after a failed one: the voice, the delegation part, the core.
        try:
            await close_voice()
        finally:
            try:
                await delegation.close()
            finally:
                await core.aclose()
