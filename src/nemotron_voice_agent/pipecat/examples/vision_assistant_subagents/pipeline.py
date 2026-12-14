# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vision Assistant Subagents multi-agent pipeline entry point.

This package owns its prompt catalog (``prompts.yaml``), subagent registry, and
workers under ``examples.vision_assistant_subagents.subagents``; services come
from the root ``services.yaml``:

* ``VisionTransportAgent`` owns transport I/O, Nemotron streaming ASR, VAD/turn
  detection, and TTS, and routes user turns to ``SpeakerVisionAgent`` through a
  ``BusBridgeProcessor``.
* ``SpeakerVisionAgent`` is the only agent allowed to emit spoken responses,
  answering directly or delegating to background subagents via its action envelope.
* ``MediaAnalyzerWorker`` analyzes uploaded images and video with the configured
  VLM, and speech in uploaded audio and video through Nemotron ASR.
* ``WebcamAgent`` produces rolling scene summaries and control-gesture signals
  from the browser webcam.
* ``ThinkerWorker`` handles on-demand reasoning escalation.
"""

from __future__ import annotations

import re
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.runner.types import RunnerArguments
from pipecat.services.nvidia.stt import NvidiaSTTService, NvidiaSTTSettings
from pipecat.workers.runner import WorkerRunner

from nemotron_voice_agent.core.settings import apply_service_settings
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.media_analyzer import (
    MediaAnalyzerWorker,
    SpeechTranscriber,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.speaker import (
    SpeakerTurnPrompts,
    SpeakerVisionAgent,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.thinker import ThinkerWorker
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.transport import VisionTransportAgent
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.webcam import (
    WebcamAgent,
    WebcamSteeringPrompts,
)
from nemotron_voice_agent.pipecat.runtime.utils import (
    is_nvcf,
    load_prompt_catalog,
    load_service_entry,
    load_service_entry_by_id,
    nvidia_api_key,
    parse_json_dict,
    resolve_prompt,
)
from nemotron_voice_agent.pipecat.shared.pipeline_utils import create_transport as _create_transport
from nemotron_voice_agent.pipecat.shared.subagents import SubagentRegistry, load_subagent_registry

load_dotenv(override=True)

_SUBAGENTS_YAML = Path(__file__).resolve().parent / "subagents.yaml"
_FRAGMENT_PATTERN = re.compile(r"\{\{(\w+)\}\}")


def subagent_registry() -> SubagentRegistry:
    """Return this example's subagent registry (shared by Speaker prompt and UI)."""
    return load_subagent_registry(_SUBAGENTS_YAML)


def _reasoning_for(registry: SubagentRegistry, key: str, default: str) -> str:
    """Return the reasoning mode declared for a subagent in YAML, or ``default``."""
    spec = registry.get(key)
    return spec.reasoning if spec else default


def _extra_params_for(extra_params: dict, llm_entry: dict, registry: SubagentRegistry, key: str) -> dict:
    """Return ``extra_params`` with the subagent's YAML ``reasoning_budget`` applied."""
    spec = registry.get(key)
    setting = (llm_entry.get("settings") or {}).get("reasoning_budget")
    if not (spec and spec.reasoning_budget and isinstance(setting, dict)):
        return extra_params
    schema = {"reasoning_budget": {name: value for name, value in setting.items() if name != "requires"}}
    return apply_service_settings(extra_params, schema, {"reasoning_budget": spec.reasoning_budget})


def _expand_fragments(text: str, catalog: dict) -> str:
    """Expand ``{{name}}`` placeholders from the catalog's ``shared`` fragment map."""
    shared = catalog.get("shared")
    if not isinstance(shared, dict) or not text:
        return text

    def _replace(match: re.Match[str]) -> str:
        value = shared.get(match.group(1))
        return value.strip() if isinstance(value, str) else match.group(0)

    return _FRAGMENT_PATTERN.sub(_replace, text)


def _agent_prompt_content(catalog: dict, agent_name: str, prompt_name: str) -> str:
    """Read one nested agent prompt from the local prompt catalog, expanding shared fragments."""
    agent_prompts = catalog.get("agent_prompts")
    if not isinstance(agent_prompts, dict):
        return ""
    agent = agent_prompts.get(agent_name)
    if not isinstance(agent, dict):
        return ""
    prompt = agent.get(prompt_name)
    if not isinstance(prompt, dict):
        return ""
    content = prompt.get("content")
    return _expand_fragments(content.strip(), catalog) if isinstance(content, str) else ""


def _speaker_turn_prompts(catalog: dict) -> SpeakerTurnPrompts:
    """Load the Speaker's per-turn instructions from the prompt catalog."""
    return SpeakerTurnPrompts(
        envelope_contract=_agent_prompt_content(catalog, "SpeakerAgent", "envelope_contract"),
        visual_reminder=_agent_prompt_content(catalog, "SpeakerAgent", "visual_reminder"),
    )


def _create_asr(body: dict) -> tuple[NvidiaSTTService, SpeechTranscriber]:
    """Create the session's Nemotron streaming ASR and matching upload transcriber."""
    default_asr = load_service_entry("asr", "")
    asr_entry = load_service_entry_by_id("asr", body["asr_id"]) if body.get("asr_id") else default_asr
    server = body.get("asr_server", "") or asr_entry.get("server", "grpc.nvcf.nvidia.com:443")
    use_ssl = is_nvcf(server)
    function_id = body.get("asr_function_id", "") or asr_entry.get("function_id", "")
    model = body.get("asr_model", "") or asr_entry.get("model", "")
    language_code = body.get("asr_language_code", "") or asr_entry.get("language_code", "")
    punctuation = str(body.get("asr_automatic_punctuation", "true")).lower() != "false"
    settings = NvidiaSTTSettings(automatic_punctuation=punctuation)
    if language_code:
        settings.language = language_code
    api_key = nvidia_api_key() if use_ssl else ""
    kwargs: dict = {"api_key": api_key, "server": server, "use_ssl": use_ssl, "settings": settings}
    if function_id or model:
        kwargs["model_function_map"] = {"function_id": function_id, "model_name": model or "custom-asr"}
    logger.info(
        f"ASR: server={server}, ssl={use_ssl}, model={model or '(default)'}, "
        f"language={language_code or '(default)'}, punctuation={punctuation}"
    )
    transcriber = SpeechTranscriber(
        server=server,
        use_ssl=use_ssl,
        api_key=api_key,
        function_id=function_id,
        model=model,
        language_code=language_code if language_code and language_code != "auto" else "en-US",
    )
    return NvidiaSTTService(**kwargs, stop_history=320), transcriber


async def bot(runner_args: RunnerArguments) -> None:
    """Build and run the Vision Assistant Subagents pipeline for one session."""
    transport = await _create_transport(runner_args)
    body = runner_args.body if isinstance(runner_args.body, dict) else {}
    body_session_id = str(body.get("session_id") or "").strip()
    runner_session_id = str(getattr(runner_args, "session_id", "") or "").strip()
    session_id = body_session_id or runner_session_id
    prompt_catalog = load_prompt_catalog(__file__)

    prompt_key, base_system_content = resolve_prompt(
        __file__,
        body.get("prompt_content", ""),
        body.get("prompt_key", ""),
    )
    base_system_content = _expand_fragments(base_system_content, prompt_catalog)
    logger.info(
        f"Starting Vision Assistant Subagents pipeline "
        f"(prompt={prompt_key}, agents=transport,speaker,media,webcam,thinker)"
    )

    default_llm = load_service_entry("llm", "")
    default_tts = load_service_entry("tts", "")
    llm_id = str(body.get("llm_id") or "")
    llm_entry = load_service_entry_by_id("llm", llm_id) if llm_id else default_llm

    model_id = body.get("model_id", "") or llm_entry.get("model_id", "nvidia/nemotron-3.5-bolt-e4b")
    base_url = body.get("base_url", "") or llm_entry.get("base_url", "https://integrate.api.nvidia.com/v1")
    system_prompt_override = body.get("system_prompt", "") or llm_entry.get("system_prompt", "")
    extra_params = parse_json_dict(
        body.get("extra_params", "") or llm_entry.get("extra_params", ""),
        "extra_params",
    )

    system_content = base_system_content
    if system_prompt_override:
        system_content = f"{base_system_content}\n\n{system_prompt_override}".strip()
    registry = subagent_registry()
    context = LLMContext([{"role": "system", "content": system_content}])

    tts_server = body.get("tts_server", "") or default_tts.get("server", "grpc.nvcf.nvidia.com:443")
    tts_ssl = is_nvcf(tts_server)
    tts_voice = body.get("tts_voice_id", "") or default_tts.get("voice_id", "")
    tts_synthesis_mode = body.get("tts_synthesis_mode", "") or default_tts.get("synthesis_mode", "")
    raw_tts_function_id = body.get("tts_function_id")
    tts_function_id = (
        str(raw_tts_function_id) if raw_tts_function_id is not None else default_tts.get("function_id", "")
    )
    tts_model = body.get("tts_model", "") or default_tts.get("model", "")
    tts_zero_shot_audio_prompt_file = body.get("tts_zero_shot_audio_prompt_file", "") or default_tts.get(
        "zero_shot_audio_prompt_file", ""
    )
    api_key = nvidia_api_key()
    stt, transcriber = _create_asr(body)

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    transport_agent = VisionTransportAgent(
        bus=runner.bus,
        transport=transport,
        context=context,
        stt=stt,
        api_key=api_key,
        tts_server=tts_server,
        tts_ssl=tts_ssl,
        tts_voice=tts_voice,
        tts_synthesis_mode=tts_synthesis_mode,
        tts_function_id=tts_function_id,
        tts_model=tts_model,
        tts_zero_shot_audio_prompt_file=tts_zero_shot_audio_prompt_file,
        runner_args=runner_args,
        session_id=session_id,
        subagent_registry=registry,
        proactive_directives={
            key: _agent_prompt_content(prompt_catalog, "TransportAgent", key)
            for key in (
                "proactive_greet",
                "proactive_continue_resume",
                "proactive_continue_compliment",
                "proactive_feedback",
            )
        },
    )
    speaker_agent = SpeakerVisionAgent(
        context=context,
        api_key=api_key,
        base_url=base_url,
        model_id=model_id,
        extra_params=extra_params,
        turn_prompts=_speaker_turn_prompts(prompt_catalog),
        media_analysis_prompt_handler=transport_agent.queue_media_analysis_prompt,
        uploaded_attachment_available=transport_agent.has_uploaded_attachment,
        attachment_pending=transport_agent.is_attachment_pending,
        thinking_handler=transport_agent.queue_thinking,
        highres_capture_handler=transport_agent.queue_highres_capture,
        visual_status_provider=transport_agent.current_visual_status,
        camera_on_provider=transport_agent.is_camera_on,
        user_turn_handler=transport_agent.on_user_turn_heard,
    )
    media_analyzer_agent = MediaAnalyzerWorker(
        api_key=api_key,
        base_url=base_url,
        model_id=model_id,
        extra_params=_extra_params_for(extra_params, llm_entry, registry, MediaAnalyzerWorker.AGENT_NAME),
        transcriber=transcriber,
        system_prompt=_agent_prompt_content(prompt_catalog, "MediaAnalyzerAgent", "analysis_system_prompt"),
        reasoning=_reasoning_for(registry, MediaAnalyzerWorker.AGENT_NAME, "on"),
    )
    webcam_agent = WebcamAgent(
        api_key=api_key,
        base_url=base_url,
        model_id=model_id,
        extra_params=extra_params,
        reasoning=_reasoning_for(registry, WebcamAgent.AGENT_NAME, "off"),
        gesture_system_prompt=_agent_prompt_content(prompt_catalog, "WebcamAgent", "gesture_system_prompt"),
        gesture_prompt=_agent_prompt_content(prompt_catalog, "WebcamAgent", "gesture_prompt"),
        steering_prompts=WebcamSteeringPrompts(
            conversation=_agent_prompt_content(prompt_catalog, "WebcamAgent", "steering_conversation"),
            previous=_agent_prompt_content(prompt_catalog, "WebcamAgent", "steering_previous"),
            temporal=_agent_prompt_content(prompt_catalog, "WebcamAgent", "steering_temporal"),
        ),
    )
    thinker_agent = ThinkerWorker(
        api_key=api_key,
        base_url=base_url,
        model_id=model_id,
        extra_params=_extra_params_for(extra_params, llm_entry, registry, ThinkerWorker.AGENT_NAME),
        system_prompt=_agent_prompt_content(prompt_catalog, "ThinkerAgent", "thinking_system_prompt"),
    )

    await runner.add_workers(transport_agent, media_analyzer_agent, webcam_agent, thinker_agent, speaker_agent)
    await runner.run()
