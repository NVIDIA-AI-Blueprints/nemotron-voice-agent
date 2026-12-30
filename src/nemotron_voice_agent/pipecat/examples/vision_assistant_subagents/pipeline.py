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
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.runner.types import RunnerArguments
from pipecat.services.nvidia.stt import NvidiaSTTService, NvidiaSTTSettings
from pipecat.workers.runner import WorkerRunner

from nemotron_voice_agent.core.settings import apply_service_settings
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.media_analyzer import (
    MediaAnalyzerWorker,
    SpeechTranscriber,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.speaker import (
    SpeakerDecisionConfig,
    SpeakerVisionAgent,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.thinker import ThinkerWorker
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.transport import VisionTransportAgent
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.webcam import (
    WebcamAgent,
    WebcamSteeringPrompts,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.stt import ResettableNvidiaSTTService
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transport import realtime_tool_turn_gate
from nemotron_voice_agent.pipecat.runtime.utils import (
    is_nvcf,
    load_prompt_catalog,
    load_service_entry,
    load_service_entry_by_id,
    nvidia_api_key,
    parse_json_dict,
    resolve_prompt,
)
from nemotron_voice_agent.pipecat.shared.audio_decision import (
    AudioDecisionQuestion,
    AudioDecisionUpdate,
    audio_decision_message,
    create_audio_decision_turn_analyzer,
)
from nemotron_voice_agent.pipecat.shared.pipeline_utils import create_transport as _create_transport
from nemotron_voice_agent.pipecat.shared.subagents import SubagentRegistry, load_subagent_registry
from nemotron_voice_agent.pipecat.shared.text_decision_client import TextDecisionClient

load_dotenv(override=False)

_SUBAGENTS_YAML = Path(__file__).resolve().parent / "subagents.yaml"
_FRAGMENT_PATTERN = re.compile(r"\{\{(\w+)\}\}")
AUDIO_DECISION_QUESTIONS = (
    AudioDecisionQuestion(
        id="emotion",
        text="How does the user sound?",
        options={
            "frustrated": "Frustrated, annoyed, impatient, or angry.",
            "happy": "Happy, pleased, or cheerful.",
            "neutral": "Neutral and calm.",
            "confused": "Confused, lost, or unsure what is going on.",
        },
    ),
)
AUDIO_EMOTION_MIN_CONFIDENCE = 0.55
AUDIO_EMOTION_GUIDANCE = (
    "VOICE EMOTION ADAPTATION: Occasionally a user message ends with a private bracketed note "
    "describing their vocal tone (frustrated, confused, or happy). Only when that note is present, "
    "adapt your tone and response style (if there is no note, reply normally):\n"
    "- frustrated: Respond calmly and empathetically first, apologize briefly for any friction, avoid sounding "
    "defensive or robotic, and immediately offer concrete suggestions or next steps.\n"
    "- confused: Reassure them warmly and clarify simply in plain everyday words.\n"
    "- happy: Match their warmth with genuinely upbeat, celebratory energy while helping.\n"
    "Never echo, repeat, or mention the bracketed tone note in your reply, never say you detected their "
    "emotion, and never say 'you sound happy/frustrated/confused'."
)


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


def _speaker_decision_config(catalog: dict, body: dict) -> SpeakerDecisionConfig | None:
    """Build ``SpeakerDecisionConfig`` when the optional ``text-decisions`` slot is active."""
    base_url = str(body.get("text_decisions_url") or "").strip()
    model_id = str(body.get("text_decisions_model_id") or "").strip()
    if not (base_url and model_id):
        return None
    raw_threshold = body.get("text_decisions_threshold")
    try:
        min_confidence = (
            max(0.0, min(1.0, float(raw_threshold)))
            if raw_threshold not in (None, "") and not isinstance(raw_threshold, bool)
            else 0.5
        )
    except (TypeError, ValueError):
        min_confidence = 0.5
    return SpeakerDecisionConfig(
        client=TextDecisionClient(base_url=base_url, model_id=model_id),
        turn_action_instructions=_agent_prompt_content(catalog, "SpeakerAgent", "decision_turn_instructions"),
        turn_action_criteria={
            action: _agent_prompt_content(catalog, "SpeakerAgent", f"decision_turn_{action}")
            for action in ("respond", "think", "analyze_attachment", "capture_highres", "clarify")
        },
        media_action_instructions=_agent_prompt_content(catalog, "SpeakerAgent", "decision_media_instructions"),
        media_action_criteria={
            action: _agent_prompt_content(catalog, "SpeakerAgent", f"decision_media_{action}")
            for action in ("none", "new", "rerun")
        },
        action_directives={
            key: _agent_prompt_content(catalog, "SpeakerAgent", f"directive_{key}")
            for key in ("think", "analyze_attachment", "capture_highres", "clarify", "missing_upload")
        },
        live_camera_instructions=_agent_prompt_content(catalog, "SpeakerAgent", "decision_live_camera_instructions"),
        live_camera_criteria={
            choice: _agent_prompt_content(catalog, "SpeakerAgent", f"decision_live_camera_{choice}")
            for choice in ("yes", "no")
        },
        missing_upload_instructions=_agent_prompt_content(
            catalog, "SpeakerAgent", "decision_missing_upload_instructions"
        ),
        missing_upload_criteria={
            choice: _agent_prompt_content(catalog, "SpeakerAgent", f"decision_missing_upload_{choice}")
            for choice in ("yes", "no")
        },
        camera_off_directive=_agent_prompt_content(catalog, "SpeakerAgent", "directive_camera_off"),
        min_confidence=min_confidence,
    )


def _create_asr(body: dict, *, realtime: bool = False) -> tuple[NvidiaSTTService, SpeechTranscriber]:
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
    service = ResettableNvidiaSTTService if realtime else NvidiaSTTService
    return service(**kwargs, stop_history=320), transcriber


async def bot(runner_args: RunnerArguments) -> None:
    """Build and run the Vision Assistant Subagents pipeline for one session."""
    transport = await _create_transport(runner_args)
    admit_turn = realtime_tool_turn_gate(transport)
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
    decision_config = _speaker_decision_config(prompt_catalog, body)
    audio_decisions_enabled = (
        bool(str(body.get("audio_decisions_url") or "").strip()) and body.get("audio_turn_detection") == "true"
    )
    logger.info(
        f"Starting Vision Assistant Subagents pipeline "
        f"(prompt={prompt_key}, text_decisions={'on' if decision_config else 'off'}, "
        f"audio_decisions={'on' if audio_decisions_enabled else 'off'}, "
        f"agents=transport,speaker,media,webcam,thinker)"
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
    if audio_decisions_enabled:
        system_content = f"{system_content}\n\n{AUDIO_EMOTION_GUIDANCE}".strip()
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
    stt, transcriber = _create_asr(body, realtime=admit_turn is not None)

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    audio_turn_analyzer = None
    audio_turn_settings: dict = {}
    transport_agent_ref: list[VisionTransportAgent] = []
    if audio_decisions_enabled:
        audio_decisions_url = str(body.get("audio_decisions_url") or "").strip()
        audio_decisions_backend = str(body.get("audio_decisions_backend") or "").strip()

        async def on_audio_decision_update(update: AudioDecisionUpdate) -> None:
            if transport_agent_ref:
                transport_agent_ref[0].record_voice_emotion(update)
                await transport_agent_ref[0].queue_frame(RTVIServerMessageFrame(data=audio_decision_message(update)))

        analyzer_kwargs: dict = {
            "base_url": audio_decisions_url,
            "context": context,
            "extra_questions": AUDIO_DECISION_QUESTIONS,
            "on_update": on_audio_decision_update,
        }
        raw_fallback = body.get("audio_turn_fallback_secs")
        if raw_fallback not in (None, ""):
            raw_fb = str(raw_fallback).strip().lower()
            analyzer_kwargs["silence_fallback_secs"] = None if raw_fb == "off" else float(raw_fb)
        if body.get("audio_turn_threshold") not in (None, ""):
            analyzer_kwargs["threshold"] = float(body["audio_turn_threshold"])
        if body.get("audio_turn_history_messages") not in (None, ""):
            analyzer_kwargs["history_messages"] = int(body["audio_turn_history_messages"])

        audio_turn_analyzer = create_audio_decision_turn_analyzer(audio_decisions_backend, **analyzer_kwargs)
        audio_turn_settings = {
            "threshold": analyzer_kwargs.get("threshold"),
            "fallback_secs": analyzer_kwargs.get("silence_fallback_secs"),
        }
        logger.info(
            f"Vision Assistant Subagents audio decisions enabled: backend={audio_decisions_backend}, "
            f"url={audio_decisions_url}, threshold={audio_turn_settings['threshold']}, "
            f"silence_fallback={audio_turn_settings['fallback_secs']}s"
        )

    raw_emotion_min = body.get("audio_emotion_min_confidence")
    try:
        audio_emotion_min_confidence = (
            max(0.0, min(1.0, float(raw_emotion_min)))
            if raw_emotion_min not in (None, "") and not isinstance(raw_emotion_min, bool)
            else AUDIO_EMOTION_MIN_CONFIDENCE
        )
    except (TypeError, ValueError):
        audio_emotion_min_confidence = AUDIO_EMOTION_MIN_CONFIDENCE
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
        audio_turn_analyzer=audio_turn_analyzer,
        audio_turn_settings=audio_turn_settings,
        audio_emotion_min_confidence=audio_emotion_min_confidence,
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
    transport_agent_ref.append(transport_agent)
    speaker_agent = SpeakerVisionAgent(
        context=context,
        admit_turn=admit_turn,
        input_generation=transport_agent.realtime_input_generation,
        api_key=api_key,
        base_url=base_url,
        model_id=model_id,
        extra_params=extra_params,
        realtime_session_view=body.get("realtime_session_view") if admit_turn is not None else None,
        media_analysis_prompt_handler=transport_agent.queue_media_analysis_prompt,
        uploaded_attachment_available=transport_agent.has_uploaded_attachment,
        attachment_pending=transport_agent.is_attachment_pending,
        thinking_handler=transport_agent.queue_thinking,
        highres_capture_handler=transport_agent.queue_highres_capture,
        visual_status_provider=transport_agent.current_visual_status,
        camera_on_provider=transport_agent.is_camera_on,
        media_findings_provider=transport_agent.current_media_findings,
        user_turn_handler=transport_agent.on_user_turn_heard,
        decision_config=decision_config,
        fallback_envelope_contract=_agent_prompt_content(prompt_catalog, "SpeakerAgent", "fallback_envelope_contract"),
        fallback_missing_upload_response=_agent_prompt_content(
            prompt_catalog, "SpeakerAgent", "fallback_missing_upload"
        ),
        voice_emotion_provider=transport_agent.consume_voice_emotion if audio_decisions_enabled else None,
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
