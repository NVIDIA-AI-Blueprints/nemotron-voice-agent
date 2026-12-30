# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multilingual cascaded pipeline: NVIDIA STT -> Nemotron LLM -> Magpie TTS.

The session is locked to a single language for the whole connection (selected in
the UI, defaulting to ``default_session_language`` in ``examples_registry.yaml``):
the ASR, the TTS voice, and the LLM all operate in that one language. The LLM
replies with plain spoken text, kept on-language by the fixed-session prompt
addon plus a per-turn reminder.
"""

import asyncio

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import TTSUpdateSettingsFrame
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.runner.types import RunnerArguments, WebSocketRunnerArguments
from pipecat.services.nvidia.llm import NvidiaLLMService, NvidiaLLMSettings
from pipecat.services.nvidia.stt import NvidiaSTTSettings
from pipecat.services.nvidia.tts import NvidiaTTSService, NvidiaTTSSettings
from pipecat.turns.user_start.vad_user_turn_start_strategy import VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

import nemotron_voice_agent.pipecat.runtime.examples_registry as examples_registry
from nemotron_voice_agent.pipecat.examples.multilingual.multilingual_processor import (
    FIXED_SESSION_GREETING_TRIGGER,
    FIXED_SESSION_LANGUAGE_ADDON_KEY,
    PerTurnReminderProcessor,
    build_reminder,
    describe_language,
    get_lang_codes,
    with_reasoning,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.batched_stt import RealtimeBatchedNvidiaSTTService
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.client_tools import RealtimeToolResultPolicy
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.llm import RealtimeNvidiaLLMService
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.session import apply_realtime_generation_settings
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transcribe_stt import RealtimeNvidiaTranscribeSTTService
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transport import (
    bind_realtime_synthesis,
    bind_realtime_user_input,
    realtime_assistant_aggregator,
    realtime_client_tools,
    realtime_reasoning_sink,
    realtime_tool_turn_gate,
)
from nemotron_voice_agent.pipecat.runtime.tracing import IS_TRACING_ENABLED
from nemotron_voice_agent.pipecat.runtime.utils import (
    is_nvcf,
    load_ipa_dictionary,
    load_prompt_catalog,
    load_service_entry,
    load_service_entry_by_id,
    normalize_lang_code,
    nvidia_api_key,
    parse_env_bool,
    parse_env_float,
    parse_env_int,
    parse_json_dict,
    render_prompt_addon,
    resolve_prompt,
)
from nemotron_voice_agent.pipecat.shared.audio_recorder import create_audio_recorder
from nemotron_voice_agent.pipecat.shared.batched_stt import BatchedNvidiaSTTService
from nemotron_voice_agent.pipecat.shared.nemotron_speech_text_filter import nemotron_speech_text_transform
from nemotron_voice_agent.pipecat.shared.nvidia_transcribe_stt import NvidiaTranscribeSTTService
from nemotron_voice_agent.pipecat.shared.pipeline_utils import (
    apply_pinned_prompt_summary,
    build_context_messages,
    build_pipeline_params,
    build_smart_turn_stop_strategies,
    build_user_mute_strategies,
    create_transport,
    latency_metric_group,
    register_session_start_handlers,
    turn_taking_latency_secs,
    with_realtime_observers,
)
from nemotron_voice_agent.pipecat.shared.prewarm import (
    prewarm_asr,
    prewarm_tts,
    resolve_voice_for_language,
    validate_llm_session_language,
)

load_dotenv(override=False)
CHAT_HISTORY_RECENT_TURNS = parse_env_int("CHAT_HISTORY_RECENT_TURNS", 10)
DEFAULT_SESSION_LANGUAGE = "de-DE"


def _is_eval_transport(runner_args: RunnerArguments) -> bool:
    """Return whether the pipeline is running through Pipecat's eval transport."""
    cli_transport = str(getattr(getattr(runner_args, "cli_args", None), "transport", "") or "").strip().lower()
    return cli_transport == "eval" or (
        isinstance(runner_args, WebSocketRunnerArguments) and getattr(runner_args, "transport_type", "") == "eval"
    )


def _build_multilingual_user_aggregator_params(
    welcome_enabled: bool, *, vad_only: bool = False, vad_stop_secs: float = 0.5
) -> LLMUserAggregatorParams:
    """Use VAD-only turn starts so interim ASR text does not start a user turn."""
    if not vad_only and not parse_env_bool("USE_SILERO_VAD_TURN_DETECTION", default=False):
        return LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            user_mute_strategies=build_user_mute_strategies(welcome_enabled),
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy()],
                stop=build_smart_turn_stop_strategies(),
            ),
        )

    stop_secs = parse_env_float("SILERO_VAD_STOP_SECS", vad_stop_secs, min_value=0.0)
    return LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=stop_secs)),
        user_mute_strategies=build_user_mute_strategies(welcome_enabled),
        user_turn_strategies=UserTurnStrategies(
            start=[VADUserTurnStartStrategy()],
            stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.0)],
        ),
    )


async def _prepare_session_language_codes(
    runner_args: RunnerArguments,
    *,
    tts_server: str,
    tts_voice: str,
    tts_function_id: str,
    tts_model: str,
    asr_server: str,
    asr_model: str,
    asr_function_id: str,
    llm_supported_languages=None,
    asr_supported_languages=None,
) -> str:
    """Prewarm speech services and return UI language codes when startup should probe them."""
    if _is_eval_transport(runner_args):
        logger.info("Skipping ASR/TTS service prewarm for eval transport startup")
        return ""

    prewarm_tasks = [
        asyncio.to_thread(prewarm_tts, tts_server, tts_voice, tts_function_id, tts_model),
    ]
    if asr_supported_languages is None:
        prewarm_tasks.insert(0, asyncio.to_thread(prewarm_asr, asr_server, asr_model, asr_function_id))
    await asyncio.gather(*prewarm_tasks)
    language_catalog_kwargs = {
        "asr_server": asr_server,
        "asr_model": asr_model,
        "asr_function_id": asr_function_id,
        "tts_server": tts_server,
        "tts_voice_id": tts_voice,
        "tts_function_id": tts_function_id,
        "tts_model": tts_model,
    }
    if llm_supported_languages is not None:
        language_catalog_kwargs["llm_supported_languages"] = llm_supported_languages
    if asr_supported_languages is not None:
        language_catalog_kwargs["asr_supported_languages"] = asr_supported_languages
    return get_lang_codes(**language_catalog_kwargs)


def _resolve_llm_supported_languages(body: dict, default_llm: dict):
    """Return selected LLM capabilities, rejecting unknown built-in selections."""
    selected_llm_id = str(body.get("llm_id", "") or "")
    custom_llm = selected_llm_id.startswith("custom-") or (not selected_llm_id and bool(body.get("model_id")))
    if custom_llm:
        return None
    if not selected_llm_id:
        return default_llm.get("supported_languages")

    selected_llm_entry = load_service_entry_by_id("llm", selected_llm_id)
    if not selected_llm_entry:
        raise ValueError(f"Unknown built-in LLM selection: {selected_llm_id}")
    return selected_llm_entry.get("supported_languages")


async def bot(runner_args: RunnerArguments) -> None:
    """Build and run the multilingual NVIDIA cascaded pipeline for a single session."""
    transport = await create_transport(runner_args)
    client_tools = realtime_client_tools(transport)
    admit_turn = realtime_tool_turn_gate(transport)
    body = runner_args.body if isinstance(runner_args.body, dict) else {}
    welcome_enabled = examples_registry.welcome_message_enabled(body.get("pipeline_mode", ""))
    prompt_key, base_system_content = resolve_prompt(
        __file__,
        body.get("prompt_content", ""),
        body.get("prompt_key", ""),
    )
    logger.info(f"Starting multilingual cascaded pipeline (prompt={prompt_key})")
    default_llm = load_service_entry("llm", "")
    default_tts = load_service_entry("tts", "")
    default_asr = load_service_entry("asr", "")
    asr_entry = (load_service_entry_by_id("asr", body["asr_id"]) if body.get("asr_id") else {}) or default_asr
    transcribe_asr = asr_entry.get("asr_type") == "transcribe"
    asr_supported_languages = asr_entry.get("supported_languages", []) if transcribe_asr else None
    llm_supported_languages = _resolve_llm_supported_languages(body, default_llm)

    asr_server = body.get("asr_server", "") or asr_entry.get("server", "grpc.nvcf.nvidia.com:443")
    asr_ssl = is_nvcf(asr_server)
    asr_kwargs: dict = {
        "api_key": nvidia_api_key(),
        "server": asr_server,
        "use_ssl": asr_ssl,
    }
    raw_asr_function_id = body.get("asr_function_id")
    asr_function_id = str(raw_asr_function_id) if raw_asr_function_id is not None else asr_entry.get("function_id", "")
    asr_model = body.get("asr_model", "") or asr_entry.get("model", "")
    # A fixed session uses the caller or registry locale, not the ASR catalog default.
    asr_language_code = body.get("asr_language_code", "")
    asr_automatic_punctuation = str(body.get("asr_automatic_punctuation", "true")).lower() != "false"
    if not asr_language_code or asr_language_code.strip().lower() == "auto":
        registry_language = examples_registry.default_session_language(body.get("pipeline_mode", ""))
        asr_language_code = registry_language or DEFAULT_SESSION_LANGUAGE
    fixed_session_language = normalize_lang_code(asr_language_code)
    validate_llm_session_language(fixed_session_language, llm_supported_languages)
    if asr_function_id or asr_model:
        asr_kwargs["model_function_map"] = {
            "function_id": asr_function_id,
            "model_name": asr_model or "custom-asr",
        }
    asr_kwargs["settings"] = NvidiaSTTSettings(automatic_punctuation=asr_automatic_punctuation)
    if fixed_session_language:
        asr_kwargs["settings"].language = fixed_session_language
    if transcribe_asr:
        transcribe_stt = RealtimeNvidiaTranscribeSTTService if admit_turn is not None else NvidiaTranscribeSTTService
        stt = transcribe_stt(
            base_url=asr_server,
            settings=NvidiaTranscribeSTTService.Settings(model=asr_model, language=fixed_session_language),
        )
    else:
        streaming_stt = RealtimeBatchedNvidiaSTTService if admit_turn is not None else BatchedNvidiaSTTService
        stt = streaming_stt(**asr_kwargs, stop_history=320, batch_ms=160)
    logger.info(
        f"ASR: server={asr_server}, ssl={asr_ssl}, function_id={asr_function_id or '(default)'}, "
        f"language={fixed_session_language}, punctuation={asr_automatic_punctuation}"
    )

    tts_server = body.get("tts_server", "") or default_tts.get("server", "grpc.nvcf.nvidia.com:443")
    tts_ssl = is_nvcf(tts_server)
    tts_voice = body.get("tts_voice_id", "") or default_tts.get("voice_id", "")
    raw_tts_function_id = body.get("tts_function_id")
    tts_function_id = (
        str(raw_tts_function_id) if raw_tts_function_id is not None else default_tts.get("function_id", "")
    )
    tts_model = body.get("tts_model", "") or default_tts.get("model", "")
    lang_codes = await _prepare_session_language_codes(
        runner_args,
        tts_server=tts_server,
        tts_voice=tts_voice,
        tts_function_id=tts_function_id,
        tts_model=tts_model,
        asr_server=asr_server,
        asr_model=asr_model,
        asr_function_id=asr_function_id,
        llm_supported_languages=llm_supported_languages,
        asr_supported_languages=asr_supported_languages,
    )

    model_id = body.get("model_id", "") or default_llm.get("model_id", "nvidia/nemotron-3.5-lightning-30b-a3b")
    base_url = body.get("base_url", "") or default_llm.get("base_url", "https://integrate.api.nvidia.com/v1")
    system_prompt = body.get("system_prompt", "") or default_llm.get("system_prompt", "")
    base_extra = parse_json_dict(
        body.get("extra_params", "") or default_llm.get("extra_params", ""),
        label="extra_params",
    )

    raw_temperature = body.get("temperature", "")
    if raw_temperature in ("", None):
        raw_temperature = default_llm.get("temperature", "")
    llm_temperature = float(raw_temperature) if raw_temperature not in ("", None) else None

    llm_settings = NvidiaLLMSettings(model=model_id)
    if base_extra:
        llm_settings.extra = base_extra
    if llm_temperature is not None:
        llm_settings.temperature = llm_temperature
    apply_realtime_generation_settings(llm_settings, body.get("realtime_session_view"))
    temperature = llm_settings.extra.get("temperature", llm_temperature)

    logger.info(
        f"LLM: model={model_id}, base_url={base_url}, "
        f"system_prompt={'<' + system_prompt + '>' if system_prompt else '(none)'}, "
        f"temperature={'(default)' if temperature is None else temperature}, "
        f"extra_params={llm_settings.extra or '(none)'}"
    )

    llm_service = RealtimeNvidiaLLMService if admit_turn is not None else NvidiaLLMService
    llm_kwargs = (
        {
            "admit_turn": admit_turn,
            "parallel_tool_calls": body.get("parallel_tool_calls"),
            "emit_reasoning": realtime_reasoning_sink(transport),
        }
        if admit_turn is not None
        else {}
    )
    llm = llm_service(
        api_key=nvidia_api_key(),
        base_url=base_url,
        settings=llm_settings,
        **llm_kwargs,
    )

    summary_extra = with_reasoning(base_extra, True)
    summary_llm_settings = NvidiaLLMSettings(model=model_id)
    if summary_extra:
        summary_llm_settings.extra = summary_extra
    if llm_temperature is not None:
        summary_llm_settings.temperature = llm_temperature
    summary_llm = NvidiaLLMService(
        api_key=nvidia_api_key(),
        base_url=base_url,
        settings=summary_llm_settings,
    )

    custom_dictionary = load_ipa_dictionary()
    tts_synthesis_mode = body.get("tts_synthesis_mode", "") or default_tts.get("synthesis_mode", "")
    tts_zero_shot_audio_prompt_file = body.get("tts_zero_shot_audio_prompt_file", "") or default_tts.get(
        "zero_shot_audio_prompt_file", ""
    )
    tts_settings_kwargs: dict = {"voice": tts_voice}
    if tts_synthesis_mode:
        tts_settings_kwargs["synthesis_mode"] = tts_synthesis_mode
    if fixed_session_language:
        tts_settings_kwargs["language"] = fixed_session_language
        resolved_voice = resolve_voice_for_language(
            fixed_session_language,
            tts_voice,
            server=tts_server,
            function_id=tts_function_id,
            model=tts_model,
        )
        if resolved_voice:
            tts_voice = resolved_voice
            tts_settings_kwargs["voice"] = resolved_voice

    tts_kwargs: dict = {
        "api_key": nvidia_api_key(),
        "server": tts_server,
        "settings": NvidiaTTSSettings(**tts_settings_kwargs),
        "use_ssl": tts_ssl,
        "text_transforms": [("*", nemotron_speech_text_transform)],
        "custom_dictionary": custom_dictionary,
    }
    if admit_turn is not None:
        tts_kwargs["stop_frame_timeout_s"] = parse_env_float("TTS_STOP_FRAME_TIMEOUT_S", 3.0, min_value=1.0)
    if tts_function_id or tts_model:
        tts_kwargs["model_function_map"] = {
            "function_id": tts_function_id,
            "model_name": tts_model,
        }
    if tts_zero_shot_audio_prompt_file:
        tts_kwargs["zero_shot_audio_prompt_file"] = tts_zero_shot_audio_prompt_file
    tts = NvidiaTTSService(**tts_kwargs)
    bind_realtime_synthesis(transport, tts)

    logger.info(
        f"TTS: server={tts_server}, ssl={tts_ssl}, voice={tts_voice}, "
        f"model={tts_model or '(pipecat default)'}, function_id={tts_function_id or '(pipecat default)'}, "
        f"synthesis_mode={tts_synthesis_mode or '(pipecat default)'}, "
        f"zero_shot_audio_prompt_file={tts_zero_shot_audio_prompt_file or '(none)'}, "
        f"lang_codes={lang_codes or '(no voices discovered)'}, "
        f"text_transforms=[nemotron_speech_text_transform]"
    )

    prompt_catalog = load_prompt_catalog(__file__)
    base_system_content = render_prompt_addon(
        base_system_content,
        prompt_catalog,
        FIXED_SESSION_LANGUAGE_ADDON_KEY,
        {"fixed_language_name": describe_language(fixed_session_language)},
    )

    messages = build_context_messages(base_system_content, system_prompt)
    if client_tools:
        tools_schema = await client_tools.configure(llm, None)
        context = LLMContext(messages, tools=tools_schema, tool_choice=body.get("tool_choice", "auto") or "auto")
    else:
        context = LLMContext(messages)
    preserve_prompt_messages = len(messages)

    user_params = await asyncio.to_thread(
        _build_multilingual_user_aggregator_params,
        welcome_enabled,
        vad_only=transcribe_asr,
        vad_stop_secs=asr_entry.get("vad_stop_secs", 0.5),
    )
    if history := realtime_assistant_aggregator(transport, context):
        user_aggregator = LLMUserAggregator(context, params=user_params)
        assistant_aggregator = history
    else:
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context, user_params=user_params)
    bind_realtime_user_input(transport, user_aggregator, streaming_asr=not transcribe_asr)
    logger.info(
        f"Chat history summarization enabled: recent_turns={CHAT_HISTORY_RECENT_TURNS}, "
        f"preserve_prompt_messages={preserve_prompt_messages}"
    )

    reminder_processor = PerTurnReminderProcessor(build_reminder(fixed_session_language))

    audio_recorder = create_audio_recorder()

    pipeline = Pipeline(
        [
            transport.input(),
            *audio_recorder.inputs,
            stt,
            user_aggregator,
            reminder_processor,
            llm,
            *([RealtimeToolResultPolicy(client_tools, assistant_aggregator)] if client_tools else []),
            tts,
            *audio_recorder.outputs,
            transport.output(),
            *audio_recorder.after,
            assistant_aggregator,
        ]
    )

    latency_observer = UserBotLatencyObserver()
    latency_turn = 1
    latest_latency: float | None = None
    summary_lock = asyncio.Lock()

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message):
        async with summary_lock:
            await apply_pinned_prompt_summary(
                context=context,
                llm=summary_llm,
                preserve_prompt_messages=preserve_prompt_messages,
                recent_turns=CHAT_HISTORY_RECENT_TURNS,
                summary_system_prompt=system_prompt,
            )

    @latency_observer.event_handler("on_first_bot_speech_latency")
    async def on_first_bot_speech(observer, latency):
        logger.info(f"First bot speech latency: {latency:.3f}s")
        await task.queue_frame(
            RTVIServerMessageFrame(
                data={
                    "type": "user-bot-latency",
                    "latency": round(latency, 3),
                    "first": True,
                }
            )
        )

    @latency_observer.event_handler("on_latency_measured")
    async def on_latency(observer, latency):
        nonlocal latest_latency
        latest_latency = latency
        logger.info(f"User→Bot latency: {latency:.3f}s")
        await task.queue_frame(
            RTVIServerMessageFrame(
                data={
                    "type": "user-bot-latency",
                    "latency": round(latency, 3),
                    "first": False,
                }
            )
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

    task = PipelineWorker(
        pipeline,
        params=build_pipeline_params(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        observers=with_realtime_observers(latency_observer, transport=transport),
        enable_tracing=IS_TRACING_ENABLED,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
        setup_timeout_secs=120.0,
    )

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        await task.queue_frame(
            RTVIServerMessageFrame(
                data={
                    "type": "user-turn-finalized",
                    "timestamp": getattr(message, "timestamp", None),
                    "transcript": getattr(message, "content", None),
                    "user_id": getattr(message, "user_id", None),
                }
            )
        )

    async def _on_session_start() -> None:
        await audio_recorder.start_recording()

    register_session_start_handlers(
        transport=transport,
        task=task,
        context=context,
        runner_args=runner_args,
        intro_prompt=FIXED_SESSION_GREETING_TRIGGER,
        on_start=_on_session_start,
        welcome_enabled=welcome_enabled,
    )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await task.cancel()

    @task.rtvi.event_handler("on_client_message")
    async def on_client_message(rtvi, message):
        payload = message.data if isinstance(message.data, dict) else {}
        if message.type == "set-voice":
            voice_id = payload.get("voice_id", "")
            language = payload.get("language", "")
            if not voice_id:
                return
            settings_kwargs: dict = {"voice": voice_id}
            if language:
                settings_kwargs["language"] = normalize_lang_code(language)
            await task.queue_frame(
                TTSUpdateSettingsFrame(
                    delta=NvidiaTTSSettings(**settings_kwargs),
                    service=tts,
                )
            )
            logger.info(f"Voice switched → {voice_id}, language={settings_kwargs.get('language', '(unchanged)')}")

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(task)
    await runner.run()
