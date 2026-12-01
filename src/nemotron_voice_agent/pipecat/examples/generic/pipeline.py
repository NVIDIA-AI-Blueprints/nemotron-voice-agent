# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic cascaded pipeline: NVIDIA STT -> Nemotron LLM -> NVIDIA TTS with function calling.

Uses pipecat's built-in NVIDIA classes:
  - NvidiaSTTService  (Nemotron Streaming ASR)
  - NvidiaLLMService  (NIM-compatible LLM)
  - NvidiaTTSService  (Magpie TTS)

A catalog LLM whose ``base_url`` is ``ws://`` / ``wss://`` swaps in
NvidiaStreamingLLMService and StreamingLLMUserAggregator, which prefill the
user's words while they are still speaking.

NVIDIA ASR speaker diarization is optional.
"""

import asyncio

from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import LLMRunFrame, TTSUpdateSettingsFrame
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMContextAggregatorPair,
)
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.processors.frameworks.rtvi.observer import RTVIObserverParams
from pipecat.runner.types import RunnerArguments
from pipecat.services.nvidia.llm import NvidiaLLMService, NvidiaLLMSettings
from pipecat.services.nvidia.stt import NvidiaSTTService, NvidiaSTTSettings
from pipecat.services.nvidia.tts import NvidiaTTSService, NvidiaTTSSettings
from pipecat.turns.user_start import TranscriptionUserTurnStartStrategy
from pipecat.workers.runner import WorkerRunner

import nemotron_voice_agent.pipecat.runtime.examples_registry as examples_registry
from nemotron_voice_agent.pipecat.examples.generic.silent_reply import AddressedReplyMixin, SilentReplyFilter
from nemotron_voice_agent.pipecat.examples.generic.tools import TOOL_HANDLERS, build_tools_schema
from nemotron_voice_agent.pipecat.runtime.tracing import IS_TRACING_ENABLED
from nemotron_voice_agent.pipecat.runtime.utils import (
    is_nvcf,
    is_streaming_llm_url,
    load_ipa_dictionary,
    load_prompt_catalog,
    load_service_entry,
    load_service_entry_by_id,
    normalize_lang_code,
    nvidia_api_key,
    parse_env_float,
    parse_env_int,
    parse_json_dict,
    resolve_prompt,
    resolve_tools_available,
)
from nemotron_voice_agent.pipecat.shared.activity_check import create_activity_check_processor
from nemotron_voice_agent.pipecat.shared.audio_recorder import create_audio_recorder
from nemotron_voice_agent.pipecat.shared.nemotron_speech_text_filter import nemotron_speech_text_transform
from nemotron_voice_agent.pipecat.shared.nvidia_streaming_llm import (
    NvidiaStreamingLLMService,
    StreamingLLMUserAggregator,
)
from nemotron_voice_agent.pipecat.shared.nvidia_transcribe_stt import NvidiaTranscribeSTTService
from nemotron_voice_agent.pipecat.shared.pipeline_utils import (
    add_realtime_client_tools,
    apply_pinned_prompt_summary,
    bind_realtime_client_tool_context,
    build_context_messages,
    build_pipeline_params,
    build_user_aggregator_params,
    create_transport,
    latency_metric_group,
    realtime_client_tools_enabled,
    realtime_tool_result_processors,
    register_session_start_handlers,
    runner_protocol,
    turn_taking_latency_secs,
    with_realtime_observers,
)
from nemotron_voice_agent.pipecat.shared.speaker import (
    SpeakerDiarizationProcessor,
    finalized_turn_payloads,
    forward_speaker_events,
    resolve_asr_speaker_support,
    send_rtvi_payloads,
    speaker_diarization_enabled,
)

load_dotenv(override=True)
CHAT_HISTORY_RECENT_TURNS = parse_env_int("CHAT_HISTORY_RECENT_TURNS", 10)


class AddressedNvidiaLLMService(AddressedReplyMixin, NvidiaLLMService):
    """NvidiaLLMService that asks spoken turns for the multi-speaker JSON reply."""


class AddressedNvidiaStreamingLLMService(AddressedReplyMixin, NvidiaStreamingLLMService):
    """NvidiaStreamingLLMService that asks spoken turns for the multi-speaker JSON reply."""


GENERIC_INTRO_PROMPT = "Greet the user warmly, introduce yourself, and ask how you can help."
MULTI_SPEAKER_INTRO_PROMPT = "Nemotron, greet the user warmly, introduce yourself, and ask how you can help."


def session_intro_prompt(multi_speaker_support: bool) -> str:
    """Return the greeting request for this session.

    A multi-speaker session speaks only when the latest line says Nemotron or
    assistant, so its greeting request has to say the name.
    """
    if multi_speaker_support:
        return MULTI_SPEAKER_INTRO_PROMPT
    return GENERIC_INTRO_PROMPT


async def bot(runner_args: RunnerArguments) -> None:
    """Build and run the NVIDIA cascaded pipeline for a single session."""
    transport = await create_transport(runner_args)
    body = runner_args.body if isinstance(runner_args.body, dict) else {}
    welcome_enabled = examples_registry.welcome_message_enabled(body.get("pipeline_mode", ""))
    prompt_key, base_system_content = resolve_prompt(
        __file__,
        body.get("prompt_content", ""),
        body.get("prompt_key", ""),
    )
    prompt_entry = load_prompt_catalog(__file__).get(prompt_key)
    prompt_entry = prompt_entry if isinstance(prompt_entry, dict) else {}
    multi_speaker_support = prompt_entry.get("multi_speaker_support") is True
    logger.info(f"Starting generic cascaded pipeline (prompt={prompt_key}, tools={list(TOOL_HANDLERS)})")
    default_llm = load_service_entry("llm", "")
    default_tts = load_service_entry("tts", "")
    default_asr = load_service_entry("asr", "")
    asr_entry = load_service_entry_by_id("asr", body["asr_id"]) if body.get("asr_id") else default_asr
    transcribe_asr = asr_entry.get("asr_type") == "transcribe"

    asr_server = body.get("asr_server", "") or default_asr.get("server", "grpc.nvcf.nvidia.com:443")
    asr_ssl = is_nvcf(asr_server)
    asr_kwargs: dict = {
        "api_key": nvidia_api_key(),
        "server": asr_server,
        "use_ssl": asr_ssl,
    }
    asr_function_id = body.get("asr_function_id", "") or default_asr.get("function_id", "")
    asr_model = body.get("asr_model", "") or default_asr.get("model", "")
    asr_language_code = body.get("asr_language_code", "") or default_asr.get("language_code", "")
    asr_automatic_punctuation = str(body.get("asr_automatic_punctuation", "true")).lower() != "false"
    if asr_function_id or asr_model:
        asr_kwargs["model_function_map"] = {
            "function_id": asr_function_id,
            "model_name": asr_model or "custom-asr",
        }
    asr_kwargs["settings"] = NvidiaSTTSettings(automatic_punctuation=asr_automatic_punctuation)
    if asr_language_code:
        asr_kwargs["settings"].language = asr_language_code
    speaker_processor = None
    if speaker_diarization_enabled(body, default_asr=default_asr, asr_model=asr_model, asr_server=asr_server):
        asr_kwargs["settings"].speaker_diarization = True
        asr_kwargs["settings"].word_time_offsets = True
        _, max_speakers = resolve_asr_speaker_support(body, default_asr)
        if max_speakers:
            asr_kwargs["settings"].diarization_max_speakers = max_speakers
        speaker_processor = SpeakerDiarizationProcessor(multi_speaker_support=multi_speaker_support)
        logger.info(
            f"Speaker diarization enabled: max_speakers={max_speakers or '(default)'}, "
            f"multi_speaker_support={multi_speaker_support}"
        )
    if transcribe_asr:
        stt = NvidiaTranscribeSTTService(
            base_url=asr_server,
            settings=NvidiaTranscribeSTTService.Settings(
                model=asr_model,
                language=body.get("asr_language_code", "") or asr_entry.get("language_code", "") or None,
                prompt=asr_entry.get("transcription_prompt") or None,
            ),
        )
    else:
        stt = NvidiaSTTService(**asr_kwargs, stop_history=320)
    logger.info(
        f"ASR: server={asr_server}, ssl={asr_ssl}, function_id={asr_function_id or '(default)'}, "
        f"language={asr_language_code or '(default)'}, punctuation={asr_automatic_punctuation}"
    )

    model_id = body.get("model_id", "") or default_llm.get("model_id", "nvidia/nemotron-3.5-lightning-30b-a3b")
    base_url = body.get("base_url", "") or default_llm.get("base_url", "https://integrate.api.nvidia.com/v1")
    system_prompt = body.get("system_prompt", "") or default_llm.get("system_prompt", "")
    extra_params = parse_json_dict(
        body.get("extra_params", "") or default_llm.get("extra_params", ""),
        label="extra_params",
    )

    raw_temperature = body.get("temperature", "")
    if raw_temperature in ("", None):
        raw_temperature = prompt_entry.get("temperature", "")
    if raw_temperature in ("", None):
        raw_temperature = default_llm.get("temperature", "")
    llm_temperature = None
    if raw_temperature not in ("", None):
        try:
            llm_temperature = float(raw_temperature)
        except (TypeError, ValueError):
            logger.warning(f"Ignoring invalid temperature={raw_temperature!r}")

    llm_settings = NvidiaLLMSettings(model=model_id)
    max_tokens = body.get("max_tokens", "") or default_llm.get("max_tokens", "")
    if max_tokens not in ("", None):
        try:
            llm_settings.max_tokens = int(max_tokens)
        except (TypeError, ValueError):
            logger.warning(f"Ignoring invalid max_tokens={max_tokens!r}")
    if llm_temperature is not None:
        llm_settings.temperature = llm_temperature
    if extra_params:
        llm_settings.extra = extra_params
    temperature = extra_params.get("temperature", llm_temperature)
    logger.info(
        f"LLM: model={model_id}, base_url={base_url}, "
        f"system_prompt={'<' + system_prompt + '>' if system_prompt else '(none)'}, "
        f"temperature={'(default)' if temperature is None else temperature}, "
        f"extra_params={extra_params or '(none)'}"
    )
    streaming = is_streaming_llm_url(base_url)
    client_tools_enabled = realtime_client_tools_enabled(transport)
    if streaming and client_tools_enabled:
        raise ValueError("Realtime client tools need an HTTP LLM endpoint; the streaming-input LLM is not supported")
    if client_tools_enabled:
        from nemotron_voice_agent.pipecat.runtime.gateways.realtime.llm import RealtimeNvidiaLLMService

        llm_service = RealtimeNvidiaLLMService
    elif multi_speaker_support:
        llm_service = AddressedNvidiaStreamingLLMService if streaming else AddressedNvidiaLLMService
    else:
        llm_service = NvidiaStreamingLLMService if streaming else NvidiaLLMService
    llm_kwargs: dict = {}
    if runner_protocol(runner_args) == "realtime" and not streaming:
        # A Realtime client waits for the response, so a request the endpoint never answers must not hang it:
        # re-issue it once when it yields nothing in time. RTVI sessions keep Pipecat's defaults.
        llm_kwargs = {
            "retry_on_timeout": True,
            "retry_timeout_secs": parse_env_float("REALTIME_LLM_RETRY_TIMEOUT_SECS", 15.0, min_value=1.0),
        }
    llm = llm_service(
        api_key=nvidia_api_key(),
        base_url=base_url,
        settings=llm_settings,
        **llm_kwargs,
    )

    tools_schema = None
    registered_tools: list[str] = []
    tool_choice = body.get("tool_choice", "auto") or "auto"
    tools_available = resolve_tools_available(__file__, prompt_key)
    tools_schema, registered_tools = build_tools_schema(__file__, tools_available)
    if tools_schema is not None:
        for name in registered_tools:
            llm.register_function(name, TOOL_HANDLERS[name])
            logger.info(f"Registered tool handler: {name}")
    else:
        logger.info(f"Tool calling disabled for prompt_key={prompt_key!r} (no tools_available in prompts.yaml)")
    tools_schema = add_realtime_client_tools(llm, transport, tools_schema, trusted_tool_names=registered_tools)
    tools_enabled = tools_schema is not None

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
    tts_language_code = body.get("tts_language_code", "") or default_tts.get("language_code", "")
    if tts_language_code:
        tts_language_code = normalize_lang_code(tts_language_code)
    custom_dictionary = load_ipa_dictionary()

    tts_settings_kwargs: dict = {"voice": tts_voice}
    if tts_synthesis_mode:
        tts_settings_kwargs["synthesis_mode"] = tts_synthesis_mode
    if tts_language_code:
        tts_settings_kwargs["language"] = tts_language_code
    tts_kwargs: dict = {
        "api_key": nvidia_api_key(),
        "server": tts_server,
        "settings": NvidiaTTSSettings(**tts_settings_kwargs),
        "use_ssl": tts_ssl,
        "text_transforms": [("*", nemotron_speech_text_transform)],
        "custom_dictionary": custom_dictionary,
    }
    if tts_function_id or tts_model:
        tts_kwargs["model_function_map"] = {
            "function_id": tts_function_id,
            "model_name": tts_model,
        }
    if tts_zero_shot_audio_prompt_file:
        tts_kwargs["zero_shot_audio_prompt_file"] = tts_zero_shot_audio_prompt_file
    tts = NvidiaTTSService(**tts_kwargs)

    logger.info(
        f"TTS: server={tts_server}, ssl={tts_ssl}, voice={tts_voice}, "
        f"model={tts_model or '(pipecat default)'}, function_id={tts_function_id or '(pipecat default)'}, "
        f"synthesis_mode={tts_synthesis_mode or '(pipecat default)'}, "
        f"language={tts_language_code or '(pipecat default)'}, "
        f"zero_shot_audio_prompt_file={tts_zero_shot_audio_prompt_file or '(none)'}, "
        f"text_transforms=[nemotron_speech_text_transform]"
    )

    messages = build_context_messages(base_system_content, system_prompt)

    if tools_enabled:
        context = LLMContext(messages, tools=tools_schema, tool_choice=tool_choice)
    else:
        context = LLMContext(messages)
    bind_realtime_client_tool_context(transport, context)
    preserve_prompt_messages = len(messages)
    user_params = build_user_aggregator_params(
        welcome_enabled, vad_only=transcribe_asr, vad_stop_secs=asr_entry.get("vad_stop_secs", 0.5)
    )
    if speaker_processor and not multi_speaker_support:
        user_params.user_turn_strategies.start = [TranscriptionUserTurnStartStrategy(use_interim=False)]
    if streaming:
        user_aggregator = StreamingLLMUserAggregator(context, params=user_params)
        assistant_aggregator = LLMAssistantAggregator(context)
    else:
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context, user_params=user_params)
    if speaker_processor and not multi_speaker_support:
        logger.info("Barge-in: final transcript from latched speaker only")
    logger.info(
        f"Chat history summarization enabled: recent_turns={CHAT_HISTORY_RECENT_TURNS}, "
        f"preserve_prompt_messages={preserve_prompt_messages}"
    )

    audio_recorder = create_audio_recorder()

    async def queue_activity_llm_run() -> None:
        await task.queue_frame(LLMRunFrame())

    activity_check = create_activity_check_processor(
        examples_registry.activity_check_config(body.get("pipeline_mode", "generic-assistant")),
        context=context,
        queue_llm_run=queue_activity_llm_run,
        instruction_role="user",
    )
    logger.info(f"Proactive activity checks: {'enabled' if activity_check else 'disabled'}")

    silent_reply_filter = SilentReplyFilter() if speaker_processor and multi_speaker_support else None

    pipeline = Pipeline(
        [
            transport.input(),
            *audio_recorder.inputs,
            stt,
            *([speaker_processor] if speaker_processor else []),
            user_aggregator,
            llm,
            *realtime_tool_result_processors(transport),
            *([silent_reply_filter] if silent_reply_filter else []),
            tts,
            *audio_recorder.outputs,
            transport.output(),
            *([activity_check] if activity_check else []),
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
                llm=llm,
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
        rtvi_observer_params=(
            RTVIObserverParams(ignored_sources=[stt, speaker_processor]) if speaker_processor else None
        ),
        enable_tracing=IS_TRACING_ENABLED,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
        setup_timeout_secs=120.0,
    )

    if speaker_processor:
        forward_speaker_events(speaker_processor, task)

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        await send_rtvi_payloads(task, finalized_turn_payloads(speaker_processor, message))

    async def _on_session_start() -> None:
        await audio_recorder.start_recording()
        if activity_check:
            activity_check.start()

    register_session_start_handlers(
        transport=transport,
        task=task,
        context=context,
        runner_args=runner_args,
        intro_prompt=session_intro_prompt(multi_speaker_support),
        on_start=_on_session_start,
        welcome_enabled=welcome_enabled,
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
        await task.queue_frame(
            TTSUpdateSettingsFrame(
                delta=NvidiaTTSSettings(**settings_kwargs),
                service=tts,
            )
        )
        logger.info(f"Voice switched → {voice_id}, language={settings_kwargs.get('language', '(unchanged)')}")

    @task.rtvi.event_handler("on_client_message")
    async def on_client_message(rtvi, message):
        payload = message.data if isinstance(message.data, dict) else {}
        if message.type == "set-voice":
            await _apply_set_voice(payload)

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(task)
    await runner.run()
