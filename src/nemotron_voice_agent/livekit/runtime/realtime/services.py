# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose the native LiveKit stages from the existing service catalog."""

from livekit.agents import NOT_GIVEN, AgentSession
from livekit.plugins import nvidia

from nemotron_voice_agent.livekit.runtime.realtime.asr import RealtimeNvidiaSTT
from nemotron_voice_agent.livekit.runtime.realtime.provider import RealtimeChatModel
from nemotron_voice_agent.livekit.runtime.realtime.tts import RealtimeNvidiaTTS
from nemotron_voice_agent.livekit.runtime.realtime.vad import RealtimeVAD
from nemotron_voice_agent.livekit.shared.config import AgentConfig
from nemotron_voice_agent.livekit.shared.services import SwitchableTTS, api_key


def create_services(
    config: AgentConfig, *, detector: RealtimeVAD | None = None
) -> tuple[AgentSession, RealtimeChatModel, SwitchableTTS]:
    """Use NVIDIA ASR and TTS with independent LiveKit chat streaming.

    Advertise manual flush so LiveKit uses the flush sentinels supported by NVIDIA ASR.
    """
    hosted_asr = config.slot_hosted("asr")
    speech_to_text = RealtimeNvidiaSTT(
        model=config.asr_model,
        function_id=config.asr_function_id,
        language_code=config.asr_language,
        punctuate=config.asr_punctuate,
        inference_mode="streaming",
        server=config.asr_server,
        use_ssl=hosted_asr,
        api_key=api_key(config, "asr"),
        endpointing=nvidia.EndpointingConfig(mode="low_latency") if hosted_asr else None,
    )
    speech_to_text.capabilities.manual_flush = True
    text_to_speech = RealtimeNvidiaTTS(
        voice=config.tts_voice,
        server=config.tts_server,
        use_ssl=config.slot_hosted("tts"),
        language_code=config.tts_language,
        function_id=config.tts_function_id,
        sample_rate=config.tts_sample_rate,
        inference_mode="online",
        api_key=api_key(config, "tts"),
    )
    model = RealtimeChatModel(
        model=config.llm_model,
        base_url=config.llm_base_url,
        api_key=api_key(config, "llm") or "local",
        top_p=config.llm_options.get("top_p", NOT_GIVEN),
        extra_body=config.llm_extra_body,
        _strict_tool_schema=False,
    )
    session = AgentSession(
        vad=detector if detector is not None else RealtimeVAD.load(),
        stt=speech_to_text,
        tts=text_to_speech,
        turn_handling={
            "turn_detection": "manual",
            "interruption": {"enabled": False, "resume_false_interruption": False},
            "preemptive_generation": {"enabled": False},
        },
        aec_warmup_duration=None,
    )
    return session, model, text_to_speech
