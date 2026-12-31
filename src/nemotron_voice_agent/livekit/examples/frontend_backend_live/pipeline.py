# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the native LiveKit pipeline for Café rooms and direct Live sessions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from livekit.agents import NOT_GIVEN, AgentSession, TurnHandlingOptions
from livekit.plugins import nvidia, openai, silero
from openai import AsyncOpenAI

from nemotron_voice_agent.core.delegation_contract import DelegationPort
from nemotron_voice_agent.core.fbl_prompts import Prompts, load_prompts
from nemotron_voice_agent.livekit.shared.audio_decision import DialogDCNTurnDetector
from nemotron_voice_agent.livekit.shared.config import AgentConfig
from nemotron_voice_agent.livekit.shared.services import SwitchableTTS, api_key

from .completions import Completions
from .frontend import Frontend

if TYPE_CHECKING:
    from nemotron_voice_agent.core.fbl_decision_models import AudioDecisionEndpoint


def build_stt(cfg: AgentConfig) -> nvidia.STT:
    """Build streaming ASR with low-latency endpointing on NVIDIA Cloud."""
    hosted = cfg.slot_hosted("asr")
    return nvidia.STT(
        model=cfg.asr_model,
        function_id=cfg.asr_function_id,
        language_code=cfg.asr_language,
        punctuate=cfg.asr_punctuate,
        inference_mode="streaming",
        server=cfg.asr_server,
        use_ssl=hosted,
        api_key=api_key(cfg, "asr"),
        endpointing=nvidia.EndpointingConfig(mode="low_latency") if hosted else None,
    )


def build_tts(cfg: AgentConfig, voice: str | None = None) -> SwitchableTTS:
    """Build streaming TTS using the session's selected voice."""
    return SwitchableTTS(
        server=cfg.tts_server,
        use_ssl=cfg.slot_hosted("tts"),
        voice=voice or cfg.tts_voice,
        function_id=cfg.tts_function_id,
        language_code=cfg.tts_language,
        sample_rate=cfg.tts_sample_rate,
        inference_mode="online",
        api_key=api_key(cfg, "tts"),
    )


def build_llm(cfg: AgentConfig, *, client: AsyncOpenAI) -> openai.LLM:
    """Build the session LLM on the client used by the Talker and Writer."""
    return openai.LLM(
        model=cfg.llm_model,
        base_url=cfg.llm_base_url,
        api_key=api_key(cfg, "llm") or "local",
        client=client,
        temperature=cfg.llm_options.get("temperature", NOT_GIVEN),
        top_p=cfg.llm_options.get("top_p", NOT_GIVEN),
        max_completion_tokens=cfg.llm_options.get("max_tokens", NOT_GIVEN),
        extra_body=cfg.llm_extra_body,
        _strict_tool_schema=False,
    )


def build_frontend(
    config: AgentConfig,
    delegation: DelegationPort,
    *,
    voice: str | None = None,
    prompts: Prompts | None = None,
    direct_media: bool = False,
    audio_decision: AudioDecisionEndpoint | None = None,
    **frontend_options: Any,
) -> Frontend:
    """Wire LiveKit services to the Talker, Writer, and delegation port."""
    response_format = config.llm_response_format
    if response_format is None:
        response_format = "none" if config.keys.get("llm") == "" else "json_schema"
    if response_format not in ("json_schema", "none"):
        raise ValueError(f"Unsupported LiveKit Talker response_format: {response_format!r}")
    catalog = prompts or load_prompts()
    client = AsyncOpenAI(
        base_url=config.llm_base_url,
        api_key=api_key(config, "llm") or "local",
        max_retries=0,
    )
    model = build_llm(config, client=client)
    speech = build_tts(config, voice)
    turn_handling = TurnHandlingOptions(preemptive_generation={"enabled": False})
    if audio_decision is not None:
        turn_handling["turn_detection"] = DialogDCNTurnDetector(audio_decision.base_url, audio_decision.threshold)
    session = AgentSession(
        vad=silero.VAD.load(),
        stt=build_stt(config),
        llm=model,
        tts=speech,
        turn_handling=turn_handling,
        aec_warmup_duration=None if direct_media else NOT_GIVEN,
    )
    return Frontend(
        session,
        Completions(client, config),
        delegation,
        prompts=catalog,
        structured_routing=response_format == "json_schema",
        **frontend_options,
    )
