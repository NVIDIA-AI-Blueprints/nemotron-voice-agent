# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native LiveKit services built from the resolved model catalog."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from livekit.agents import NOT_GIVEN
from livekit.plugins import nvidia, openai
from openai import AsyncOpenAI

from .voices import fetch_synthesis_params, parse_voices

if TYPE_CHECKING:
    from nemotron_voice_agent.livekit.examples.generic_assistant.config import AgentConfig


log = logging.getLogger(__name__)
HOSTED_VOICE_LIST_TIMEOUT_S = 30
LOCAL_VOICE_LIST_TIMEOUT_S = 5


def api_key(cfg: AgentConfig, slot: str) -> str:
    """Return the NVIDIA API key for a slot on NVIDIA Cloud. Self-hosted and custom endpoints never get it."""
    return os.environ["NVIDIA_API_KEY"] if cfg.slot_hosted(slot) else ""


def discover_voices(cfg: AgentConfig, quiet: bool = False) -> list[dict[str, str]]:
    """Return the voices the TTS server offers for the session language. Empty when the server cannot be asked.

    A hosted endpoint can be cold, so it gets a longer timeout than a local sidecar.
    """
    hosted = cfg.slot_hosted("tts")
    try:
        params = fetch_synthesis_params(
            cfg.tts_server,
            use_ssl=hosted,
            api_key=api_key(cfg, "tts"),
            function_id=cfg.tts_function_id,
            timeout=HOSTED_VOICE_LIST_TIMEOUT_S if hosted else LOCAL_VOICE_LIST_TIMEOUT_S,
        )
        return parse_voices(params, cfg.tts_language)
    except Exception as exc:
        (log.debug if quiet else log.warning)("could not list TTS voices: %s", exc)
        return []


def build_stt(cfg: AgentConfig) -> nvidia.STT:
    """Build the streaming ASR client. Hosted endpoints use TLS, an API key, and low-latency endpointing."""
    common = dict(
        model=cfg.asr_model,
        function_id=cfg.asr_function_id,
        language_code=cfg.asr_language,
        punctuate=cfg.asr_punctuate,
        inference_mode="streaming",
        server=cfg.asr_server,
        use_ssl=cfg.slot_hosted("asr"),
    )
    if cfg.slot_hosted("asr"):
        return nvidia.STT(
            api_key=api_key(cfg, "asr"), endpointing=nvidia.EndpointingConfig(mode="low_latency"), **common
        )
    # Endpointing runs in the self-hosted speech service, so the client leaves it unchanged.
    return nvidia.STT(api_key="", **common)


class SwitchableTTS(nvidia.TTS):
    """The NVIDIA TTS client with a voice that can change during a session.

    The plugin copies its options each time it opens a stream, so a new voice applies from the next reply.
    """

    def set_voice(self, voice: str) -> None:
        """Use `voice` for the next synthesis request."""
        self._opts.voice = voice


def build_tts(cfg: AgentConfig, voice: str | None = None) -> SwitchableTTS:
    """Build the TTS client. `voice` overrides the catalog default."""
    tts = SwitchableTTS(
        server=cfg.tts_server,
        use_ssl=cfg.slot_hosted("tts"),
        voice=voice or cfg.tts_voice,
        function_id=cfg.tts_function_id,
        language_code=cfg.tts_language,
        sample_rate=cfg.tts_sample_rate,
        inference_mode="online",
        api_key=api_key(cfg, "tts"),
    )
    if not cfg.slot_hosted("tts"):
        # The plugin reads NVIDIA_API_KEY from the environment when api_key is empty, and sends it to any server.
        tts.nvidia_api_key = None
    return tts


def build_llm(cfg: AgentConfig, *, client: AsyncOpenAI | None = None) -> openai.LLM:
    """Build the OpenAI-compatible LLM client with the session's settings. Self-hosted servers do not check the key.

    Tool schemas are not strict, so the model can leave optional arguments out instead of filling them with "None".
    """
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
