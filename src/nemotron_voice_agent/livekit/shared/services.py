# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared voice discovery and credential handling for LiveKit services."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from livekit.plugins import nvidia

from .voices import fetch_synthesis_params, parse_voices

if TYPE_CHECKING:
    from .config import AgentConfig


log = logging.getLogger(__name__)
HOSTED_VOICE_LIST_TIMEOUT_S = 30
LOCAL_VOICE_LIST_TIMEOUT_S = 5


def api_key(cfg: AgentConfig, slot: str) -> str:
    """Return the NVIDIA API key for a slot configured to use NVIDIA Cloud."""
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


class SwitchableTTS(nvidia.TTS):
    """The NVIDIA TTS client with a voice that can change during a session.

    The plugin copies its options each time it opens a stream, so a new voice applies from the next reply.
    """

    def __init__(self, *, api_key: str, **kwargs: Any) -> None:
        """Use the explicit endpoint credential even when the plugin falls back to the environment."""
        super().__init__(api_key=api_key, **kwargs)
        self.nvidia_api_key = api_key or None

    def set_voice(self, voice: str) -> None:
        """Use `voice` for the next synthesis request."""
        self._opts.voice = voice
