# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protocol errors and frame metadata used by the Pipecat Realtime runtime."""

from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError

REALTIME_RESPONSE_OWNER = "nva_realtime_response_id"
REALTIME_SILENT_RESPONSE = "nva_realtime_silent_response"


def speakable(text: str) -> bool:
    """Return whether NVIDIA TTS would voice the text."""
    return any(char.isalnum() for char in text)


__all__ = ["REALTIME_RESPONSE_OWNER", "REALTIME_SILENT_RESPONSE", "RealtimeProtocolError", "speakable"]
