# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Framework-neutral settings for an OpenAI-shaped Realtime session."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from nemotron_voice_agent.core.realtime.protocol import RealtimeProtocolError, validate_utf8_text
from nemotron_voice_agent.core.realtime.tool_schema import normalize_client_tools

DEFAULT_REALTIME_MODEL = "nvidia/nemotron-voice-agent"
DEFAULT_PCM_RATE = 24000
REASONING_EVENTS_PARAM = "session.nvidia.reasoning_events"
PCM_RATES = frozenset({8000, 16000, DEFAULT_PCM_RATE, 48000})
_MISSING = object()


def merge_session_patch(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Apply a nested session patch without sharing mutable values with either input."""
    result = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_session_patch(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _invalid(message: str, param: str) -> RealtimeProtocolError:
    return RealtimeProtocolError(message, "invalid_session", param=param)


def parse_reasoning_events(patch: dict[str, Any], current: bool = False) -> bool:
    """Validate the NVIDIA summary opt-in without changing model settings."""
    nvidia = patch.get("nvidia")
    if not isinstance(nvidia, dict) or "reasoning_events" not in nvidia:
        return current
    enabled = nvidia["reasoning_events"]
    if not isinstance(enabled, bool):
        raise _invalid(f"{REASONING_EVENTS_PARAM} must be a boolean", REASONING_EVENTS_PARAM)
    return enabled


def _object(parent: dict[str, Any], key: str, param: str) -> dict[str, Any]:
    value = parent.get(key, {})
    if not isinstance(value, dict):
        raise _invalid(f"{param} must be an object", param)
    return value


def _text(value: Any, param: str) -> str:
    if not isinstance(value, str):
        raise _invalid(f"{param} must be a string", param)
    return validate_utf8_text(value, code="invalid_session", param=param)


def _pcm_rate(value: Any, current: int, param: str) -> int:
    if value is _MISSING:
        return current
    if isinstance(value, str):
        value = {"type": value}
    if not isinstance(value, dict) or value.get("type", "audio/pcm") not in ("audio/pcm", "pcm16"):
        raise _invalid(f"{param} requires PCM16", param)
    rate = value.get("rate", current)
    if isinstance(rate, bool) or not isinstance(rate, int) or rate not in PCM_RATES:
        raise _invalid(f"{param}.rate must be one of {sorted(PCM_RATES)}", f"{param}.rate")
    return rate


def _temperature(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 2:
        raise _invalid("session.temperature must be between 0 and 2", "session.temperature")
    return float(value)


def _tokens(value: Any) -> int | None:
    if value is None or value == "inf":
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 4096:
        raise _invalid(
            "session.max_output_tokens must be 'inf' or an integer from 1 to 4096", "session.max_output_tokens"
        )
    return value


def parse_parallel_tool_calls(value: Any) -> bool:
    """Validate the explicit parallel-tool setting for either runtime."""
    if not isinstance(value, bool):
        raise _invalid("session.parallel_tool_calls must be a boolean", "session.parallel_tool_calls")
    return value


def _validate_transcription_selector(value: Any, param: str) -> None:
    if value is None:
        return
    if not isinstance(value, dict):
        raise _invalid(f"{param} must be an object or null", param)
    for key in ("model", "language", "prompt"):
        content = value.get(key)
        if content is not None and not isinstance(content, str):
            raise _invalid(f"{param}.{key} must be a string", f"{param}.{key}")
    for key in ("languages", "keywords"):
        content = value.get(key)
        if content is not None and (not isinstance(content, list) or not all(isinstance(s, str) for s in content)):
            raise _invalid(f"{param}.{key} must be an array of strings", f"{param}.{key}")
    if value.get("delay") not in (None, "minimal", "low", "medium", "high", "xhigh"):
        raise _invalid(f"{param}.delay must be minimal, low, medium, high or xhigh", f"{param}.delay")


def validate_input_transcription(patch: dict[str, Any]) -> None:
    """Validate echoed selector fields without choosing the runtime's actual ASR."""
    audio = patch.get("audio")
    audio_input = audio.get("input") if isinstance(audio, dict) else None
    if isinstance(audio_input, dict):
        _validate_transcription_selector(audio_input.get("transcription"), "session.audio.input.transcription")
    _validate_transcription_selector(patch.get("input_audio_transcription"), "session.input_audio_transcription")


@dataclass(frozen=True, slots=True)
class RealtimeSettings:
    """Current canonical settings for one Realtime WebSocket session."""

    instructions: str = ""
    voice: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)
    tool_choice: Literal["auto", "none"] = "auto"
    input_rate: int = DEFAULT_PCM_RATE
    output_rate: int = DEFAULT_PCM_RATE
    modality: Literal["audio", "text"] = "audio"
    server_vad: bool = True
    auto_response: bool = True
    interrupt_response: bool = True
    temperature: float | None = None
    max_output_tokens: int | None = None
    transcription: dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    reasoning_events: bool = False

    def updated(self, patch: dict[str, Any]) -> RealtimeSettings:
        """Validate a partial update and return new settings without mutating this session."""
        if not isinstance(patch, dict):
            raise _invalid("session must be an object", "session")
        if "type" in patch and patch["type"] != "realtime":
            raise _invalid("session.type must be 'realtime'", "session.type")

        audio = _object(patch, "audio", "session.audio")
        audio_input = _object(audio, "input", "session.audio.input")
        audio_output = _object(audio, "output", "session.audio.output")
        input_format = audio_input.get("format", patch.get("input_audio_format", _MISSING))
        output_format = audio_output.get("format", patch.get("output_audio_format", _MISSING))
        voice = audio_output.get("voice", patch.get("voice", self.voice))
        turn = audio_input.get("turn_detection", patch.get("turn_detection", _MISSING))
        server_vad, auto_response, interrupt_response = self._updated_turn_detection(turn)
        validate_input_transcription(patch)
        transcription = audio_input.get("transcription", patch.get("input_audio_transcription", self.transcription))

        output_modalities = patch.get("output_modalities", patch.get("modalities", [self.modality]))
        if "output_modalities" not in patch and output_modalities in (["audio", "text"], ["text", "audio"]):
            output_modalities = ["audio"]
        if output_modalities not in (["audio"], ["text"]):
            raise _invalid("session.output_modalities must be ['audio'] or ['text']", "session.output_modalities")
        tool_choice = patch.get("tool_choice", self.tool_choice)
        if tool_choice not in ("auto", "none"):
            raise _invalid("session.tool_choice must be 'auto' or 'none'", "session.tool_choice")
        parallel_tool_calls = self.parallel_tool_calls
        if "parallel_tool_calls" in patch:
            parallel_tool_calls = parse_parallel_tool_calls(patch["parallel_tool_calls"])
        try:
            tools = normalize_client_tools(patch.get("tools", self.tools))
        except RealtimeProtocolError:
            raise
        except ValueError as exc:
            raise _invalid(str(exc), "session.tools") from exc

        return replace(
            self,
            instructions=_text(patch.get("instructions", self.instructions), "session.instructions"),
            voice=_text(voice, "session.audio.output.voice"),
            tools=tools,
            tool_choice=tool_choice,
            input_rate=_pcm_rate(input_format, self.input_rate, "session.audio.input.format"),
            output_rate=_pcm_rate(output_format, self.output_rate, "session.audio.output.format"),
            modality=output_modalities[0],
            server_vad=server_vad,
            auto_response=auto_response,
            interrupt_response=interrupt_response,
            temperature=_temperature(patch.get("temperature", self.temperature)),
            max_output_tokens=_tokens(
                patch.get("max_output_tokens", patch.get("max_response_output_tokens", self.max_output_tokens))
            ),
            transcription=copy.deepcopy(transcription),
            parallel_tool_calls=parallel_tool_calls,
            reasoning_events=parse_reasoning_events(patch, self.reasoning_events),
        )

    def _updated_turn_detection(self, value: Any) -> tuple[bool, bool, bool]:
        if value is _MISSING:
            return self.server_vad, self.auto_response, self.interrupt_response
        if value is None:
            return False, self.auto_response, self.interrupt_response
        param = "session.audio.input.turn_detection"
        if not isinstance(value, dict) or value.get("type", "server_vad") != "server_vad":
            raise _invalid(f"{param} must be server_vad or null", param)
        unknown = sorted(value.keys() - {"type", "create_response", "interrupt_response"})
        if unknown:
            raise _invalid(f"{param} does not support tuning fields: {', '.join(unknown)}", param)
        flags = (
            value.get("create_response", self.auto_response),
            value.get("interrupt_response", self.interrupt_response),
        )
        if not all(isinstance(flag, bool) for flag in flags):
            raise _invalid(f"{param} response flags must be boolean", param)
        return True, *flags

    def public_audio(self) -> dict[str, Any]:
        """Return a detached GA-style audio settings object for a session event."""
        turn_detection = None
        if self.server_vad:
            turn_detection = {
                "type": "server_vad",
                "create_response": self.auto_response,
                "interrupt_response": self.interrupt_response,
            }
        return {
            "input": {
                "format": {"type": "audio/pcm", "rate": self.input_rate},
                "turn_detection": turn_detection,
                "transcription": copy.deepcopy(self.transcription),
            },
            "output": {"format": {"type": "audio/pcm", "rate": self.output_rate}, "voice": self.voice},
        }
