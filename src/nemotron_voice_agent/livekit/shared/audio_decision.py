# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use Dialog-DCN as a native LiveKit streaming turn detector."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

from livekit import rtc
from livekit.agents import APIConnectOptions
from livekit.agents.language import LanguageCode
from livekit.agents.llm import ChatContext
from livekit.agents.voice.turn import TurnDetectionEvent
from loguru import logger

from nemotron_voice_agent.core.audio_decision import SAMPLE_RATE, TURN_OPTIONS, dialog_dcn_start, stream_dialog_dcn

_BYTES_PER_SAMPLE = 2
_PREFIX_BYTES = SAMPLE_RATE * _BYTES_PER_SAMPLE // 2
_MAX_TURN_BYTES = 60 * SAMPLE_RATE * _BYTES_PER_SAMPLE


class DialogDCNTurnDetector:
    """Provide independent Dialog-DCN streams through the LiveKit turn detector slot."""

    model = "dialog-dcn-1"
    provider = "dialog-dcn"

    def __init__(self, base_url: str, threshold: float) -> None:
        """Store the endpoint and completion threshold for newly opened streams."""
        self._base_url = base_url
        self._threshold = threshold

    def stream(self, *, conn_options: APIConnectOptions | None = None) -> _Stream:
        """Create a streaming turn detector for one AgentSession."""
        return _Stream(self._base_url, self._threshold)


class _Stream:
    """Report scores to the SDK, which owns end-of-turn timing and speech lifecycle."""

    model = DialogDCNTurnDetector.model
    provider = DialogDCNTurnDetector.provider
    is_fallback = False
    prediction_timeout = 1.0

    def __init__(self, base_url: str, threshold: float) -> None:
        self._base_url = base_url
        self._threshold = threshold
        self._audio: asyncio.Queue[bytes] | None = None
        self._transport: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._preroll = bytearray()
        self._turn_bytes = 0
        self._prediction: asyncio.Future[TurnDetectionEvent] | None = None
        self._prediction_bytes = 0
        self._prediction_audio_received = False
        self._speech_ended_at: float | None = None
        self._input_rate: int | None = None
        self._resampler: rtc.AudioResampler | None = None
        self._closed = False

    async def unlikely_threshold(self, language: LanguageCode | None) -> float:
        """Return the configured completion threshold."""
        return self._threshold

    async def backchannel_threshold(self, language: LanguageCode | None) -> None:
        """Dialog-DCN's end-of-turn question provides no backchannel score."""

    async def supports_language(self, language: LanguageCode | None) -> bool:
        """Use the same audio-only question regardless of the STT language tag."""
        return True

    def on_start_of_user_speech(self, started_at: float, *, new_turn: bool) -> None:
        """Start one model connection per caller turn and retire an earlier pause prediction."""
        self.cancel_inference()
        self._speech_ended_at = None
        if self._closed or not new_turn:
            return
        prefix = bytes(self._preroll)
        self.flush()
        audio: asyncio.Queue[bytes] = asyncio.Queue(maxsize=150)
        self._audio = audio
        if prefix:
            self._enqueue(prefix)
        transport = asyncio.create_task(self._read(audio))
        self._transport = transport
        self._tasks.add(transport)
        transport.add_done_callback(self._tasks.discard)

    def on_end_of_user_speech(self, ended_at: float) -> None:
        """Keep the speech boundary reported by the VAD."""
        self._speech_ended_at = ended_at

    def on_start_of_agent_speech(self, started_at: float) -> None:
        """Keep playback and interruption ownership in the SDK."""

    def on_end_of_agent_speech(self, ended_at: float) -> None:
        """Keep playback and interruption ownership in the SDK."""

    def predict(self, chat_ctx: ChatContext | None = None) -> asyncio.Future[TurnDetectionEvent]:
        """Resolve this pause using a score that covers its queued PCM."""
        self.cancel_inference()
        prediction: asyncio.Future[TurnDetectionEvent] = asyncio.get_running_loop().create_future()
        if self._audio is None:
            prediction.cancel()
            return prediction
        self._prediction = prediction
        self._prediction_bytes = self._turn_bytes
        self._prediction_audio_received = False
        return prediction

    def cancel_inference(self, *, timed_out: bool = False) -> None:
        """Let the SDK use its no-prediction path for cancelled or expired requests."""
        prediction, self._prediction = self._prediction, None
        if prediction is not None:
            prediction.cancel()

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        """Feed mono 16 kHz PCM from the native LiveKit audio stream."""
        if self._closed:
            return
        if frame.num_channels != 1:
            self.flush()
            return
        if frame.sample_rate != self._input_rate:
            self._input_rate = frame.sample_rate
            self._resampler = (
                rtc.AudioResampler(frame.sample_rate, SAMPLE_RATE, num_channels=1)
                if frame.sample_rate != SAMPLE_RATE
                else None
            )
        frames = self._resampler.push(frame) if self._resampler is not None else [frame]
        for normalized in frames:
            pcm = bytes(normalized.data)
            if self._audio is None:
                self._preroll.extend(pcm)
                del self._preroll[:-_PREFIX_BYTES]
            else:
                self._enqueue(pcm)

    def _enqueue(self, pcm: bytes) -> None:
        if self._audio is None:
            return
        self._turn_bytes += len(pcm)
        if self._audio.full() or self._turn_bytes > _MAX_TURN_BYTES:
            self.flush()
            return
        self._audio.put_nowait(pcm)

    async def _read(self, audio: asyncio.Queue[bytes]) -> None:
        async def packets() -> AsyncIterator[bytes]:
            while True:
                yield await audio.get()

        try:
            async with aclosing(stream_dialog_dcn(self._base_url, dialog_dcn_start(), packets())) as updates:
                async for update in updates:
                    if self._audio is audio:
                        self._observe(update)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("LiveKit Dialog-DCN stream failed: {}", exc)
        finally:
            if self._audio is audio:
                self._audio = None
                self.cancel_inference()

    def _observe(self, update: dict[str, Any]) -> None:
        """Use the tick after the provider first acknowledges this pause's audio.

        Dialog-DCN reports its audio duration after inference, so the first tick
        can acknowledge audio that arrived after its inference snapshot.
        """
        prediction = self._prediction
        if prediction is None or prediction.done():
            return
        reported_bytes = float(update["audio_seconds"]) * SAMPLE_RATE * _BYTES_PER_SAMPLE
        if not math.isfinite(reported_bytes) or reported_bytes < self._prediction_bytes - _BYTES_PER_SAMPLE:
            return
        if not self._prediction_audio_received:
            self._prediction_audio_received = True
            return
        for answer in update["answers"]:
            if answer["id"] == "turn":
                score = float(answer["probs"][TURN_OPTIONS[0]])
                if 0 <= score <= 1:
                    prediction.set_result(
                        TurnDetectionEvent(
                            type="eot_prediction",
                            end_of_turn_probability=score,
                            last_speaking_time=self._speech_ended_at or time.time(),
                            inference_duration=float(update.get("latency_ms", 0)) / 1000,
                        )
                    )
                return

    def flush(self, reason: str | None = None) -> None:
        """Retire the current stream on SDK turn commit or caller reset."""
        self.cancel_inference()
        transport, self._transport = self._transport, None
        self._audio = None
        self._preroll.clear()
        self._turn_bytes = 0
        if transport is not None:
            transport.cancel()

    def end_input(self) -> None:
        """Close input and reject further audio."""
        self._closed = True
        self.flush()

    async def aclose(self) -> None:
        """Wait for all retired connections to finish cleanup."""
        self.end_input()
        await asyncio.gather(*self._tasks, return_exceptions=True)
