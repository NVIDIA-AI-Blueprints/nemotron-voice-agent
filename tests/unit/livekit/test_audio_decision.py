# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107
"""Check the Dialog-DCN stream against the native LiveKit detector contract."""

import asyncio
from contextlib import suppress

import pytest
from livekit import rtc
from livekit.agents.voice.turn import _StreamingTurnDetector, _StreamingTurnDetectorStream

from nemotron_voice_agent.core.audio_decision import SAMPLE_RATE, TURN_OPTIONS
from nemotron_voice_agent.livekit.shared import audio_decision


class Provider:
    def __init__(self):
        self.connections = asyncio.Queue()
        self.input = asyncio.Queue()
        self.updates = asyncio.Queue()

    async def stream(self, url, start, audio):
        self.connections.put_nowait((url, start))

        async def record():
            async for packet in audio:
                self.input.put_nowait(packet)

        reader = asyncio.create_task(record())
        try:
            while True:
                update, received = await self.updates.get()
                if update is None:
                    raise ConnectionError("provider closed the stream")
                yield update
                received.set()
        finally:
            reader.cancel()
            with suppress(asyncio.CancelledError):
                await reader

    async def score(self, duration, probability):
        received = asyncio.Event()
        self.updates.put_nowait(
            (
                {
                    "audio_seconds": duration,
                    "latency_ms": 15,
                    "answers": [{"id": "turn", "probs": {TURN_OPTIONS[0]: probability}}],
                },
                received,
            )
        )
        await asyncio.wait_for(received.wait(), 1)


def test_pause_prediction_ignores_a_score_from_before_resumed_speech(monkeypatch):
    async def exercise():
        provider = Provider()
        monkeypatch.setattr(audio_decision, "stream_dialog_dcn", provider.stream)
        detector = audio_decision.DialogDCNTurnDetector("http://dialog:8610", 0.75)
        stream = detector.stream()
        assert isinstance(detector, _StreamingTurnDetector)
        assert isinstance(stream, _StreamingTurnDetectorStream)
        frame = rtc.AudioFrame.create(SAMPLE_RATE, 1, 1600)

        try:
            stream.push_audio(frame)
            assert provider.connections.empty()
            stream.on_start_of_user_speech(1, new_turn=True)
            url, start = await asyncio.wait_for(provider.connections.get(), 1)
            assert url == "http://dialog:8610"
            assert start["questions"][0]["options"] == list(TURN_OPTIONS)
            assert await asyncio.wait_for(provider.input.get(), 1) == bytes(frame.data)

            previous_pause = stream.predict()
            await provider.score(0.1, 0.99)
            assert not previous_pause.done()
            stream.on_start_of_user_speech(2, new_turn=False)
            assert previous_pause.cancelled()
            stream.push_audio(frame)
            assert await asyncio.wait_for(provider.input.get(), 1) == bytes(frame.data)

            stream.on_end_of_user_speech(3)
            new_pause = stream.predict()
            await provider.score(0.1, 0.99)
            await provider.score(0.2, 0.99)
            assert not new_pause.done()
            await provider.score(0.2, 0.3)
            result = await asyncio.wait_for(new_pause, 1)
            assert result.end_of_turn_probability == 0.3
            assert result.last_speaking_time == 3
            assert result.inference_duration == 0.015
            assert await stream.unlikely_threshold(None) == 0.75
            assert await stream.backchannel_threshold(None) is None
            assert provider.connections.empty()
        finally:
            await stream.aclose()

    asyncio.run(exercise())


def test_provider_failure_releases_native_endpointing_and_next_turn_can_reopen(monkeypatch):
    async def exercise():
        provider = Provider()
        monkeypatch.setattr(audio_decision, "stream_dialog_dcn", provider.stream)
        stream = audio_decision.DialogDCNTurnDetector("http://dialog:8610", 0.8).stream()

        try:
            stream.on_start_of_user_speech(1, new_turn=True)
            await asyncio.wait_for(provider.connections.get(), 1)
            pending = stream.predict()
            provider.updates.put_nowait((None, None))
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(pending, 1)
            assert stream.predict().cancelled()

            stream.flush(reason="turn committed")
            stream.on_start_of_user_speech(2, new_turn=True)
            await asyncio.wait_for(provider.connections.get(), 1)
            stream.push_audio(rtc.AudioFrame.create(48000, 1, 4800))
            pcm = await asyncio.wait_for(provider.input.get(), 1)
            assert 0 < len(pcm) <= 3200
            pending = stream.predict()
            stream.end_input()
            assert pending.cancelled()
            stream.on_start_of_user_speech(3, new_turn=True)
            assert stream.predict().cancelled()
        finally:
            await stream.aclose()

    asyncio.run(exercise())
