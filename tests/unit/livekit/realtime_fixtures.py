# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scripted native LiveKit providers for Realtime adapter and route tests."""

# ruff: noqa: D100, D101, D102, D103, D107

from contextlib import asynccontextmanager

from livekit import rtc
from livekit.agents import llm, stt, tts

SCRIPTED_AUDIO = b"\x01\x00" * 480


class ScriptedSTT(stt.STT):
    def __init__(self, transcript: str) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=True, interim_results=False, manual_flush=True))
        self.transcript = transcript
        self.audio: list[bytes] = []

    async def _recognize_impl(self, buffer, *, language, conn_options):
        raise NotImplementedError

    def stream(self, *, language=None, conn_options):
        return _Recognition(self, conn_options=conn_options)


class _Recognition(stt.RecognizeStream):
    def __init__(self, recognizer: ScriptedSTT, *, conn_options) -> None:
        super().__init__(stt=recognizer, conn_options=conn_options, sample_rate=24000)
        self.recognizer = recognizer

    async def _run(self) -> None:
        async for item in self._input_ch:
            if isinstance(item, rtc.AudioFrame):
                self.recognizer.audio.append(bytes(item.data))
            else:
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                        request_id="scripted",
                        alternatives=[stt.SpeechData(language="en-US", text=self.recognizer.transcript)],
                    )
                )


class ScriptedTTS(tts.TTS):
    def __init__(self) -> None:
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=24000, num_channels=1)

    def synthesize(self, text, *, conn_options):
        return ScriptedSpeech(tts=self, input_text=text, conn_options=conn_options)

    def set_voice(self, voice: str) -> None:
        self.voice = voice


class ScriptedSpeech(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id="test",
            sample_rate=24000,
            num_channels=1,
            mime_type="audio/pcm",
            frame_size_ms=20,
            stream=False,
        )
        output_emitter.push(SCRIPTED_AUDIO)


async def scripted_deltas(*deltas: llm.ChoiceDelta):
    for delta in deltas:
        yield llm.ChatChunk(id="request", delta=delta)


class ScriptedModel:
    def __init__(self, *replies) -> None:
        self._replies = iter(replies)
        self.calls = []
        self.closed = False

    @asynccontextmanager
    async def chat(self, **kwargs):
        self.calls.append(kwargs)
        stream = next(self._replies)
        try:
            yield stream
        finally:
            await stream.aclose()

    async def aclose(self) -> None:
        self.closed = True
