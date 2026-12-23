# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate Live session controls and media to the LiveKit frontend."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable

from livekit import rtc
from livekit.agents.voice import io
from livekit.agents.voice.transcription import TranscriptSynchronizer
from loguru import logger

from nemotron_voice_agent.core.delegation_contract import DelegationPort
from nemotron_voice_agent.core.live.ports import SessionPort
from nemotron_voice_agent.core.live.protocol import AudioFormat, SessionConfig
from nemotron_voice_agent.livekit.examples.generic_assistant.config import AgentConfig
from nemotron_voice_agent.livekit.shared.services import discover_voices
from nemotron_voice_agent.livekit.shared.voices import choose_voice

from .frontend import Frontend
from .media import FRAME_MS, PCM_BYTES, AudioIn, AudioOut, WireAudio
from .peer import RTC_RATE, LivePeer


class OutputTranscript(io.TextOutput):
    """Forward LiveKit's paced transcript through the Live gateway."""

    def __init__(self, session: SessionPort):
        """Bind the transcript sink to the session's events and clock."""
        super().__init__(label="Live transcription", next_in_chain=None)
        self.session = session
        self._last_ms = session.input_ms

    async def capture_text(self, text: str) -> None:
        """Publish one playback-synchronized text fragment."""
        end = self.session.input_ms
        if text:
            await self.session.emit(
                "session.output_transcript.delta", delta=text, start_ms=min(self._last_ms, end), end_ms=end
            )
        self._last_ms = end

    def flush(self) -> None:
        """Start the next transcript segment at the current input clock."""
        self._last_ms = self.session.input_ms


class LiveAdapter:
    """Run the native frontend with direct Live media instead of a LiveKit room."""

    def __init__(
        self,
        config: SessionConfig,
        models: AgentConfig,
        instructions: str,
        peer: LivePeer | None,
        *,
        frontend_options: dict | None = None,
    ):
        """Keep configuration only, until the gateway opens the session."""
        self.config, self.models, self.instructions, self.peer = config, models, instructions, peer
        self.frontend_options = frontend_options or {}
        self.frontend: Frontend | None = None
        self.input: AudioIn | None = None
        self.output: AudioOut | None = None
        self.synchronizer: TranscriptSynchronizer | None = None
        self._tasks: set[asyncio.Task] = set()
        self._closed = False
        self._failed = False

    def _spawn(self, call: Awaitable) -> None:
        task = asyncio.ensure_future(call)
        self._tasks.add(task)

        def done(ended: asyncio.Task) -> None:
            self._tasks.discard(ended)
            if not ended.cancelled() and ended.exception() is not None:
                logger.warning("LiveKit adapter task failed: {}", type(ended.exception()).__name__)

        task.add_done_callback(done)

    async def _fail(self, session: SessionPort, message: str) -> None:
        if self._closed or self._failed:
            return
        self._failed = True
        try:
            await session.report_error(message, fatal=True)
        finally:
            session.request_close("connection_lost")

    async def start(self, session: SessionPort, delegation: DelegationPort) -> None:
        """Connect SDK audio and events to the gateway ports and start the frontend."""
        if self._closed:
            return
        wire = WireAudio(self.config.audio.format or AudioFormat())
        rate = RTC_RATE if self.peer else wire.rate
        requested = self.config.audio.output.voice
        voice = None
        if isinstance(requested, dict) and requested["id"] != self.models.tts_voice:
            voices = await asyncio.to_thread(discover_voices, self.models)
            voice = choose_voice(requested["id"], (entry["id"] for entry in voices), self.models.tts_voice)
        if self._closed:
            return
        self.frontend = Frontend(
            self.models,
            delegation,
            instructions=self.instructions,
            voice=voice,
            initial_history=self.config.input,
            direct_media=True,
            **self.frontend_options,
        )
        self.input = AudioIn(session.advance_input_clock)

        async def send(pcm: bytes) -> bool:
            if not session.is_active():
                return False
            try:
                if self.peer:
                    return await self.peer.send_audio(pcm)
                return await session.send_output_audio(wire.encode(pcm))
            except Exception:
                return False

        def failed_write() -> None:
            if session.is_active():
                self._spawn(self._fail(session, "LiveKit output could not write audio."))

        self.output = AudioOut(rate, send, failed_write, paced=not self.peer)
        self.synchronizer = TranscriptSynchronizer(
            next_in_chain_audio=self.output, next_in_chain_text=OutputTranscript(session)
        )
        sdk = self.frontend.session
        sdk.input.audio = self.input
        sdk.output.audio = self.synchronizer.audio_output
        sdk.output.transcription = self.synchronizer.text_output
        self._wire_events(session)
        await self.frontend.start()
        if self._closed:
            await self.frontend.aclose()
            return
        if self.peer:
            self._spawn(self._read_peer(session))
        else:
            self._spawn(self._read_socket(session, wire))
            self._spawn(self._idle_audio(session, wire))

    def _wire_events(self, session: SessionPort) -> None:
        sdk = self.frontend.session
        turn_start = session.input_ms

        @sdk.on("user_state_changed")
        def user_state(event):
            nonlocal turn_start
            if event.new_state == "speaking":
                turn_start = session.input_ms

        @sdk.on("user_input_transcribed")
        def transcript(event):
            if event.is_final and event.transcript.strip():
                end = session.input_ms
                self._spawn(
                    session.emit(
                        "session.input_transcript.delta",
                        delta=event.transcript.strip() + " ",
                        start_ms=min(turn_start, end),
                        end_ms=end,
                    )
                )

        @sdk.on("error")
        def error(_event):
            if not self._closed:
                self._spawn(session.report_error("A LiveKit voice service reported an error."))

        @sdk.on("close")
        def ended(event):
            if self._closed or self._failed:
                return
            if event.error is not None:
                self._spawn(self._fail(session, "A LiveKit voice service stopped the session."))
            else:
                session.request_close("remote_hangup")

    async def _read_socket(self, session: SessionPort, wire: WireAudio) -> None:
        socket = session.socket
        if socket is None:
            return
        while True:
            try:
                message = await socket.receive()
            except Exception:
                # The primary socket has already signaled the gateway.
                return
            if message["type"] == "websocket.disconnect":
                return
            try:
                payload = message.get("text") if message.get("text") is not None else message.get("bytes")
                if payload is None or (audio := await socket.handle(payload)) is None:
                    continue
                pcm = wire.decode(audio)
                if pcm:
                    await self.input.feed(rtc.AudioFrame(pcm, wire.rate, 1, len(pcm) // PCM_BYTES))
            except Exception:
                await self._fail(session, "The LiveKit adapter could not read caller audio.")
                return

    async def _idle_audio(self, session: SessionPort, wire: WireAudio) -> None:
        packet_ms = 5 * FRAME_MS
        try:
            silence = wire.encode(bytes(wire.rate * packet_ms // 1000 * PCM_BYTES))
            while not self._closed:
                await asyncio.sleep(packet_ms / 1000)
                if session.is_active() and not self.output.active and not await session.send_output_audio(silence):
                    return
        except Exception:
            await self._fail(session, "LiveKit output could not write audio.")

    async def _read_peer(self, session: SessionPort) -> None:
        try:
            async for frame in self.peer.audio():
                await self.input.feed(frame)
        except Exception:
            await self._fail(session, "The LiveKit adapter could not read WebRTC audio.")
        else:
            if not self._closed and not self._failed:
                session.request_close("remote_hangup")

    async def close(self) -> None:
        """Stop the frontend, leaving transport teardown to the gateway."""
        if self._closed:
            return
        self._closed = True
        tasks = tuple(task for task in self._tasks if task is not asyncio.current_task())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.output is not None:
            self.output.clear_buffer()
        try:
            if self.frontend is not None:
                await self.frontend.aclose()
        finally:
            if self.synchronizer is not None:
                await self.synchronizer.aclose()

    async def set_muted(self, muted: bool) -> None:
        """Mute incoming audio without changing the delegation session."""
        if self.input and self.frontend:
            self.input.mute(muted)
            self.frontend.set_muted(muted)

    async def append_instructions(self, text: str, client_event_id=None, delegation_id=None) -> None:
        """Pass a new caller-facing instruction to the frontend."""
        if self.frontend:
            await self.frontend.append_instructions(text, delegation_id)

    async def append_thinking(self, text: str, client_event_id=None, delegation_id=None) -> None:
        """Pass a silent context update to the frontend."""
        if self.frontend:
            await self.frontend.append_thinking(text, delegation_id)

    async def append_commentary(self, text: str, client_event_id=None, delegation_id=None) -> None:
        """Give the frontend a client-owned result to word for speech."""
        if self.frontend:
            await self.frontend.append_commentary(text, delegation_id)

    def typed(self, text: str) -> None:
        """Record typed context without treating it as microphone input."""
        if self.frontend:
            self.frontend.typed(text)

    async def history(self) -> dict:
        """Return the SDK conversation history in the gateway's plain JSON form."""
        return self.frontend.history() if self.frontend else {}
