# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The direct SDP media edge for Live clients. Native LiveKit rooms use RoomIO."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict, deque
from fractions import Fraction

import av
from aiortc import MediaStreamTrack, RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from livekit import rtc

from .media import FRAME_MS, PCM_BYTES

RTC_RATE = 48000  # Opus RTP clock
RTC_SAMPLES = RTC_RATE * FRAME_MS // 1000
PACKET_BYTES = RTC_SAMPLES * PCM_BYTES
SILENCE = bytes(PACKET_BYTES)
MAX_PENDING_EVENTS = 64
MAX_BUFFERED_EVENT_BYTES = 2 * 1024 * 1024


class OutboundTrack(MediaStreamTrack):
    """Provide one frame per RTP tick, with silence between spoken packets."""

    kind = "audio"

    def __init__(self):
        """Start an idle track."""
        super().__init__()
        self._pts = 0
        self._due = 0.0
        self._pending: tuple[bytes, asyncio.Future[bool]] | None = None

    async def submit(self, packet: bytes) -> bool:
        """Wait for the RTP sender to take this packet."""
        if self.readyState != "live":
            return False
        receipt = asyncio.get_running_loop().create_future()
        pending = (packet, receipt)
        self._pending = pending
        try:
            return await receipt
        finally:
            if self._pending is pending:
                self._pending = None

    async def recv(self) -> av.AudioFrame:
        """Produce the next 20 ms packet in RTP clock order."""
        loop = asyncio.get_running_loop()
        self._due = self._due or loop.time()
        await asyncio.sleep(max(0.0, self._due - loop.time()))
        self._due = max(self._due, loop.time() - FRAME_MS / 1000) + FRAME_MS / 1000
        if self.readyState != "live":
            raise MediaStreamError
        pending, self._pending = self._pending, None
        raw = SILENCE
        if pending is not None:
            packet, receipt = pending
            if not receipt.done():
                raw = packet.ljust(PACKET_BYTES, b"\0")
                receipt.set_result(True)
        frame = av.AudioFrame(format="s16", layout="mono", samples=RTC_SAMPLES)
        frame.planes[0].update(raw)
        frame.sample_rate = RTC_RATE
        frame.pts = self._pts
        frame.time_base = Fraction(1, RTC_RATE)
        self._pts += RTC_SAMPLES
        return frame

    def stop(self) -> None:
        """Wake a blocked sender when the peer goes away."""
        if self._pending is not None:
            _, receipt = self._pending
            if not receipt.done():
                receipt.set_result(False)
            self._pending = None
        super().stop()


class LivePeer:
    """Provide the gateway's raw SDP and data-channel contract on aiortc."""

    def __init__(self, ice_servers: list[dict]):
        """Create the peer before answering its offer."""
        configuration = RTCConfiguration(iceServers=[RTCIceServer(**item) for item in ice_servers])
        self._peer = RTCPeerConnection(configuration)
        self._inbound: asyncio.Future[MediaStreamTrack] = asyncio.get_running_loop().create_future()
        self._outbound = OutboundTrack()
        self._channel = None
        self._events: deque[str] = deque()
        self._handlers = defaultdict(list)
        self._closing = False
        self._peer.on("track", self._track)
        self._peer.on("datachannel", self._datachannel)
        self._peer.on("connectionstatechange", self._connection_state)

    def _track(self, track: MediaStreamTrack) -> None:
        if track.kind == "audio" and not self._inbound.done():
            self._inbound.set_result(track)

    async def _connection_state(self) -> None:
        if self._closing:
            return
        state = self._peer.connectionState
        if state in {"failed", "closed"}:
            await self._dispatch(state)

    def _datachannel(self, channel) -> None:
        if self._channel is not None:
            channel.close()
            return
        self._channel = channel

        @channel.on("message")
        async def received(message):
            try:
                event = json.loads(message)
            except (ValueError, TypeError):
                return
            if isinstance(event, dict):
                await self._dispatch("client-event", event)

        @channel.on("close")
        async def closed():
            if not self._closing:
                await self._dispatch("closed")

        while self._events:
            channel.send(self._events.popleft())

    def event_handler(self, event_name: str):
        """Register one of the gateway's peer callbacks."""

        def register(handler):
            self._handlers[event_name].append(handler)
            return handler

        return register

    async def _dispatch(self, event: str, *args) -> None:
        for handler in self._handlers[event]:
            await handler(self, *args)

    async def initialize(self, sdp: str, type: str) -> None:
        """Answer the caller's audio/data SDP offer."""
        await self._peer.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=type))
        self._peer.addTrack(self._outbound)
        await self._peer.setLocalDescription(await self._peer.createAnswer())

    def get_answer(self) -> dict | None:
        """Return the SDP answer after negotiation."""
        description = self._peer.localDescription
        return {"type": description.type, "sdp": description.sdp} if description else None

    def send_app_message(self, message: dict) -> None:
        """Send one Live event on the caller's data channel."""
        raw = json.dumps(message, separators=(",", ":"))
        if self._channel is None:
            if len(self._events) >= MAX_PENDING_EVENTS:
                raise ConnectionError("Live WebRTC data channel has not opened")
            self._events.append(raw)
        elif self._channel.readyState == "open" and self._channel.bufferedAmount < MAX_BUFFERED_EVENT_BYTES:
            self._channel.send(raw)
        else:
            raise ConnectionError("Live WebRTC data channel cannot accept the event")

    def is_connected(self) -> bool:
        """Report whether the negotiated peer connected."""
        return self._peer.connectionState == "connected"

    async def audio(self):
        """Read decoded WebRTC frames as mono PCM for LiveKit's input node."""
        track = await self._inbound
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RTC_RATE)
        while True:
            try:
                incoming = await track.recv()
            except MediaStreamError:
                return
            for frame in resampler.resample(incoming):
                data = bytes(frame.planes[0])[: frame.samples * PCM_BYTES]
                yield rtc.AudioFrame(data, RTC_RATE, 1, frame.samples)

    async def send_audio(self, packet: bytes) -> bool:
        """Hand one PCM packet to the track for the next RTP tick."""
        return await self._outbound.submit(packet)

    async def close_after_drain(self) -> None:
        """Give the final Live event a short drain window, then close the peer."""
        if self._closing:
            return
        self._closing = True
        try:
            async with asyncio.timeout(1.0):
                while self._channel and self._channel.bufferedAmount:
                    await asyncio.sleep(FRAME_MS / 1000)
        except TimeoutError:
            pass
        finally:
            self._outbound.stop()
            self._inbound.cancel()
            await self._peer.close()
