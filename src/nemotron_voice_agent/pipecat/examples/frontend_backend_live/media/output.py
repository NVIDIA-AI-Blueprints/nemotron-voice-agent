# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Playback-aware Pipecat outputs for the voice example's transports."""

from pipecat.evals.fastapi_transport import EvalFastAPIWebsocketOutputTransport
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.smallwebrtc.transport import SmallWebRTCOutputTransport, SmallWebRTCTransport
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketClient,
    FastAPIWebsocketOutputTransport,
    FastAPIWebsocketTransport,
)

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.media.silent_lines import PlaybackOutput


class _ConnectedPlaybackOutput(PlaybackOutput):
    def playback_writable(self) -> bool:
        return super().playback_writable() and self._client._can_send()


class _WebRTCOutput(_ConnectedPlaybackOutput, SmallWebRTCOutputTransport):
    pass


class _WebSocketOutput(_ConnectedPlaybackOutput, FastAPIWebsocketOutputTransport):
    pass


class _EvalOutput(_ConnectedPlaybackOutput, EvalFastAPIWebsocketOutputTransport):
    pass


class _WebSocketClient(FastAPIWebsocketClient):
    async def send(self, data: str | bytes) -> None:
        """Let the transport's frame writer report whether the socket accepted its payload."""
        if not self._can_send():
            raise ConnectionError("WebSocket disconnected before writing the payload")
        if isinstance(data, bytes):
            await self._websocket.send_bytes(data)
        else:
            await self._websocket.send_text(data)


_WEBSOCKET_OUTPUTS = {
    FastAPIWebsocketOutputTransport: _WebSocketOutput,
    EvalFastAPIWebsocketOutputTransport: _EvalOutput,
}


def playback_output(transport: BaseTransport, *, serializer_writes_audio: bool = False) -> FrameProcessor:
    """Install playback-aware transport components before setup.

    Keep Pipecat's original client when the serializer reports its own audio writes.
    """
    output = transport.output()
    if isinstance(transport, SmallWebRTCTransport) and type(output) is SmallWebRTCOutputTransport:
        transport._output = _WebRTCOutput(transport._client, transport._params, name=transport._output_name)
    elif isinstance(transport, FastAPIWebsocketTransport) and (output_type := _WEBSOCKET_OUTPUTS.get(type(output))):
        client = transport._client
        if not serializer_writes_audio:
            client = _WebSocketClient(
                client._websocket, transport._callbacks, ws_close_timeout=transport._params.ws_close_timeout
            )
            transport._client = transport.input()._client = client
        transport._output = output_type(transport, client, transport._params, name=transport._output_name)
    return transport.output()
