# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Playback-aware Pipecat outputs for the voice example's transports."""

from pipecat.evals.fastapi_transport import EvalFastAPIWebsocketOutputTransport
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.smallwebrtc.transport import SmallWebRTCOutputTransport, SmallWebRTCTransport
from pipecat.transports.websocket.fastapi import FastAPIWebsocketOutputTransport, FastAPIWebsocketTransport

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


_WEBSOCKET_OUTPUTS = {
    FastAPIWebsocketOutputTransport: _WebSocketOutput,
    EvalFastAPIWebsocketOutputTransport: _EvalOutput,
}


def playback_output(transport: BaseTransport) -> FrameProcessor:
    """Select the output subclass before connecting the transport to the pipeline.

    Pipecat 1.15 does not expose an output factory. Reuse the transport's
    client and settings here so it still owns the output and its lifecycle.
    """
    output = transport.output()
    if isinstance(transport, SmallWebRTCTransport) and type(output) is SmallWebRTCOutputTransport:
        transport._output = _WebRTCOutput(transport._client, transport._params, name=transport._output_name)
    elif isinstance(transport, FastAPIWebsocketTransport) and (output_type := _WEBSOCKET_OUTPUTS.get(type(output))):
        transport._output = output_type(transport, transport._client, transport._params, name=transport._output_name)
    return transport.output()
