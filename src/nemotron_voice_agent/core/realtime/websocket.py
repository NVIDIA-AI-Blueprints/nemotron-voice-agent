# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""WebSocket messages shared by the Realtime routes."""

from fastapi import WebSocket, WebSocketDisconnect


async def receive_client_message(socket: WebSocket) -> str | bytes:
    """Read a message without assuming a text frame and preserve peer disconnects."""
    packet = await socket.receive()
    if packet["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(code=packet.get("code", 1000), reason=packet.get("reason"))
    text = packet.get("text")
    return text if text is not None else packet.get("bytes") or b""
