# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dialog-DCN streaming wire protocol shared by audio frontends."""

import asyncio
import json
from collections.abc import AsyncIterable, AsyncIterator, Iterable
from typing import Any

from websockets.asyncio.client import connect

SAMPLE_RATE = 16000
TURN_QUESTION = "Has the user finished their turn, so the assistant should reply now?"
TURN_OPTIONS = ("Yes.", "No, the user paused mid-thought and will keep talking.")


def dialog_dcn_start(
    *, messages: Iterable[dict[str, Any]] = (), extra_questions: Iterable[dict[str, Any]] = (), interval_ms: int = 100
) -> dict[str, Any]:
    """Build a start message with the end-of-turn question and any caller questions."""
    return {
        "type": "start",
        "messages": list(messages),
        "questions": [{"id": "turn", "text": TURN_QUESTION, "options": list(TURN_OPTIONS)}, *extra_questions],
        "interval_ms": interval_ms,
    }


async def stream_dialog_dcn(
    base_url: str, start: dict[str, Any], audio: AsyncIterable[bytes]
) -> AsyncIterator[dict[str, Any]]:
    """Send 16 kHz mono PCM to Dialog-DCN and yield its answer packets until closed by the caller.

    An error packet or an unexpected provider close raises so the frontend can fall back.
    End the audio source or close the iterator to stop the connection normally.
    """
    base = base_url.rstrip("/")
    url = f"{'ws' + base[4:] if base.startswith('http') else base}/v1/stream"
    async with connect(url, open_timeout=5, close_timeout=1) as websocket:
        await websocket.send(json.dumps(start))

        async def send_audio() -> None:
            async for packet in audio:
                await websocket.send(packet)

        sender = asyncio.create_task(send_audio())
        messages = websocket.__aiter__()
        receiver = None
        try:
            while True:
                receiver = asyncio.create_task(anext(messages))
                done, _ = await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
                if sender in done:
                    sender.result()
                    return
                try:
                    packet = json.loads(receiver.result())
                except StopAsyncIteration as exc:
                    raise ConnectionError("Dialog-DCN closed the active audio stream") from exc
                if not isinstance(packet, dict):
                    raise ValueError("Dialog-DCN returned a non-object packet")
                if packet.get("type") == "error":
                    raise RuntimeError(packet.get("message"))
                if packet.get("type") == "answers":
                    yield packet
        finally:
            tasks = (sender, receiver) if receiver is not None else (sender,)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
