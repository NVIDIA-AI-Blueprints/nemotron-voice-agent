# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-shot OpenAI-compatible vision requests for worker subagents.

Vision-language models read text, images, and video through the OpenAI chat API,
so media is sent as explicit ``image_url`` and ``video_url`` content parts.
Speech reaches the model as a Nemotron streaming ASR transcript.
"""

from __future__ import annotations

import base64
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI

DeltaHandler = Callable[[str], Awaitable[None]]


@dataclass(frozen=True)
class VLMResult:
    """The answer, reasoning trace, and stop reason from one completion."""

    text: str
    reasoning: str
    finish_reason: str


def data_url(data: bytes, mime_type: str) -> str:
    """Inline ``data`` as a base64 data URL."""
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"


def image_part(data: bytes, mime_type: str) -> dict[str, Any]:
    """An OpenAI ``image_url`` content part."""
    return {"type": "image_url", "image_url": {"url": data_url(data, mime_type)}}


def video_part(data: bytes, mime_type: str) -> dict[str, Any]:
    """A vLLM ``video_url`` content part."""
    return {"type": "video_url", "video_url": {"url": data_url(data, mime_type)}}


def text_part(text: str) -> dict[str, Any]:
    """An OpenAI ``text`` content part."""
    return {"type": "text", "text": text}


def with_thinking(extra_params: Mapping[str, Any] | None, enabled: bool) -> dict[str, Any]:
    """Return ``extra_params`` with ``chat_template_kwargs.enable_thinking`` set."""
    extra = dict(extra_params or {})
    extra_body = dict(extra.get("extra_body") or {})
    extra_body["chat_template_kwargs"] = {
        **dict(extra_body.get("chat_template_kwargs") or {}),
        "enable_thinking": enabled,
    }
    extra["extra_body"] = extra_body
    return extra


def _reasoning_of(item: Any) -> str:
    """Read reasoning text from a message or delta across vLLM field conventions."""
    for name in ("reasoning", "reasoning_content"):
        value = getattr(item, name, None)
        if value is None:
            value = (getattr(item, "model_extra", None) or {}).get(name)
        if isinstance(value, str) and value:
            return value
    return ""


class VLMClient:
    """OpenAI-compatible client for one worker's vision or reasoning requests."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        max_tokens: int,
        temperature: float,
        extra_params: Mapping[str, Any] | None = None,
        timeout: float = 120.0,
        max_retries: int = 0,
    ) -> None:
        """Configure the endpoint and sampling defaults for this worker."""
        self._client = AsyncOpenAI(
            api_key=api_key or "not-needed",
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._extra = dict(extra_params or {})

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        stream: bool = False,
        on_text_delta: DeltaHandler | None = None,
        on_reasoning_delta: DeltaHandler | None = None,
    ) -> VLMResult:
        """Run one chat completion, optionally streaming text and reasoning deltas."""
        params: dict[str, Any] = {
            "model": self._model,
            "messages": list(messages),
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            **self._extra,
        }
        if not stream:
            completion = await self._client.chat.completions.create(**params)
            choice = completion.choices[0] if completion.choices else None
            message = choice.message if choice else None
            return VLMResult(
                text=str(getattr(message, "content", "") or "").strip(),
                reasoning=_reasoning_of(message).strip(),
                finish_reason=str(getattr(choice, "finish_reason", "") or ""),
            )

        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason = ""
        response_stream = await self._client.chat.completions.create(**params, stream=True)
        async for chunk in response_stream:
            choice = chunk.choices[0] if chunk.choices else None
            if choice is None:
                continue
            if choice.finish_reason:
                finish_reason = str(choice.finish_reason)
            delta = choice.delta
            if delta is None:
                continue
            reasoning_delta = _reasoning_of(delta)
            if reasoning_delta:
                reasoning_parts.append(reasoning_delta)
                if on_reasoning_delta is not None:
                    await on_reasoning_delta(reasoning_delta)
            text_delta = delta.content or ""
            if text_delta:
                text_parts.append(text_delta)
                if on_text_delta is not None:
                    await on_text_delta(text_delta)
        return VLMResult(
            text="".join(text_parts).strip(),
            reasoning="".join(reasoning_parts).strip(),
            finish_reason=finish_reason,
        )

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()
