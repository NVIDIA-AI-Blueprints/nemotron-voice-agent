# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenAI completions for the LiveKit Talker and Writer."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from jiter import from_json
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS
from openai import omit

from nemotron_voice_agent.core.fbl_decision import TalkerDecision, decision_from_output_text, speech_from_output_text
from nemotron_voice_agent.core.json_parsing import terminal_json_object

if TYPE_CHECKING:
    from openai import AsyncOpenAI
    from openai.types.chat.chat_completion import Choice

    from nemotron_voice_agent.livekit.shared.config import AgentConfig

_JSON_DECODER = json.JSONDecoder()


def _direct_speech_prefix(text: str) -> str:
    """Read direct speech from the first two fields of an incomplete routing object."""
    try:
        _JSON_DECODER.raw_decode(text.lstrip())
    except ValueError:
        pass
    else:
        return ""
    try:
        partial = from_json(text.encode(), partial_mode="trailing-strings", catch_duplicate_keys=True)
    except ValueError:
        return ""
    if isinstance(partial, dict) and tuple(partial) == ("action", "speech") and partial["action"] == "speak":
        speech = partial["speech"]
        return speech if isinstance(speech, str) else ""
    return ""


class Completions:
    """Manage model requests and parse their provider responses for a call."""

    def __init__(self, client: AsyncOpenAI, config: AgentConfig):
        """Use the call's OpenAI client and model configuration."""
        self._client = client
        self.model_name = config.llm_model
        self._llm_options = config.llm_options
        self._llm_extra_body = config.llm_extra_body

    async def aclose(self) -> None:
        """Close the OpenAI client when the call ends."""
        await self._client.close()

    def _completion_options(self, messages: list[dict]) -> dict:
        return {
            "model": self.model_name,
            "messages": messages,
            "temperature": self._llm_options.get("temperature", omit),
            "top_p": self._llm_options.get("top_p", omit),
            "max_completion_tokens": self._llm_options.get("max_tokens", omit),
            "extra_body": self._llm_extra_body,
            "timeout": DEFAULT_API_CONNECT_OPTIONS.timeout,
        }

    async def _complete(
        self, messages: list[dict], *, response_format: dict | None = None, max_retries: int = 0
    ) -> Choice | None:
        """Read the provider finish reason for buffered replies."""
        client = self._client.with_options(max_retries=max_retries) if max_retries else self._client
        options = {"response_format": response_format} if response_format is not None else {}
        response = await client.chat.completions.create(**self._completion_options(messages), stream=False, **options)
        if len(response.choices) != 1:
            return None
        return response.choices[0]

    async def write(self, messages: list[dict]) -> str | None:
        """Return the Writer's completed speech, or None if its output is unusable."""
        if (choice := await self._complete(messages)) is None:
            return None
        message = choice.message
        decision = speech_from_output_text(
            message.content,
            {},
            finish_reason=choice.finish_reason,
            invalid=bool(message.tool_calls or message.function_call or message.refusal),
        )
        return decision.speech if decision.action == "speak" else None

    async def write_stream(self, messages: list[dict]) -> AsyncIterator[str | TalkerDecision]:
        """Yield the Writer's speech increments followed by the terminal outcome."""
        text, released, finish = "", "", None
        invalid = False
        async with await self._client.chat.completions.create(
            **self._completion_options(messages), stream=True
        ) as stream:
            async for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                invalid = (
                    len(chunk.choices) != 1
                    or choice.index != 0
                    or bool(delta and (delta.tool_calls or delta.function_call or delta.refusal))
                )
                if invalid:
                    break
                text += (delta.content or "") if delta else ""
                finish = choice.finish_reason
                if finish is not None:
                    break
                words = text.strip()
                if words.startswith(("{", "```")) or "```".startswith(words):
                    continue
                if addition := words[len(released) :]:
                    released = words
                    yield addition
        yield speech_from_output_text(text, {}, finish_reason=finish, invalid=invalid)

    async def route(
        self, messages: list[dict], *, response_format: dict | None, held: bool
    ) -> AsyncIterator[str | TalkerDecision]:
        """Yield direct speech from a structured stream, then its completed routing decision."""
        retries = DEFAULT_API_CONNECT_OPTIONS.max_retry
        if response_format is None or held:
            choice = await self._complete(messages, response_format=response_format, max_retries=retries)
            text = (choice.message.content or "") if choice is not None else ""
            finish = choice.finish_reason if choice is not None else None
            yield decision_from_output_text(terminal_json_object(text) or "", {}, finish_reason=finish)
            return

        client = self._client.with_options(max_retries=retries)
        text = ""
        finish = None
        async with await client.chat.completions.create(
            **self._completion_options(messages), stream=True, response_format=response_format
        ) as stream:
            async for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if (
                    len(chunk.choices) != 1
                    or choice.index != 0
                    or (delta.tool_calls or delta.function_call or delta.refusal)
                ):
                    finish = None
                    break
                text += delta.content or ""
                finish = choice.finish_reason
                if finish is not None:
                    break
                if delta.content and (speech := _direct_speech_prefix(text)):
                    yield speech
        terminal = terminal_json_object(text) or ""
        if terminal:
            try:
                from_json(terminal.encode(), catch_duplicate_keys=True)
            except ValueError:
                terminal = ""
        yield decision_from_output_text(terminal, {}, finish_reason=finish or "unfinished_stream")
