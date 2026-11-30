# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The backend model provider: one round of Responses events from a model API, read through one template."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, ClassVar

from loguru import logger
from openai import APIError, APIStatusError, AsyncOpenAI

from nemotron_voice_agent.pipecat.shared.delegation_contract import TERMINALS, ModelEndpoint

from .retry import TRANSIENT, StreamErrorEvent, with_retries


@dataclass(frozen=True)
class ProviderLimits:
    """How a provider's round is opened and timed (the ``backend.llm`` keys of the same names)."""

    provider_retries: int
    first_event_timeout_seconds: float
    idle_timeout_seconds: float


class BrokenStreamError(RuntimeError):
    """A round's stream broke the Responses rules; nothing was delivered or dispatched, so the round may be retried."""


def _error_identifier(value: object, api_key: str) -> str | None:
    """Keep short identifiers and parameter paths, excluding free text and echoed credentials."""
    if (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9_.:\[\]-]{1,128}", value)
        and (not api_key or api_key not in value)
    ):
        return value
    return None


def apply_thinking(payload: dict, extra_body: dict | None) -> bool | None:
    """Turn the endpoint's thinking switch off for a round whose ``reasoning.effort`` is ``none``; return the switch.

    The settings profile writes the switch, ``enable_thinking``, to ``extra_body.chat_template_kwargs``: a request's
    own copy of it is changed. ``None`` when the endpoint has no switch.
    """
    switch = (extra_body or {}).get("chat_template_kwargs")
    if not isinstance(switch, dict) or "enable_thinking" not in switch:
        return None
    if (payload.get("reasoning") or {}).get("effort") == "none":
        switch["enable_thinking"] = False
    return bool(switch["enable_thinking"])


# The shell environments a server runs itself; a shell tool without one runs its commands on the client.
HOSTED_SHELLS = frozenset({"container_auto", "container_reference"})


def _local_shell(tool: Mapping[str, Any]) -> bool:
    """Whether a shell tool runs its commands on the client: it names no hosted container."""
    environment = tool.get("environment")
    return not (isinstance(environment, dict) and environment.get("type") in HOSTED_SHELLS)


# The tools other than functions whose calls the client runs or approves, by type: the test of a tool of each type.
# The core passes the client only plain function calls, so a provider offers none of these to its model. A namespace's
# calls and programmatic calls are function calls with fields that the core does not pass on.
CLIENT_RUN: Mapping[str, Callable[[Mapping[str, Any]], bool]] = {
    **dict.fromkeys(
        (
            "custom",
            "computer",
            "computer_use_preview",
            "local_shell",
            "apply_patch",
            "namespace",
            "programmatic_tool_calling",
        ),
        lambda tool: True,
    ),
    "shell": _local_shell,
    "tool_search": lambda tool: tool.get("execution") == "client",
    "mcp": lambda tool: tool.get("require_approval") != "never",
}


def client_run(tool: Any) -> bool:
    """Whether the client runs or approves ``tool``'s calls, which the core does not pass on (:data:`CLIENT_RUN`)."""
    test = CLIENT_RUN.get(tool.get("type")) if isinstance(tool, Mapping) else None
    return test is not None and test(tool)


def make_client(endpoint: ModelEndpoint, limits: ProviderLimits) -> AsyncOpenAI:
    """Return the providers' OpenAI client, with no retries and a timeout above the template's limits as a backstop."""
    return AsyncOpenAI(
        api_key=endpoint.api_key or "not-needed",
        base_url=endpoint.base_url,
        timeout=limits.first_event_timeout_seconds + limits.idle_timeout_seconds,
        max_retries=0,
    )


class Backend:
    """A model provider: a subclass gives its ``name`` and :meth:`_events`, and joins ``BACKENDS``."""

    name: ClassVar[str] = ""
    # The errors worth another try when opening a round; a client that raises others sets its own.
    transient_errors: ClassVar[tuple[type[BaseException], ...]] = TRANSIENT

    def __init__(self, endpoint: ModelEndpoint, limits: ProviderLimits):
        """Bind the model endpoint and the round's limits; nothing connects yet."""
        self.endpoint, self.limits = endpoint, limits

    def endpoint_params(self, payload: Mapping[str, Any]) -> dict:
        """Reject endpoint tool overrides when Core owns the complete tool surface."""
        params = self.endpoint.extra_params
        if payload.get("_restricted_tools"):
            overrides = {"tools", "tool_choice", "functions", "function_call"}
            body = params.get("extra_body")
            if overrides.intersection(params) or (isinstance(body, Mapping) and overrides.intersection(body)):
                raise ValueError("Endpoint settings cannot override the restricted invocation's tools")
        return params

    @classmethod
    def unsupported(cls, settings: Mapping[str, Any]) -> list[tuple[str, str]]:
        """Return the request settings this provider cannot honor, as ``(param, message)``: each tool the client runs.

        A tool whose calls the client runs or approves, such as a custom tool, is left out of the model's request.
        """
        kinds = [str(tool.get("type")) for tool in settings.get("tools") or [] if client_run(tool)]
        return [
            (
                "tools",
                f"The {kind} tool needs the client to run or approve its calls; this backend passes the client only "
                "plain function calls.",
            )
            for kind in dict.fromkeys(kinds)
        ]

    async def stream(self, payload: dict, *, retries: int = 0) -> AsyncIterator[dict]:
        """Yield one round's Responses events up to its first terminal, within the first-event and silence limits.

        The round opens once unless the caller asks for ``retries``: only the opening is then tried again, and only
        after a transient error, so a refused request is never repeated.
        """
        events, event = await with_retries(
            lambda: self._open(payload),
            attempts=retries + 1,
            transient=self.transient_errors,
            role="backend",
        )
        try:
            while True:
                yield event
                if event.get("type") in TERMINALS:
                    return
                try:
                    event = await self._next(events)
                except StopAsyncIteration:
                    # No terminal: the adapter reads the round as broken.
                    return
        finally:
            await events.aclose()

    async def format_result(self, payload: dict) -> dict | None:
        """Read one tools-disabled response within the provider's first-event budget."""
        request = {**payload, "tools": [], "tool_choice": "none", "_restricted_tools": True}
        item_types = {"message", "reasoning"}
        async with (
            asyncio.timeout(self.limits.first_event_timeout_seconds),
            aclosing(self.stream(request, retries=0)) as stream,
        ):
            async for event in stream:
                kind = event.get("type")
                if kind in {"response.output_item.added", "response.output_item.done"}:
                    item = event.get("item") or {}
                    if item.get("type") not in item_types:
                        return None
                if kind == "response.completed":
                    response = event.get("response") or {}
                    output = response.get("output")
                    if isinstance(output, list) and all(
                        isinstance(item, dict) and item.get("type") in item_types for item in output
                    ):
                        return response
                    return None
        return None

    async def _open(self, payload: dict) -> tuple[AsyncIterator[dict | None], dict]:
        """Open the round once: return the provider's events and their first one, within the first-event limit."""
        events = self._events(payload)
        try:
            async with asyncio.timeout(self.limits.first_event_timeout_seconds):
                event = None
                while event is None:
                    event = await anext(events)
                return events, event
        except StopAsyncIteration:
            await events.aclose()
            raise BrokenStreamError("The backend's stream ended before its first event") from None
        except APIError as exc:
            await events.aclose()
            if isinstance(exc, APIStatusError):
                key = self.endpoint.api_key
                body = exc.body if isinstance(exc.body, Mapping) else {}
                logger.warning(
                    "provider.open_failed status_code={} request_id={} error_code={} error_param={}",
                    exc.status_code,
                    _error_identifier(exc.request_id, key),
                    _error_identifier(body.get("code"), key),
                    _error_identifier(body.get("param"), key),
                )
            # A bare APIError is an error event in the stream: the server's state, not the request.
            if type(exc) is APIError:
                raise StreamErrorEvent(str(exc)) from exc
            raise
        except BaseException:
            await events.aclose()
            raise

    async def _next(self, events: AsyncIterator[dict | None]) -> dict:
        """Return the round's next event within the silence limit; a sign of life (``None``) restarts the limit."""
        while True:
            try:
                async with asyncio.timeout(self.limits.idle_timeout_seconds):
                    event = await anext(events)
            except APIError as exc:
                if type(exc) is APIError:
                    raise StreamErrorEvent(str(exc)) from exc
                raise
            if event is not None:
                return event

    def _events(self, payload: dict) -> AsyncIterator[dict | None]:
        """Yield one round's own events: ``response.created`` once the model answers, each item, then a terminal.

        ``payload`` is a Responses request with the whole history as ``input``. Yield ``None`` while the model works
        with nothing to pass on; :meth:`stream` adds the retries and the limits.
        """
        raise NotImplementedError(f"{type(self).__name__} gives no events")

    async def close(self) -> None:
        """Release the provider's connections."""
