# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The server delegation's port to the delegation core."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from nemotron_voice_agent.core.live.protocol import ProtocolError

if TYPE_CHECKING:
    from nemotron_voice_agent.core.delegation_contract import CallerContext
    from nemotron_voice_agent.core.live.protocol import BackendConfig


@runtime_checkable
class AttachmentClient(Protocol):
    """Optional process-local retention boundary; ordinary Responses clients need not offer it."""

    async def set_attachment(self, conversation_id: str, attached: bool) -> dict:
        """Fence or restore caller-owned effects; report current pending calls only after reattachment."""


class ResponseStream(Protocol):
    """The official streaming events of one response, in order; the iteration ends after its terminal."""

    def __aiter__(self) -> AsyncIterator[dict]:
        """Iterate the events."""

    async def aclose(self) -> None:
        """Stop reading; a stateless request's one-shot work ends with it."""


@runtime_checkable
class CallerContextClient(Protocol):
    """Accept frontend evidence alongside a local Responses request."""

    async def create_response_with_caller_context(self, params: dict, context: CallerContext) -> ResponseStream:
        """Admit the request with private evidence for its transcript."""


class ResponsesClient(Protocol):
    """The delegation core's official endpoints, as the server delegation calls them.

    A client may set ``close_seconds`` (or ``None``): how long its core's close of a conversation may take.
    """

    async def create_conversation(self, metadata: dict[str, str]) -> dict:
        """Open a conversation (``POST /v1/conversations``) and return the conversation object."""

    async def update_conversation(self, conversation_id: str, metadata: dict[str, str]) -> dict:
        """Attach a later call to a kept conversation with new metadata (``POST /v1/conversations/{id}``).

        Return the conversation object. A conversation that is unknown, has ended, or that another call holds raises
        ``LookupError``.
        """

    async def delete_conversation(self, conversation_id: str) -> dict:
        """Delete the conversation (``DELETE /v1/conversations/{id}``) and return the deleted object.

        The core stops its work, unless work that outlives the call keeps the conversation: then ``deleted`` is
        ``false``, and a later call can attach to it.
        """

    async def retrieve_model(self, model: str) -> dict:
        """Return the model object (``GET /v1/models/{model}``); raise ``ValueError`` if the core does not serve it."""

    async def create_response(self, params: dict) -> ResponseStream:
        """Send ``POST /v1/responses`` with ``stream: true`` and return the stream once the core accepts the request.

        Requests are accepted one at a time, in order. A refusal raises before any event: an invalid request (malformed,
        a repeated result, a result of another type than its call, results for several responses at once) as
        ``ValueError``, any other with a ``code`` attribute, an official code or ``None``.
        """

    async def list_conversation_items(self, conversation_id: str) -> dict:
        """Return the conversation's items as an official list object (``GET /v1/conversations/{id}/items``)."""

    async def input_tokens(self, params: dict) -> dict:
        """Count a request's input without running it (``POST /v1/responses/input_tokens``).

        A refused setting raises ``ValueError`` naming every setting at fault, with an optional ``param`` attribute.
        """

    async def aclose(self) -> None:
        """Release what the client holds; the gateway calls it once, at server shutdown, after every session closed."""


async def check_conversation_model(client: ResponsesClient, model: str) -> None:
    """Validate a required conversation model when the in-process client offers the check."""
    check = getattr(client, "check_conversation_model", None)
    if callable(check):
        try:
            await check(model)
        except ValueError as refused:
            raise _model_refusal(str(refused)) from None


def require_conversation_model(responses: BackendConfig, fixed_model: str | None) -> None:
    """Check a configured conversation model before a local frontend starts its transport."""
    if fixed_model is not None and responses.model != fixed_model:
        raise _model_refusal(f"The conversation backend runs {fixed_model!r}.")


def _model_refusal(message: str) -> ProtocolError:
    return ProtocolError(message, "responses_validation_failed", param="session.delegation.responses.model")
