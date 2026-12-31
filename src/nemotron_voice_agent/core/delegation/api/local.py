# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-process client of the delegation core's Responses API endpoints, through a JSON round trip as over HTTP."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable

from nemotron_voice_agent.core.delegation.api.service import (
    InvalidRequest,
    NotFound,
    ResponsesService,
    StatelessStream,
)
from nemotron_voice_agent.core.delegation.im.session import DelegationError
from nemotron_voice_agent.core.delegation.im.stream import ResponseStream
from nemotron_voice_agent.core.delegation_contract import (
    WORK_STATUS_EVENT,
    AppCallDelivery,
    AppResultWindow,
    CallerContext,
    RetainedAppCall,
    SettleCallerTurn,
)


def round_trip(value):
    """Return ``value`` as JSON would carry it: encoded and decoded, so nothing of the original is shared."""
    return json.loads(json.dumps(value))


async def _refusals_as_json(call: Awaitable):
    """Await ``call``; a refusal is raised again as a new exception rebuilt from its JSON-safe message and code."""
    try:
        return await call
    except DelegationError as refused:
        message, code = round_trip([str(refused), refused.code])
        raise DelegationError(message, code) from None
    except NotFound as refused:
        raise NotFound(round_trip(str(refused))) from None
    except InvalidRequest as refused:
        message, param, code = round_trip([str(refused), refused.param, refused.code])
        raise InvalidRequest(message, param=param, code=code) from None
    except ValueError as refused:
        raise ValueError(round_trip(str(refused))) from None


class LocalStream:
    """The events of one response, each through a JSON round trip, in order; it ends after the response's terminal."""

    def __init__(self, stream: ResponseStream | StatelessStream, *, work_status: bool = False):
        """Read ``stream``, the core's stream of the request's response."""
        self._stream, self._work_status = stream, work_status

    def __aiter__(self) -> AsyncIterator[dict]:
        """Return the stream itself."""
        return self

    async def __anext__(self) -> dict:
        """Return the next event, as JSON carries it; ``StopAsyncIteration`` once the response has ended."""
        while True:
            event = await self._stream.__anext__()
            if self._work_status or event.get("type") != WORK_STATUS_EVENT:
                return round_trip(event)

    async def aclose(self) -> None:
        """Stop reading, as the stream's kind closes: a one-shot session ends now; a conversation's response goes on."""
        await self._stream.aclose()


class LocalResponsesClient:
    """The delegation core's endpoints, reached in process."""

    def __init__(
        self,
        service: ResponsesService,
        *,
        close_seconds: float | None,
        close_core: Callable[[], Awaitable[None]],
        work_status: bool = False,
    ):
        """Reach the core whose endpoints ``service`` serves, with that core's close budget and its close."""
        self.service, self.close_seconds, self._close_core = service, close_seconds, close_core
        self._work_status = work_status

    async def create_conversation(self, metadata: dict[str, str]) -> dict:
        """Open a conversation (``POST /v1/conversations``) and return the conversation object."""
        return round_trip(await _refusals_as_json(self.service.create_conversation(round_trip(metadata))))

    async def update_conversation(self, conversation_id: str, metadata: dict[str, str]) -> dict:
        """Attach a later call to a kept conversation (``POST /v1/conversations/{id}``) and return the conversation."""
        update = self.service.update_conversation(round_trip(conversation_id), round_trip(metadata))
        return round_trip(await _refusals_as_json(update))

    async def delete_conversation(self, conversation_id: str) -> dict:
        """Delete a conversation (``DELETE /v1/conversations/{id}``); return the deleted one.

        Its work stops, unless work that outlives the call keeps the conversation: then ``deleted`` is ``false``.
        """
        return round_trip(await _refusals_as_json(self.service.delete_conversation(round_trip(conversation_id))))

    async def retrieve_model(self, model: str) -> dict:
        """Return the model object (``GET /v1/models/{model}``); ``ValueError`` if the core does not serve it."""
        return round_trip(await _refusals_as_json(self.service.retrieve_model(round_trip(model))))

    async def check_conversation_model(self, model: str) -> None:
        """Enforce the local backend's required conversation model if it has one."""
        self.service.check_conversation_model(model)

    async def set_attachment(self, conversation_id: str, attached: bool) -> dict:
        """Apply the core listener fence through the same JSON boundary as remote calls."""
        return round_trip(await _refusals_as_json(self.service.set_attachment(round_trip(conversation_id), attached)))

    def begin_caller_turn(self, conversation_id: str) -> SettleCallerTurn | None:
        """Register routing in process before the frontend starts its model call."""
        return self.service.begin_caller_turn(conversation_id)

    async def wait_for_retained_app_calls(self, conversation_id: str) -> None:
        """Wait for Core to route newer input before rechecking an unsent call."""
        await self.service.wait_for_retained_app_calls(conversation_id)

    def track_app_call_delivery(self, conversation_id: str, on_window: AppResultWindow) -> AppCallDelivery:
        """Use successful in-process app queue admission to time application results."""
        return self.service.track_app_call_delivery(conversation_id, on_window)

    def check_retained_app_call(
        self, conversation_id: str, call_id: str
    ) -> tuple[RetainedAppCall, tuple[str, LocalStream] | None]:
        """Return Core's disposition and any response created by an exact unsent-call refusal."""
        disposition, continuation = self.service.check_retained_app_call(conversation_id, call_id)
        if continuation is None:
            return disposition, None
        delegation_id, stream = continuation
        return disposition, (delegation_id, LocalStream(stream, work_status=self._work_status))

    async def create_response(self, params: dict, *, caller_context: CallerContext | None = None) -> LocalStream:
        """Return a request's stream once the core has accepted the request (``POST /v1/responses``, streamed)."""
        result = self.service.create_response(round_trip(params), caller_context=round_trip(caller_context))
        return LocalStream(await _refusals_as_json(result), work_status=self._work_status)

    async def create_response_with_caller_context(self, params: dict, context: CallerContext) -> LocalStream:
        """Admit an in-process Live request with its frontend evidence outside the public request."""
        return await self.create_response(params, caller_context=context)

    async def input_tokens(self, params: dict) -> dict:
        """Count a request's input (``POST /v1/responses/input_tokens``); ``InvalidRequest`` for what it refuses."""
        return round_trip(await _refusals_as_json(self.service.input_tokens(round_trip(params))))

    async def list_conversation_items(self, conversation_id: str) -> dict:
        """Return a conversation's items as an official list object (``GET /v1/conversations/{id}/items``)."""
        return round_trip(await _refusals_as_json(self.service.list_conversation_items(round_trip(conversation_id))))

    async def reconcile_tool_outputs(self, conversation_id: str, outputs: list[dict]) -> dict:
        """Preserve late application evidence without resuming work."""
        return round_trip(
            await _refusals_as_json(self.service.reconcile_tool_outputs(conversation_id, round_trip(outputs)))
        )

    async def aclose(self) -> None:
        """Close every conversation the core still serves, kept ones included, then release the core by its close."""
        try:
            await self.service.aclose()
        finally:
            await self._close_core()
