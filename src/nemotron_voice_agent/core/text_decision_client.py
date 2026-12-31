# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Async client for the ``text-decisions`` service slot (``/v1/systemone``)."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx
from loguru import logger


@dataclass(frozen=True)
class ChoiceAnswer:
    """One answered ``choice`` question returned by ``/v1/systemone``."""

    choice: str
    confidence: float | None = None


@dataclass(frozen=True)
class TextDecisionResult:
    """Structured response from one ``/v1/systemone`` decision call."""

    answers: dict[str, ChoiceAnswer]
    latency_ms: float

    def choice(self, question: str, default: str = "") -> str:
        """Return the selected option for ``question``, or ``default`` when absent."""
        answer = self.answers.get(question)
        return answer.choice if answer is not None else default

    def confidence(self, question: str) -> float | None:
        """Return the reported confidence for ``question``, if present."""
        answer = self.answers.get(question)
        return answer.confidence if answer is not None else None


class TextDecisionClient:
    """Reusable HTTP client for ``POST <base_url>/systemone`` choice routing.

    Any example can configure this client from its ``text-decisions``
    service slot without binding to a specific model or deployment topology.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model_id: str,
        timeout_secs: float = 2.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        """Initialize the client for a ``text-decisions`` endpoint."""
        self._endpoint = f"{base_url.rstrip('/')}/systemone"
        self._model_id = model_id
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=timeout_secs)

    async def aclose(self) -> None:
        """Close the owned HTTP client."""
        if self._owns_client:
            await self._client.aclose()

    async def decide(
        self,
        *,
        state: Mapping[str, Any],
        questions: Mapping[str, Mapping[str, Any]],
    ) -> TextDecisionResult | None:
        """Submit ``state`` and typed ``questions`` to ``/v1/systemone``.

        Returns ``None`` on network, timeout, HTTP, or payload errors so callers
        can fall back cleanly without failing the user turn.
        """
        payload = {
            "model": self._model_id,
            "state": dict(state),
            "questions": {name: dict(spec) for name, spec in questions.items()},
        }
        started = time.perf_counter()
        try:
            response = await self._client.post(self._endpoint, json=payload)
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError) as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.warning(f"Text decision request failed after {elapsed_ms:.1f}ms ({exc})")
            return None

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        raw_answers = body.get("answers") if isinstance(body, Mapping) else None
        if not isinstance(raw_answers, Mapping):
            logger.warning(f"Text decision response missing 'answers' after {elapsed_ms:.1f}ms")
            return None

        parsed: dict[str, ChoiceAnswer] = {}
        for name, item in raw_answers.items():
            if not isinstance(item, Mapping):
                continue
            raw_choice = item.get("choice")
            if not isinstance(raw_choice, str) or not raw_choice.strip():
                continue
            raw_conf = item.get("confidence")
            conf = None
            if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool):
                if not 0 <= raw_conf <= 1:
                    continue
                conf = float(raw_conf)
            parsed[str(name)] = ChoiceAnswer(choice=raw_choice.strip(), confidence=conf)

        if not parsed:
            logger.warning(f"Text decision response contained no valid choices after {elapsed_ms:.1f}ms")
            return None

        return TextDecisionResult(answers=parsed, latency_ms=elapsed_ms)
