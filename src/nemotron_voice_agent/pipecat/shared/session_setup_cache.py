# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep per-connection setup work off the audio path of a worker's other sessions.

Every WebSocket start used to run, on the worker's event loop, work that is identical for each session:
build a Silero VAD ONNX inference session, create an ``ssl.SSLContext`` for the LLM HTTP client, re-parse
the YAML catalogs, and (on a worker's first session) import the example pipeline. Each of these blocks the
loop for tens to hundreds of milliseconds, so when many clients connect together the audio of sessions
already running in the same worker glitches. Scaling tests showed these as the dominant event-loop stalls.

This module builds the shared pieces once per process and warms a worker before it serves traffic:

* ``share_silero_session``: one ONNX session per process; each VAD keeps its own state.
* ``shared_ssl_context`` / ``SharedSslClientMixin``: one SSL context for every LLM client.
* ``warm_worker``: runs the above and imports the example pipelines at worker start.
"""

from __future__ import annotations

import asyncio
import functools
import threading
from collections.abc import Callable, Iterable
from typing import Any

import httpx
from loguru import logger
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

_SESSION_LOCK = threading.Lock()
_SILERO_SESSIONS: dict[tuple[str, bool], Any] = {}
_SILERO_PATCHED = False


def share_silero_session() -> None:
    """Make every ``SileroOnnxModel`` in this process reuse one ONNX ``InferenceSession``.

    ``InferenceSession.run`` is thread-safe and the model's hidden state lives on the ``SileroOnnxModel``,
    so concurrent sessions stay independent. Safe to call more than once.
    """
    global _SILERO_PATCHED
    if _SILERO_PATCHED:
        return
    from pipecat.audio.vad import silero

    original_init = silero.SileroOnnxModel.__init__

    def init(self, path, force_onnx_cpu=True):
        key = (str(path), bool(force_onnx_cpu))
        with _SESSION_LOCK:
            session = _SILERO_SESSIONS.get(key)
        if session is None:
            original_init(self, path, force_onnx_cpu)
            with _SESSION_LOCK:
                _SILERO_SESSIONS.setdefault(key, self.session)
            return
        self.session = session
        self.reset_states()
        self.sample_rates = [8000, 16000]

    silero.SileroOnnxModel.__init__ = init
    _SILERO_PATCHED = True


@functools.lru_cache(maxsize=1)
def shared_ssl_context():
    """Return the process-wide SSL context httpx would otherwise rebuild for every client."""
    return httpx.create_ssl_context()


class SharedSslClientMixin:
    """Build the OpenAI client with the shared SSL context. List it before the Pipecat LLM service class."""

    def create_client(
        self, api_key=None, base_url=None, organization=None, project=None, default_headers=None, **kwargs
    ):
        """Create an ``AsyncOpenAI`` client like Pipecat's, minus the per-client SSL context build."""
        return AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            organization=organization,
            project=project,
            http_client=DefaultAsyncHttpxClient(
                limits=httpx.Limits(max_keepalive_connections=100, max_connections=1000, keepalive_expiry=None),
                verify=shared_ssl_context(),
            ),
            default_headers=default_headers,
        )


def _warm_blocking() -> None:
    from pipecat.audio.vad.silero import SileroVADAnalyzer

    share_silero_session()
    shared_ssl_context()
    SileroVADAnalyzer()  # builds the shared ONNX session


async def warm_worker(loaders: Iterable[Callable[[], object]] = ()) -> None:
    """Pay the one-time setup costs at worker start instead of on a client's first connection.

    Args:
        loaders: Callables run once in a thread, such as ones that import an example's pipeline module.
    """
    try:
        await asyncio.to_thread(_warm_blocking)
        for loader in loaders:
            await asyncio.to_thread(loader)
    except Exception as exc:  # warming is an optimisation; never stop a worker from starting
        logger.warning(f"Worker warm-up skipped: {exc}")
