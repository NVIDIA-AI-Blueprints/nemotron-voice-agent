# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103

"""The worker's default thread pool leaves room for ASR stream readers and readiness checks."""

from __future__ import annotations

import asyncio
import threading
import unittest

from fastapi.testclient import TestClient

import nemotron_voice_agent.pipecat.runtime.server as server

SESSIONS = 100


class DefaultExecutorTests(unittest.TestCase):
    def test_blocked_stream_readers_do_not_delay_other_blocking_work(self) -> None:
        release = threading.Event()
        self.addCleanup(release.set)

        async def readiness_check_after_many_sessions() -> int:
            readers = [asyncio.ensure_future(asyncio.to_thread(release.wait)) for _ in range(SESSIONS)]
            try:
                await asyncio.sleep(0.2)
                return await asyncio.wait_for(asyncio.to_thread(lambda: 1), timeout=5)
            finally:
                release.set()
                await asyncio.gather(*readers)

        with TestClient(server.create_app()) as client:
            self.assertEqual(client.portal.call(readiness_check_after_many_sessions), 1)


if __name__ == "__main__":
    unittest.main()
