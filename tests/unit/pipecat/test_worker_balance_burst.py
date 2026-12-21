# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103

"""Session balancing with real Uvicorn worker processes."""

from __future__ import annotations

import asyncio
import collections
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import websockets

from nemotron_voice_agent.pipecat.runtime import worker_balance

PYTHON_PATH = (str(Path(worker_balance.__file__).parents[3]), str(Path(__file__).parent))
WORKERS = 4
CLIENTS = 12


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _wait_until_listening(port: int) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.2)
    raise TimeoutError("server did not start")


async def _connect_all(port: int) -> collections.Counter:
    async def one():
        connection = await websockets.connect(f"ws://127.0.0.1:{port}/", open_timeout=30)
        return connection, await connection.recv()

    opened = await asyncio.gather(*[one() for _ in range(CLIENTS)])
    for connection, _ in opened:
        await connection.close()
    return collections.Counter(pid for _, pid in opened)


@unittest.skipUnless(worker_balance.fcntl is not None, "needs POSIX file locks")
class SimultaneousConnectionsTests(unittest.TestCase):
    def test_a_burst_of_connections_is_spread_evenly(self) -> None:
        port = _free_port()
        with tempfile.TemporaryFile() as log:
            server = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "balance_burst_app:factory",
                    "--factory",
                    "--workers",
                    str(WORKERS),
                    "--port",
                    str(port),
                    "--loop",
                    "asyncio",
                    "--log-level",
                    "warning",
                ],
                cwd=Path(__file__).parent,
                env={**os.environ, "UVICORN_WORKERS": str(WORKERS), "PYTHONPATH": os.pathsep.join(PYTHON_PATH)},
                stdout=subprocess.DEVNULL,
                stderr=log,
            )
            self.addCleanup(server.wait)
            self.addCleanup(server.terminate)
            _wait_until_listening(port)
            time.sleep(worker_balance.PENDING_EXPIRY_S + 0.5)

            per_worker = asyncio.run(_connect_all(port))
            log.seek(0)
            server_log = log.read().decode(errors="replace")

        self.assertEqual(sum(per_worker.values()), CLIENTS, server_log)
        self.assertEqual(len(per_worker), WORKERS, server_log)
        self.assertLessEqual(max(per_worker.values()), CLIENTS // WORKERS + 1)


if __name__ == "__main__":
    unittest.main()
