# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from nemotron_voice_agent.pipecat.runtime.gateways.realtime.auth import (
    RealtimeAuthenticationError,
    authenticate_realtime_websocket,
)


class AuthenticateTests(unittest.TestCase):
    def test_open_when_no_key_is_configured(self) -> None:
        with patch.dict(os.environ, {"REALTIME_API_KEY": ""}):
            self.assertFalse(authenticate_realtime_websocket({}))
            self.assertFalse(authenticate_realtime_websocket({"authorization": "Bearer anything"}))

    def test_exact_bearer_key_is_accepted(self) -> None:
        with patch.dict(os.environ, {"REALTIME_API_KEY": "s3cret"}):
            self.assertTrue(authenticate_realtime_websocket({"authorization": "Bearer s3cret"}))
            self.assertTrue(authenticate_realtime_websocket({"authorization": "bearer s3cret"}))

    def test_missing_wrong_or_malformed_credentials_are_rejected(self) -> None:
        with patch.dict(os.environ, {"REALTIME_API_KEY": "s3cret"}):
            for headers in (
                {},
                {"authorization": "Bearer wrong"},
                {"authorization": "Bearer s3cre"},
                {"authorization": "Basic s3cret"},
                {"authorization": "Bearer"},
                {"authorization": "Bearer s3cret extra"},
            ):
                with self.subTest(headers=headers), self.assertRaises(RealtimeAuthenticationError):
                    authenticate_realtime_websocket(headers)


class RouteTests(unittest.TestCase):
    def _client(self) -> TestClient:
        from nemotron_voice_agent.pipecat.runtime import server

        return TestClient(server.create_app())

    def test_unauthenticated_handshake_is_refused_before_accept(self) -> None:
        with patch.dict(os.environ, {"REALTIME_API_KEY": "s3cret"}):
            client = self._client()
            with self.assertRaises(WebSocketDisconnect) as raised, client.websocket_connect("/v1/realtime"):
                pass
            self.assertEqual(raised.exception.code, 1008)

    def test_wrong_key_is_refused(self) -> None:
        with patch.dict(os.environ, {"REALTIME_API_KEY": "s3cret"}):
            client = self._client()
            with (
                self.assertRaises(WebSocketDisconnect) as raised,
                client.websocket_connect("/v1/realtime", headers={"Authorization": "Bearer nope"}),
            ):
                pass
            self.assertEqual(raised.exception.code, 1008)

    def test_correct_key_reaches_session_created(self) -> None:
        with patch.dict(os.environ, {"REALTIME_API_KEY": "s3cret"}):
            client = self._client()
            with client.websocket_connect("/v1/realtime", headers={"Authorization": "Bearer s3cret"}) as ws:
                self.assertEqual(ws.receive_json()["type"], "session.created")


if __name__ == "__main__":
    unittest.main()
