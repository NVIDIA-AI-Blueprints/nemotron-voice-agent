# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102

import asyncio
import unittest

import httpx

from nemotron_voice_agent.pipecat.shared.text_decision_client import TextDecisionClient


class TextDecisionClientTests(unittest.TestCase):
    def test_decide_parses_multiple_choices_and_confidences(self) -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["body"] = request.read().decode("utf-8")
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "turn_action": {"choice": "analyze_attachment", "confidence": 0.98},
                        "media_analysis_action": {"choice": "rerun", "confidence": 0.94},
                    }
                },
            )

        async def run() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
                client = TextDecisionClient(
                    base_url="http://decision-host:8000/v1/",
                    model_id="test/decision-model",
                    http_client=http_client,
                )
                result = await client.decide(
                    state={"latest_user_utterance": "Check the bottom left of the image again"},
                    questions={
                        "turn_action": {"type": "choice", "instructions": "pick", "criteria": {"respond": "r"}},
                    },
                )
                assert result is not None
                self.assertEqual(captured["url"], "http://decision-host:8000/v1/systemone")
                self.assertEqual(result.choice("turn_action"), "analyze_attachment")
                self.assertEqual(result.choice("media_analysis_action"), "rerun")
                self.assertAlmostEqual(result.confidence("turn_action") or 0.0, 0.98)
                self.assertEqual(result.choice("missing", "fallback"), "fallback")

        asyncio.run(run())

    def test_decide_returns_none_on_http_error(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="service unavailable")

        async def run() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
                client = TextDecisionClient(
                    base_url="http://decision-host:8000/v1",
                    model_id="test/decision-model",
                    http_client=http_client,
                )
                result = await client.decide(state={}, questions={})
                self.assertIsNone(result)

        asyncio.run(run())

    def test_decide_returns_none_on_malformed_payload(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"unexpected": {}})

        async def run() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
                client = TextDecisionClient(
                    base_url="http://decision-host:8000/v1",
                    model_id="test/decision-model",
                    http_client=http_client,
                )
                result = await client.decide(state={}, questions={})
                self.assertIsNone(result)

        asyncio.run(run())

    def test_boolean_confidence_is_ignored(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"answers": {"turn_action": {"choice": "respond", "confidence": True}}})

        async def run() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
                client = TextDecisionClient(
                    base_url="http://decision-host:8000/v1",
                    model_id="test/decision-model",
                    http_client=http_client,
                )
                result = await client.decide(state={}, questions={})
                assert result is not None
                self.assertEqual(result.choice("turn_action"), "respond")
                self.assertIsNone(result.confidence("turn_action"))

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
