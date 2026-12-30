# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103

"""HTTP route behavior for the application server."""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
from argparse import Namespace
from pathlib import Path
from textwrap import dedent
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import urlparse

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import nemotron_voice_agent.pipecat.runtime.examples_registry as examples_registry
import nemotron_voice_agent.pipecat.runtime.server as server
from nemotron_voice_agent.pipecat.runtime.utils import clear_service_context, set_active_services
from tests.unit.realtime_sdk import realtime_sdk_connection, receive_until

# A single-gpu catalog whose first backend entry for Frontend/Backend Live (thinker-llm: super, then lightning) is down.
REALTIME_CATALOG = dedent(
    """\
    single-gpu:
      llm:
        nemotron-super:
          model_id: org/super
          base_url: http://super.test:8000/v1
          health_path: /health
        nemotron-lightning:
          model_id: org/lightning
          base_url: http://lightning.test:8000/v1
          health_path: /health
      asr:
        nemotron-asr-streaming-english:
          server: asr.test:50051
          model: asr-model
        parakeet-ctc:
          server: ctc.test:50051
          model: ctc-model
      tts:
        magpie-multilingual-tts:
          server: tts.test:50051
          model: magpie-tts-multilingual
          voice_id: Magpie.EN-US.Aria
    """
)
DOWN = frozenset({"super.test"})


class ServerRouteTests(unittest.TestCase):
    """Routes that must remain reachable when the client is built."""

    def tearDown(self) -> None:
        clear_service_context()
        set_active_services(None)

    def test_create_app_rejects_invalid_service_recipe(self) -> None:
        with (
            patch.dict(os.environ, {"SERVICE_RECIPE": "nonexistent-recipe"}),
            self.assertRaisesRegex(RuntimeError, "SERVICE_RECIPE='nonexistent-recipe' must be one of"),
        ):
            server.create_app()

    def test_deployment_returns_503_when_cloud_recipe_has_no_api_key(self) -> None:
        selection = examples_registry.Selection("all", False, tuple(examples_registry.EXAMPLES), "generic-assistant")
        with (
            patch.object(examples_registry, "_SELECTION", selection),
            patch.dict(os.environ, {"SERVICE_RECIPE": "cloud", "NVIDIA_API_KEY": ""}),
            TestClient(server.create_app()) as client,
        ):
            response = client.get("/api/deployment")
            self.assertEqual(response.status_code, 503, response.text)
            body = response.json()
            self.assertIn("detail", body)
            self.assertIn("NVIDIA_API_KEY", body["detail"])

    def test_session_config_rejects_non_string_prompt_key(self) -> None:
        selection = examples_registry.Selection("all", False, tuple(examples_registry.EXAMPLES), "generic-assistant")
        with (
            patch.object(examples_registry, "_SELECTION", selection),
            TestClient(server.create_app()) as client,
        ):
            for bad_value in (["generic_assistant"], {"k": "v"}, 123, [], {}, 0, False):
                with self.subTest(prompt_key=bad_value):
                    response = client.post("/api/session-config", json={"prompt_key": bad_value})
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertEqual(response.json(), {"detail": "prompt_key must be a string"})

    def test_single_worker_runner_ignores_inherited_web_concurrency(self) -> None:
        app = server.FastAPI()
        args = Namespace(host="127.0.0.1", port=7860)
        with patch.dict(os.environ, {"WEB_CONCURRENCY": "3"}), patch.object(server.uvicorn, "run") as run:
            server._run_single_worker(args, app, {})
            config = server.uvicorn.Config(*run.call_args.args, **run.call_args.kwargs)
        self.assertEqual(config.workers, 1)

    def test_realtime_only_serves_health_and_realtime_routes(self) -> None:
        app = server.create_app(realtime_only=True)
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json(), {"status": "ok"})
            for uri in ("/", "/docs", "/api/deployment", "/v1/live/info"):
                with self.subTest(uri=uri):
                    self.assertEqual(client.get(uri).status_code, 404)
            with client.websocket_connect("/v1/realtime") as websocket:
                self.assertEqual(websocket.receive_json()["type"], "session.created")

    def test_realtime_uses_locked_example_and_its_realtime_prompt(self) -> None:
        scenarios = (
            ("generic-assistant", "multilingual-assistant", "generic_assistant_without_tools", "generic_assistant"),
            (
                "multilingual-assistant",
                "generic-assistant",
                "multilingual_voice_assistant",
                "multilingual_voice_assistant",
            ),
        )
        for selected, requested, realtime_prompt, browser_prompt in scenarios:
            with self.subTest(example=selected):
                self._assert_locked_realtime_example(selected, requested, realtime_prompt, browser_prompt)

    def test_realtime_advertises_the_effective_registry_prompt(self) -> None:
        registry = server.examples_registry
        example_key = "generic-assistant"
        prompt_file = Path(self.enterContext(tempfile.TemporaryDirectory())) / "prompts.yaml"
        prompt_file.write_text(
            "generic_assistant:\n  content: Default prompt.\n"
            "flowershop:\n  content: Talk about flowers.\n"
            "multi_speaker_assistant:\n  content: Address each speaker.\n"
            "  default: true\n  multi_speaker_support: true\n"
            "metadata:\n  description: Has no prompt content.\n",
            encoding="utf-8",
        )

        async def check_session(expected_prompt, *, explicit_unknown=False):
            async with realtime_sdk_connection(server.create_app(realtime_only=True)) as connection:
                [created] = await receive_until(connection, "session.created", raw=True)
                self.assertEqual(created["session"]["nvidia"]["prompt_key"], expected_prompt)
                if explicit_unknown:
                    await connection.send(
                        {
                            "type": "session.update",
                            "event_id": "choose-preset",
                            "session": {"type": "realtime", "prompt": {"id": "unknown"}},
                        }
                    )
                    [warning] = await receive_until(connection, "error", raw=True)
                    self.assertEqual(warning["error"]["code"], "unknown_prompt_id")
                    self.assertEqual(warning["error"]["event_id"], "choose-preset")
                    self.assertEqual(warning["error"]["param"], "session.prompt.id")
                    self.assertIn(expected_prompt, warning["error"]["message"])
                else:
                    await connection.session.update(session={"type": "realtime"})
                [updated] = await receive_until(connection, "session.updated", raw=True)
                self.assertEqual(updated["session"]["nvidia"]["prompt_key"], expected_prompt)
                if explicit_unknown:
                    self.assertEqual(updated["session"]["prompt"]["id"], expected_prompt)

        scenarios = (
            ("flowershop", "false", "flowershop"),
            ("missing", "false", "generic_assistant"),
            ("missing", "true", "multi_speaker_assistant"),
            ("metadata", "false", "generic_assistant"),
            ("multi_speaker_assistant", "false", "generic_assistant"),
            ("multi_speaker_assistant", "true", "multi_speaker_assistant"),
        )
        for configured_prompt, diarization, expected_prompt in scenarios:
            with (
                self.subTest(configured_prompt=configured_prompt, diarization=diarization),
                patch.object(registry, "_SELECTION", registry._parse_selection(example_key, registry.EXAMPLES)),
                patch.dict(registry.EXAMPLES[example_key]["defaults"], realtime_prompt=configured_prompt),
                patch.dict(
                    os.environ,
                    {
                        "SERVICE_RECIPE": "single-gpu",
                        "NVIDIA_API_KEY": "test-key",
                        "PROMPT_FILE_PATH": str(prompt_file),
                        "ENABLE_SPEAKER_DIARIZATION": diarization,
                    },
                ),
                patch.object(registry, "resolve_bot", return_value=AsyncMock()) as resolve_bot,
                patch.object(server, "_ensure_services_ready_for_connection", new_callable=AsyncMock),
                patch(
                    "nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway.resolve_realtime_tts_voice",
                    return_value=None,
                ),
            ):
                request_modes = (False, True) if configured_prompt == "missing" else (False,)
                for explicit_unknown in request_modes:
                    asyncio.run(check_session(expected_prompt, explicit_unknown=explicit_unknown))
                self.assertEqual(resolve_bot.return_value.await_count, len(request_modes))
                for call in resolve_bot.return_value.await_args_list:
                    [runner_args] = call.args
                    self.assertEqual(runner_args.body["prompt_key"], expected_prompt)
                self.assertEqual(registry.prompt_default_key(example_key), "generic_assistant")

    def _assert_locked_realtime_example(
        self, selected: str, requested: str, realtime_prompt: str, browser_prompt: str
    ) -> None:
        received = []

        def resolve_pipeline(example):
            self.assertEqual(example["key"], selected)

            async def bot(runner_args):
                received.append(runner_args.body)

            return bot

        registry = server.examples_registry
        with (
            patch.object(registry, "_SELECTION", registry._parse_selection(selected, registry.EXAMPLES)),
            patch.dict(os.environ, {"SERVICE_RECIPE": "cloud", "NVIDIA_API_KEY": "test-key"}),
            patch.object(registry, "resolve_bot", side_effect=resolve_pipeline),
            patch.object(server, "_ensure_services_ready_for_connection", new_callable=AsyncMock),
            patch(
                "nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway.resolve_realtime_tts_voice",
                return_value=None,
            ),
            TestClient(server.create_app(realtime_only=True)) as client,
            client.websocket_connect("/v1/realtime") as websocket,
        ):
            expected = {"pipeline_mode": selected, "prompt_key": realtime_prompt}
            created = websocket.receive_json()
            self.assertEqual(created["type"], "session.created")
            self.assertEqual(created["session"]["nvidia"], expected)
            websocket.send_json(
                {
                    "type": "session.update",
                    "session": {"type": "realtime", "nvidia": {"pipeline_mode": requested}},
                }
            )
            updated = websocket.receive_json()
            self.assertEqual(updated["type"], "session.updated")
            self.assertEqual({key: updated["session"]["nvidia"][key] for key in expected}, expected)
            with self.assertRaises(WebSocketDisconnect):
                websocket.receive_json()
            [body] = received
            self.assertEqual({key: body[key] for key in expected}, expected)
            self.assertEqual(registry.prompt_default_key(selected), browser_prompt)

    def test_process_environment_takes_precedence_during_server_and_pipeline_imports(self) -> None:
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env_file = directory / ".env"
        env_file.write_text("SERVICE_RECIPE=cloud\nPIPELINE_TLS=true\nTEST_DOTENV_FALLBACK=read\n", encoding="utf-8")
        script = dedent("""\
            import importlib
            import os

            import dotenv

            load_dotenv = dotenv.load_dotenv

            def read_fixture(**kwargs):
                return load_dotenv(dotenv_path=os.environ["TEST_DOTENV_PATH"], **kwargs)

            dotenv.load_dotenv = read_fixture
            for module in (
                "runtime.server",
                "runtime.tracing",
                "examples.generic.pipeline",
                "examples.multilingual.pipeline",
                "examples.omni_assistant.pipeline",
                "examples.vision_assistant_subagents.pipeline",
                "examples.frontend_backend_live.pipeline",
            ):
                importlib.import_module(f"nemotron_voice_agent.pipecat.{module}")
                assert os.environ["SERVICE_RECIPE"] == "server", module
                assert os.environ["PIPELINE_TLS"] == "false", module
                assert os.environ["TEST_DOTENV_FALLBACK"] == "read", module
            """)
        env = dict(os.environ, SERVICE_RECIPE="server", PIPELINE_TLS="false", TEST_DOTENV_PATH=str(env_file))
        env.pop("PYTHON_DOTENV_DISABLED", None)
        env.pop("TEST_DOTENV_FALLBACK", None)
        subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=30)

    def test_realtime_rejects_tool_settings_when_the_selected_model_uses_streaming_input(self) -> None:
        async def select_streaming_slot(config, _example):
            config["base_url"] = "ws://model.test/v1/realtime"

        def close_pipeline(_example):
            async def close(runner_args):
                await runner_args.websocket.close()

            return close

        with (
            patch.object(server, "_get_default_llm_base_url", return_value="http://model.test/v1"),
            patch.object(server, "_select_unnamed_slots", side_effect=select_streaming_slot),
            patch.object(server, "_ensure_services_ready_for_connection", new_callable=AsyncMock),
            patch.object(examples_registry, "resolve_bot", side_effect=close_pipeline),
            patch(
                "nemotron_voice_agent.pipecat.runtime.gateways.realtime.gateway.resolve_realtime_tts_voice",
                return_value=None,
            ),
            TestClient(server.create_app(realtime_only=True)) as client,
            client.websocket_connect("/v1/realtime") as websocket,
        ):
            self.assertEqual(websocket.receive_json()["type"], "session.created")
            websocket.send_json(
                {
                    "type": "session.update",
                    "event_id": "register",
                    "session": {
                        "type": "realtime",
                        "tools": [{"type": "function", "name": "lookup"}],
                        "nvidia": {"pipeline_mode": "generic-assistant"},
                    },
                }
            )
            rejected = websocket.receive_json()
            self.assertEqual(rejected["type"], "error")
            self.assertEqual(rejected["error"]["code"], "invalid_session")
            self.assertEqual(rejected["error"]["event_id"], "register")
            self.assertIn("HTTP LLM", rejected["error"]["message"])
            websocket.send_json(
                {
                    "type": "session.update",
                    "event_id": "serial-policy",
                    "session": {"type": "realtime", "parallel_tool_calls": False},
                }
            )
            rejected = websocket.receive_json()["error"]
            self.assertEqual(rejected["param"], "session.parallel_tool_calls")
            self.assertEqual(rejected["event_id"], "serial-policy")
            websocket.send_json({"type": "session.update", "session": {"type": "realtime"}})
            self.assertEqual(websocket.receive_json()["type"], "session.updated")

    def test_decision_defaults_in_session_tickets(self) -> None:
        selection = examples_registry.Selection("all", False, tuple(examples_registry.EXAMPLES), "generic-assistant")
        with (
            patch.object(examples_registry, "_SELECTION", selection),
            patch.dict(os.environ, {"APP_RUNTIME": "container", "SERVICE_RECIPE": "server", "NVIDIA_API_KEY": ""}),
            patch.object(server, "_ensure_llm_ready_for_connection"),
            patch.object(server, "_ensure_asr_ready_for_connection"),
            patch.object(server, "_ensure_tts_ready_for_connection"),
            patch.object(server, "_probe_status", return_value="ready") as probe,
            TestClient(server.create_app()) as client,
        ):

            def session(**fields) -> dict:
                response = client.post("/api/session-config", json=fields)
                self.assertEqual(response.status_code, 200, response.text)
                return server.session_ticket.redeem(response.json()["ticket"]).config

            for recipe in ("server", "single-gpu"):
                with self.subTest(recipe=recipe), patch.dict(os.environ, {"SERVICE_RECIPE": recipe}):
                    listed = client.get("/api/services").json()
                    ui = {
                        "audio_decisions_id": listed["audio-decisions"][0]["id"],
                        "audio_turn_detection": "true",
                    }
                    for config in (session(), session(**ui)):
                        self.assertEqual(config["audio_turn_detection"], "true")
                        self.assertEqual(config["audio_turn_threshold"], "0.8")
                        self.assertEqual(config["audio_turn_fallback_secs"], "2")
                        self.assertEqual(config["audio_emotion_min_confidence"], "0.55")
                        self.assertEqual(config["audio_decisions_url"], "http://dialog-dcn:8610")
                        self.assertEqual(config["audio_decisions_backend"], "dialog-dcn")
                    custom = session(
                        **ui,
                        audio_turn_threshold="0.6",
                        audio_turn_fallback_secs="3",
                        audio_decisions_settings='{"emotion_min_confidence": 0.72}',
                    )
                    self.assertEqual(custom["audio_turn_threshold"], "0.6")
                    self.assertEqual(custom["audio_turn_fallback_secs"], "3")
                    self.assertEqual(custom["audio_emotion_min_confidence"], "0.72")

            probe.reset_mock()
            off = session(audio_turn_detection=False)
            self.assertEqual(off["audio_turn_detection"], "false")
            self.assertNotIn("audio_decisions_url", off)
            probe.assert_not_called()
            for status in ("starting", "offline", "error"):
                probe.return_value = status
                for config in (session(), session(**ui)):
                    self.assertEqual(config["audio_turn_detection"], "false")
                    self.assertNotIn("audio_decisions_url", config)

            probe.reset_mock()
            probe.side_effect = None
            probe.return_value = "ready"
            for env in ({"SERVICE_RECIPE": "cloud"}, {"DISABLED_SERVICE_SLOTS": "audio-decisions"}):
                with patch.dict(os.environ, env):
                    config = session()
                    self.assertNotIn("audio_decisions_url", config)
            unrelated = session(pipeline_mode="multilingual-assistant")
            self.assertNotIn("audio_decisions_url", unrelated)
            probe.assert_not_called()

    def test_health_returns_json_when_client_dist_exists(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            client_dist = Path(directory)
            (client_dist / "index.html").write_text("<html>client</html>")
            with patch.object(server, "CLIENT_DIST", client_dist):
                response = TestClient(server.create_app()).get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/json")
        self.assertEqual(response.json(), {"status": "ok"})

    def test_tools_catalog_includes_configured_browser_backend_tools(self) -> None:
        selection = examples_registry.Selection("all", False, tuple(examples_registry.EXAMPLES), "generic-assistant")
        with patch.object(examples_registry, "_SELECTION", selection), TestClient(server.create_app()) as client:
            cafe = client.get("/api/tools", params={"pipeline_mode": "frontend-backend-live"})
            generic = client.get("/api/tools", params={"pipeline_mode": "generic-assistant"})

        self.assertEqual(cafe.status_code, 200)
        tools = {tool["name"]: tool for tool in cafe.json()}
        self.assertEqual(set(tools), {"get_menu", "manage_cart", "place_order"})
        self.assertEqual({tool["scope"] for tool in tools.values()}, {"backend"})
        self.assertEqual(tools["place_order"]["parameters"]["properties"]["confirmed"]["type"], "boolean")
        self.assertEqual(generic.status_code, 200)
        self.assertTrue(any(tool["name"] == "calculate_bmi" for tool in generic.json()))
        self.assertTrue(all("scope" not in tool for tool in generic.json()))

    def test_session_config_rejects_non_string_service_ids(self) -> None:
        with TestClient(server.create_app()) as client:
            for field, value in (("llm_id", {"bad": "value"}), ("asr_id", 123), ("tts_id", True)):
                with self.subTest(field=field):
                    response = client.post("/api/session-config", json={field: value})

                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(response.json(), {"detail": f"{field} must be a string"})

    def test_a_session_ticket_starts_a_webrtc_session_on_any_worker(self) -> None:
        bot_args: list = []

        async def bot(runner_args) -> None:
            bot_args.append(runner_args)

        async def handle_web_request(*, request, webrtc_connection_callback):
            await webrtc_connection_callback(MagicMock())
            return {"sdp": "answer", "type": "answer", "pc_id": "pc"}

        offer = {"sdp": "v=0", "type": "offer"}
        with (
            patch.dict(os.environ, {"UVICORN_WORKERS": "4"}),
            patch.object(server, "_ensure_services_ready_for_connection", return_value=None),
            patch.object(server.SmallWebRTCRequestHandler, "handle_web_request", side_effect=handle_web_request),
            patch.object(examples_registry, "resolve_bot", return_value=bot),
            TestClient(server.create_app()) as issuer,
            TestClient(server.create_app()) as other_worker,
        ):
            issued = issuer.post("/api/session-config", json={"pipeline_mode": "generic-assistant"}).json()
            ticket = issued["ticket"]

            bad = other_worker.post("/api/offer", json={**offer, "requestData": {"session_ticket": ticket + "x"}})
            self.assertEqual(bad.status_code, 400)
            malformed = other_worker.post("/api/offer", content=b"not json")
            self.assertEqual(malformed.status_code, 422)
            ok = other_worker.post(
                "/api/offer",
                json={
                    **offer,
                    "requestData": {
                        "session_ticket": ticket,
                        "text_decisions_id": "self-hosted:nemotron-decision-8b",
                        "text_decisions_url": "http://evil.invalid:8000/v1",
                        "text_decisions_model_id": "evil/model",
                        "text_decisions_threshold": 0.1,
                        "text_decisions_settings": {"threshold": 0.1},
                    },
                },
            )
            self.assertEqual(ok.status_code, 200)
            snake = other_worker.post("/api/offer", json={**offer, "request_data": {"session_ticket": ticket}})
            self.assertEqual(snake.status_code, 200)

        for runner_args in bot_args:
            body = runner_args.body
            self.assertNotIn("session_ticket", body)
            for key in (
                "text_decisions_id",
                "text_decisions_url",
                "text_decisions_model_id",
                "text_decisions_threshold",
                "text_decisions_settings",
            ):
                self.assertNotIn(key, body)
            self.assertEqual(body["pipeline_mode"], "generic-assistant")
            self.assertTrue(body["session_id"].startswith(issued["session_id"] + "-"))
        session_ids = [runner_args.body["session_id"] for runner_args in bot_args]
        self.assertEqual(len(session_ids), len(set(session_ids)))
        self.assertEqual(len(bot_args), 2)

    def test_a_live_webrtc_connection_can_renegotiate_after_its_ticket_expired(self) -> None:
        class Handler(server.SmallWebRTCRequestHandler):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self._pcs_map["live-pc"] = AsyncMock()

        started: list = []

        async def handle_web_request(*, request, webrtc_connection_callback):
            if request.pc_id != "live-pc":
                await webrtc_connection_callback(MagicMock())
            return {"sdp": "answer", "type": "answer", "pc_id": request.pc_id or "new"}

        async def bot(runner_args) -> None:
            started.append(runner_args)

        offer = {"sdp": "v=0", "type": "offer"}
        with (
            patch.object(server, "_ensure_services_ready_for_connection", return_value=None),
            patch.object(server, "SmallWebRTCRequestHandler", Handler),
            patch.object(Handler, "handle_web_request", side_effect=handle_web_request),
            patch.object(examples_registry, "resolve_bot", return_value=bot),
            TestClient(server.create_app()) as client,
        ):
            ticket = client.post("/api/session-config", json={"pipeline_mode": "generic-assistant"}).json()["ticket"]
            expired = {"session_ticket": ticket}
            with patch.object(server.session_ticket.time, "time", return_value=time.time() + 3600):
                live = client.post("/api/offer", json={**offer, "pc_id": "live-pc", "requestData": expired})
                self.assertEqual(live.status_code, 200)
                self.assertEqual(live.json()["pc_id"], "live-pc")
                unknown = client.post("/api/offer", json={**offer, "pc_id": "gone", "requestData": expired})
                self.assertEqual(unknown.status_code, 400)
                fresh = client.post("/api/offer", json={**offer, "requestData": expired})
                self.assertEqual(fresh.status_code, 400)
        self.assertEqual(started, [])

    def test_the_real_webrtc_handler_exposes_the_connection_map_the_offer_route_reads(self) -> None:
        self.assertIsInstance(server.SmallWebRTCRequestHandler()._pcs_map, dict)

    def test_websocket_rejects_an_invalid_ticket_and_accepts_a_valid_one(self) -> None:
        async def bot(runner_args) -> None:
            await runner_args.websocket.send_text(runner_args.body["session_id"])

        with (
            patch.object(server, "_ensure_services_ready_for_connection", return_value=None),
            patch.object(examples_registry, "resolve_bot", return_value=bot),
            TestClient(server.create_app()) as client,
        ):
            issued = client.post("/api/session-config", json={"pipeline_mode": "generic-assistant"}).json()
            with self.assertRaises(WebSocketDisconnect) as rejected, client.websocket_connect("/api/ws?ticket=garbage"):
                pass
            self.assertEqual(rejected.exception.code, 1008)
            with client.websocket_connect(f"/api/ws?ticket={issued['ticket']}") as ws:
                self.assertTrue(ws.receive_text().startswith(issued["session_id"] + "-"))

    def test_oversized_session_config_is_rejected_with_a_clear_error(self) -> None:
        with (
            patch.object(server, "_ensure_services_ready_for_connection", return_value=None),
            TestClient(server.create_app()) as client,
        ):
            huge = {"pipeline_mode": "generic-assistant", "prompt_content": os.urandom(20_000).hex()}
            response = client.post("/api/session-config", json=huge)
        self.assertEqual(response.status_code, 413)
        self.assertIn("too large", response.json()["detail"])

    def test_prompt_layout_and_overrides_are_opt_in(self) -> None:
        selection = examples_registry.Selection("all", False, tuple(examples_registry.EXAMPLES), "generic-assistant")
        groups = [{"id": "route", "label": "Routing", "parts": [{"key": "Example.policy", "editable": True}]}]

        def load_layout(*, llm_id):
            with self.assertRaises(RuntimeError):
                asyncio.get_running_loop()
            return groups

        layout = MagicMock(side_effect=load_layout)
        resolve_hook = examples_registry.resolve_hook

        def resolve(spec, name):
            return layout if name == "ui_prompt_layout" else resolve_hook(spec, name)

        with (
            patch.object(examples_registry, "_SELECTION", selection),
            patch.object(examples_registry, "resolve_hook", side_effect=resolve),
            patch.object(server, "_ensure_services_ready_for_connection", return_value=None),
            patch.object(server.session_ticket, "issue", wraps=server.session_ticket.issue) as store,
            TestClient(server.create_app()) as client,
        ):
            live = {"pipeline_mode": "frontend-backend-live", "llm_id": "self-hosted:nemotron-lightning"}
            generic = {"pipeline_mode": "generic-assistant"}
            self.assertEqual(client.get("/api/prompt-layout", params=generic).json(), [])
            self.assertEqual(client.get("/api/prompt-layout", params=live).json(), groups)
            layout.assert_called_once_with(llm_id=live["llm_id"])

            overrides = {"Example.policy": "A new policy."}
            self.assertEqual(
                client.post("/api/session-config", json={**live, "prompt_overrides": overrides}).status_code, 200
            )
            self.assertEqual(store.call_args.args[0]["prompt_overrides"], overrides)
            self.assertEqual(
                client.post("/api/session-config", json={**generic, "prompt_overrides": overrides}).status_code, 200
            )
            self.assertNotIn("prompt_overrides", store.call_args.args[0])
            self.assertEqual(
                client.post("/api/session-config", json={**live, "prompt_overrides": [42]}).status_code, 400
            )
            rejected = client.post(
                "/api/session-config", json={**live, "prompt_overrides": {"Example.readonly": "New text"}}
            )
            self.assertEqual(rejected.status_code, 400)
            self.assertEqual(rejected.json()["detail"], "Prompt 'Example.readonly' is not editable for this session")

    def test_transcribe_language_endpoint_uses_static_catalog_without_grpc(self) -> None:
        transcribe = {"asr_type": "transcribe", "supported_languages": ["de", "hi", "es"]}
        with (
            patch.object(server, "load_service_entry_by_id", return_value=transcribe),
            patch.object(server, "load_service_entry", return_value={"supported_languages": ["de", "es"]}),
            patch(
                "nemotron_voice_agent.pipecat.shared.prewarm.prewarm_tts",
                return_value={"languages": ["de-DE", "hi-IN", "fr-FR"]},
            ),
            patch("nemotron_voice_agent.pipecat.shared.prewarm.prewarm_asr") as probe,
            TestClient(server.create_app()) as client,
        ):
            response = client.get(
                "/api/tts-config",
                params={
                    "pipeline_mode": "multilingual-assistant",
                    "asr_id": "self-hosted:nemotron-transcribe",
                    "asr_server": "http://nim/v1",
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["languages"], ["de-DE"])
        probe.assert_not_called()

    def test_transcribe_api_defaults_to_session_locale_and_preserves_explicit_locale(self) -> None:
        with patch.dict(os.environ, {"SERVICE_RECIPE": "server"}):
            for mode, requested, expected in (
                ("multilingual-assistant", None, "de-DE"),
                ("multilingual-assistant", "", "de-DE"),
                ("multilingual-assistant", "es-ES", "es-ES"),
                ("generic-assistant", None, "en-US"),
            ):
                with self.subTest(mode=mode, language=requested):
                    body = {"pipeline_mode": mode, "asr_id": "self-hosted:nemotron-transcribe"}
                    if requested is not None:
                        body["asr_language_code"] = requested
                    config = server._sanitize_session_config(body)
                    self.assertEqual(config["asr_language_code"], expected)

    def test_language_endpoint_probes_selected_asr_when_only_id_is_supplied(self) -> None:
        selected = {"server": "selected:50052", "model": "selected-model", "function_id": "selected-function"}
        with (
            patch.object(server, "load_service_entry_by_id", return_value=selected),
            patch("nemotron_voice_agent.pipecat.shared.prewarm.prewarm_tts", return_value={"languages": ["de-DE"]}),
            patch(
                "nemotron_voice_agent.pipecat.shared.prewarm.prewarm_asr", return_value={"languages": ["de-DE"]}
            ) as probe,
            TestClient(server.create_app()) as client,
        ):
            response = client.get(
                "/api/tts-config",
                params={"pipeline_mode": "multilingual-assistant", "asr_id": "self-hosted:parakeet-rnnt"},
            )
        self.assertEqual(response.status_code, 200)
        probe.assert_called_once_with("selected:50052", "selected-model", "selected-function")


class RealtimeRouteTests(unittest.TestCase):
    """WS ``/v1/realtime`` on its catalog's services, reached through the network calls of their probes."""

    def setUp(self) -> None:
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / "services.yaml").write_text(REALTIME_CATALOG, encoding="utf-8")
        (directory / "settings.yaml").write_text("{}\n", encoding="utf-8")
        env = {"SERVICES_PATH": str(directory / "services.yaml"), "SERVICE_RECIPE": "single-gpu", "NVIDIA_API_KEY": ""}
        self.enterContext(patch.dict(os.environ, {**env, "APP_RUNTIME": "container", "LIVE_ENABLED": "false"}))
        self.probed: list[str] = []
        self.bodies: list[dict] = []
        self.down: frozenset[str] = DOWN
        self.enterContext(patch("urllib.request.urlopen", self.urlopen))
        self.enterContext(patch("socket.create_connection", self.connect))
        self.enterContext(patch("nemotron_voice_agent.pipecat.shared.prewarm.prewarm_tts", return_value={}))
        self.enterContext(patch.object(examples_registry, "resolve_bot", lambda example: self.bot))

    def tearDown(self) -> None:
        clear_service_context()
        set_active_services(None)

    def urlopen(self, url: str, timeout: float | None = None) -> MagicMock:
        host = urlparse(url).hostname
        self.probed.append(host)
        if host in self.down:
            raise urllib.error.URLError(socket.gaierror())  # an unresolvable host: the service is not running
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"status":"ready"}'
        return response

    def connect(self, address: tuple[str, int], timeout: float | None = None) -> MagicMock:
        self.probed.append(address[0])
        return MagicMock()

    async def bot(self, runner_args) -> None:
        self.bodies.append(runner_args.body)

    def start_bot(self, nvidia: dict) -> dict:
        """Start a Realtime session whose ``session.nvidia`` is ``nvidia``; return the body its bot starts with."""
        with TestClient(server.create_app()) as client, client.websocket_connect("/v1/realtime") as ws:
            self.assertEqual(ws.receive_json()["type"], "session.created")
            ws.send_json({"type": "session.update", "session": {"type": "realtime", "nvidia": nvidia}})
            self.assertEqual(ws.receive_json()["type"], "session.updated")
            with self.assertRaises(WebSocketDisconnect):
                ws.receive_json()  # the route closes the socket once its bot returns
        [body] = self.bodies
        return body

    def test_a_slot_the_session_cannot_name_starts_on_the_entry_the_ui_selects(self) -> None:
        # Its readiness check passes on that entry; an entry the session names itself is kept.
        for down, selected in ((DOWN, "lightning"), (frozenset(), "super")):
            with self.subTest(down=sorted(down)):
                server._seen_service_targets.clear()
                server._failed_service_targets.clear()
                self.down, self.bodies = down, []
                body = self.start_bot({"pipeline_mode": "frontend-backend-live", "asr_id": "self-hosted:parakeet-ctc"})
                backend = (body["thinker_llm_id"], body["thinker_base_url"])
                self.assertEqual(backend, (f"self-hosted:nemotron-{selected}", f"http://{selected}.test:8000/v1"))
                self.assertEqual((body["asr_id"], body["asr_server"]), ("self-hosted:parakeet-ctc", "ctc.test:50051"))

    def test_an_example_whose_slots_a_session_can_name_lists_no_services(self) -> None:
        # Only the entries it starts on are probed; a listing would probe each entry of its slots.
        body = self.start_bot({"pipeline_mode": "generic-assistant"})
        self.assertEqual(sorted(set(self.probed)), ["asr.test", "lightning.test", "tts.test"])
        self.assertNotIn("thinker_llm_id", body)

    def test_readiness_failure_hides_address_and_accepts_retry(self) -> None:
        server._seen_service_targets.clear()
        server._failed_service_targets.clear()
        self.down = frozenset({"lightning.test"})
        request = {
            "type": "session.update",
            "event_id": "readiness-check",
            "session": {"type": "realtime", "nvidia": {"pipeline_mode": "generic-assistant"}},
        }
        with TestClient(server.create_app()) as client, client.websocket_connect("/v1/realtime") as ws:
            self.assertEqual(ws.receive_json()["type"], "session.created")
            ws.send_json(request)
            failure = ws.receive_json()
            self.assertEqual(failure["type"], "error")
            self.assertEqual(
                failure["error"],
                {
                    "type": "server_error",
                    "code": "services_not_ready",
                    "event_id": "readiness-check",
                    "message": "Selected LLM service is unavailable.",
                },
            )
            self.assertIn("lightning.test", self.probed)
            self.assertFalse(self.bodies)
            self.down = frozenset()
            ws.send_json({**request, "event_id": "ready-retry"})
            self.assertEqual(ws.receive_json()["type"], "session.updated")
            with self.assertRaises(WebSocketDisconnect) as close:
                ws.receive_json()
            self.assertEqual(close.exception.code, 1000)
        self.assertEqual(len(self.bodies), 1)

    def test_pipeline_failure_hides_details_and_closes_with_internal_error(self) -> None:
        async def crash(_runner_args) -> None:
            raise RuntimeError("Fixture pipeline exception at /private/service.yml")

        request = {
            "type": "session.update",
            "event_id": "pipeline-start",
            "session": {"type": "realtime", "nvidia": {"pipeline_mode": "generic-assistant"}},
        }
        with (
            patch.object(examples_registry, "resolve_bot", return_value=crash),
            TestClient(server.create_app()) as client,
            client.websocket_connect("/v1/realtime") as ws,
        ):
            self.assertEqual(ws.receive_json()["type"], "session.created")
            ws.send_json(request)
            self.assertEqual(ws.receive_json()["type"], "session.updated")
            failure = ws.receive_json()
            self.assertEqual(failure["type"], "error")
            self.assertEqual(
                failure["error"],
                {
                    "type": "server_error",
                    "code": "runtime_error",
                    "event_id": "pipeline-start",
                    "message": "The Realtime pipeline failed.",
                },
            )
            with self.assertRaises(WebSocketDisconnect) as close:
                ws.receive_json()
            self.assertEqual(close.exception.code, 1011)
