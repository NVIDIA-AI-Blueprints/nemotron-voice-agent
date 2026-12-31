# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the LiveKit-facing media edge using the real SDK and SDP peer."""

import asyncio
import sys
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import yaml
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from fastapi.testclient import TestClient
from livekit import rtc
from livekit.agents import AgentSession, stt
from livekit.agents.voice import CloseEvent, CloseReason, ErrorEvent

from nemotron_voice_agent.core.delegation.backend.harness import source as harness_source
from nemotron_voice_agent.core.fbl_decision_models import (
    AudioDecisionEndpoint,
    DecisionModelEndpoints,
    TextDecisionEndpoint,
)
from nemotron_voice_agent.core.fbl_prompts import FBL_PROMPT_FILE
from nemotron_voice_agent.core.live.gateway import LiveSettings
from nemotron_voice_agent.core.live.gateway.websocket import MAX_EVENT_BYTES
from nemotron_voice_agent.core.live.protocol import AudioFormat, SessionConfig
from nemotron_voice_agent.core.live.protocol.config import (
    DEFAULT_RECONNECT_GRACE_SECONDS,
    MAX_RECONNECT_GRACE_SECONDS,
)
from nemotron_voice_agent.livekit.examples.frontend_backend_live import backend, gateway
from nemotron_voice_agent.livekit.examples.frontend_backend_live.adapter import LiveAdapter
from nemotron_voice_agent.livekit.examples.frontend_backend_live.gateway import create_app
from nemotron_voice_agent.livekit.examples.frontend_backend_live.media import AudioIn, AudioOut, WireAudio
from nemotron_voice_agent.livekit.examples.frontend_backend_live.peer import LivePeer, OutboundTrack
from nemotron_voice_agent.livekit.examples.generic_assistant.scenarios import get_scenario, scenario_catalog


@pytest.mark.parametrize("wire_format", ["audio/pcm", "audio/pcmu", "audio/pcma"])
def test_wire_audio_preserves_sample_count(wire_format):
    """The negotiated formats carry the same amount of mono audio after decoding."""
    codec = WireAudio(AudioFormat(type=wire_format))
    pcm = b"\0\x10" * (codec.rate // 50)
    wire = codec.encode(pcm)

    assert len(wire) == len(pcm) // (1 if wire_format == "audio/pcm" else 2)
    decoded = codec.decode(wire)
    assert len(decoded) == len(pcm)
    assert any(decoded)


def test_mute_updates_the_clock_and_drops_buffered_audio():
    """A later turn never receives older audio queued before or during mute."""

    async def run():
        stamps = []

        async def advance(ms):
            stamps.append(ms)

        source = AudioIn(advance)
        older = rtc.AudioFrame(b"\x01\0" * 480, 24000, 1, 480)
        await source.feed(older)
        source.mute(True)
        await source.feed(older)
        source.mute(False)
        latest = rtc.AudioFrame(b"\x02\0" * 480, 24000, 1, 480)
        await source.feed(latest)
        assert await anext(source) is latest
        assert stamps == [20, 40, 60]

    asyncio.run(run())


@pytest.mark.parametrize("blocked_at", ["queue", "clock", "muted_clock"])
def test_mute_discards_frames_whose_feed_is_in_flight(blocked_at):
    """Only fresh frames reach LiveKit after a mute cycle, even when feed was suspended."""

    async def run():
        stamps = []
        entered_clock = asyncio.Event()
        release_clock = asyncio.Event()
        in_flight_ms = None

        async def advance(ms):
            stamps.append(ms)
            if ms == in_flight_ms:
                entered_clock.set()
                if blocked_at != "queue":
                    await release_clock.wait()

        source = AudioIn(advance)
        older = rtc.AudioFrame(b"\x01\0" * 480, 24000, 1, 480)
        filled = source._frames.maxsize if blocked_at == "queue" else 0
        for _ in range(filled):
            await source.feed(older)
        if blocked_at == "muted_clock":
            source.mute(True)
        in_flight_ms = (filled + 1) * 20
        pending = asyncio.create_task(source.feed(older))
        await entered_clock.wait()
        assert not pending.done()

        if blocked_at != "muted_clock":
            source.mute(True)
        source.mute(False)
        release_clock.set()
        await pending
        latest = rtc.AudioFrame(b"\x02\0" * 480, 24000, 1, 480)
        await source.feed(latest)

        assert await anext(source) is latest
        assert stamps == list(range(20, in_flight_ms + 21, 20))

    asyncio.run(run())


def test_playback_sends_the_final_short_packet_and_reports_a_failed_write():
    """Small tails drain and rejected audio cannot be settled as played."""

    async def run():
        packets, failures = [], []

        async def send(data):
            packets.append(data)
            return len(packets) != 3

        sink = AudioOut(24000, send, lambda: failures.append(True))
        frame = rtc.AudioFrame(b"\x01\0" * 600, 24000, 1, 600)
        await sink.capture_frame(frame)
        sink.flush()
        complete = await sink.wait_for_playout()
        assert complete.playback_position == pytest.approx(0.025)
        assert not complete.interrupted
        assert [len(packet) for packet in packets] == [960, 240]
        await sink.capture_frame(frame)
        failed = await sink.wait_for_playout()
        assert failed.interrupted
        assert failed.playback_position == 0
        assert failures == [True]

    asyncio.run(run())


def test_livekit_can_pause_and_resume_the_direct_audio_sink():
    """A possible false interruption keeps audio queued until LiveKit resumes playback."""

    async def run():
        sent = []

        async def write(pcm):
            sent.append(pcm)
            return True

        sink = AudioOut(24000, write, lambda: pytest.fail("write failed"))
        sink.pause()
        capture = asyncio.create_task(sink.capture_frame(rtc.AudioFrame(b"\x01\0" * 480, 24000, 1, 480)))
        await asyncio.sleep(0)
        assert not sent
        sink.resume()
        await capture
        sink.flush()
        played = await sink.wait_for_playout()
        assert len(sent) == 1
        assert played.playback_position == pytest.approx(0.02)

    asyncio.run(run())


def test_livekit_voice_service_error_only_becomes_terminal_when_the_sdk_closes():
    """The SDK can survive exhausted service retries on an individual turn."""

    async def run():
        sdk = AgentSession()
        session = SimpleNamespace(input_ms=0, is_active=lambda: True, report_error=AsyncMock(), request_close=Mock())
        adapter = LiveAdapter(SessionConfig(model="live-1"), None, "", None)
        adapter.frontend = SimpleNamespace(session=sdk)
        adapter._wire_events(session)
        fault = stt.STTError(timestamp=0, label="ASR", error=OSError("service unavailable"), recoverable=False)

        try:
            sdk.emit("error", ErrorEvent(error=fault, source=None))
            await asyncio.gather(*adapter._tasks)
            assert [call.kwargs.get("fatal", False) for call in session.report_error.await_args_list] == [False]
            session.request_close.assert_not_called()

            sdk.emit("close", CloseEvent(reason=CloseReason.ERROR, error=fault))
            await asyncio.gather(*adapter._tasks)
            assert [call.kwargs.get("fatal", False) for call in session.report_error.await_args_list] == [False, True]
            session.request_close.assert_called_once_with("connection_lost")
        finally:
            adapter._closed = True
            await sdk.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("transport", ["websocket", "webrtc"])
def test_failed_audio_reader_reports_error_and_requests_gateway_close(transport):
    """Loss of the only media reader cannot leave a half-open session."""

    async def run():
        frame = rtc.AudioFrame(b"\x01\0" * 480, 24000, 1, 480)

        async def audio():
            yield frame

        socket = SimpleNamespace(
            receive=AsyncMock(return_value={"type": "websocket.receive", "bytes": bytes(frame.data)}),
            handle=AsyncMock(return_value=bytes(frame.data)),
        )
        peer = SimpleNamespace(audio=audio) if transport == "webrtc" else None
        session = SimpleNamespace(
            socket=None if peer else socket, is_active=lambda: True, report_error=AsyncMock(), request_close=Mock()
        )
        adapter = LiveAdapter(SessionConfig(model="live-1"), None, "", peer)
        adapter.input = SimpleNamespace(feed=AsyncMock(side_effect=OSError("media input failed")))

        if peer:
            await adapter._read_peer(session)
        else:
            await adapter._read_socket(session, WireAudio(AudioFormat()))
        assert session.report_error.await_args.kwargs == {"fatal": True}
        session.request_close.assert_called_once_with("connection_lost")

    asyncio.run(run())


def test_websocket_disconnect_leaves_close_policy_to_the_gateway():
    """The socket's disconnect code stays available to gateway close handling."""

    async def run():
        socket = SimpleNamespace(receive=AsyncMock(return_value={"type": "websocket.disconnect", "code": 1001}))
        session = SimpleNamespace(socket=socket, report_error=AsyncMock(), request_close=Mock())
        adapter = LiveAdapter(SessionConfig(model="live-1"), None, "", None)

        await adapter._read_socket(session, WireAudio(AudioFormat()))

        session.report_error.assert_not_awaited()
        session.request_close.assert_not_called()

    asyncio.run(run())


def test_idle_writer_failure_requests_gateway_close():
    """A failed write between spoken replies still ends the broken media session."""

    async def run():
        session = SimpleNamespace(
            is_active=lambda: True,
            send_output_audio=AsyncMock(side_effect=OSError("media output failed")),
            report_error=AsyncMock(),
            request_close=Mock(),
        )
        adapter = LiveAdapter(SessionConfig(model="live-1"), None, "", None)
        adapter.output = SimpleNamespace(active=False)

        await adapter._idle_audio(session, WireAudio(AudioFormat()))

        assert session.report_error.await_args.kwargs == {"fatal": True}
        session.request_close.assert_called_once_with("connection_lost")

    asyncio.run(run())


def test_raw_sdp_peer_accepts_a_live_data_channel_and_audio():
    """The gateway's direct SDP path carries media and events without a LiveKit room."""

    async def run():
        async with asyncio.timeout(8):
            client = RTCPeerConnection(RTCConfiguration(iceServers=[]))
            peer = LivePeer([])
            arrived = asyncio.get_running_loop().create_future()
            received_track = asyncio.get_running_loop().create_future()
            opened = asyncio.Event()
            channel = client.createDataChannel("events")
            channel.on("open", opened.set)
            client.addTrack(OutboundTrack())

            @client.on("track")
            def on_track(track):
                received_track.set_result(track)

            @peer.event_handler("client-event")
            async def event(_peer, body):
                arrived.set_result(body)

            try:
                await client.setLocalDescription(await client.createOffer())
                await peer.initialize(client.localDescription.sdp, "offer")
                await client.setRemoteDescription(RTCSessionDescription(**peer.get_answer()))
                await opened.wait()
                channel.send('{"type":"session.close"}')
                assert await arrived == {"type": "session.close"}
                inbound = peer.audio()
                try:
                    audio = await anext(inbound)
                    assert audio.num_channels == 1
                    assert audio.sample_rate == 48000
                    assert await peer.send_audio(bytes(1920))
                    assert (await (await received_track).recv()).samples > 0
                finally:
                    await inbound.aclose()
            finally:
                await peer.close_after_drain()
                await client.close()

    asyncio.run(run())


def test_gateway_requires_a_token_and_describes_the_livekit_frontend():
    """The LiveKit example mounts existing Live routes behind the same auth gate."""
    with pytest.raises(ValueError, match="LIVE_API_TOKEN"):
        create_app(LiveSettings())

    async def check_info():
        app = create_app(LiveSettings(api_token="test-token"))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            assert (await client.get("/v1/live/info")).status_code == 401
            reply = await client.get("/v1/live/info", headers={"Authorization": "Bearer test-token"})
        assert reply.status_code == 200
        info = reply.json()
        assert info["frontend"]["adapter"] == "livekit"
        assert info["reconnect"] == {
            "version": 1,
            "transports": [],
            "delegation": ["responses"],
            "default_grace_seconds": DEFAULT_RECONNECT_GRACE_SECONDS,
            "max_grace_seconds": MAX_RECONNECT_GRACE_SECONDS,
            "process_local": True,
            "requires_negotiation": True,
        }

    asyncio.run(check_info())


@pytest.mark.parametrize("token", [None, " \t "])
def test_gateway_refuses_to_start_without_an_api_token(monkeypatch, token):
    """Reject missing or blank credentials before starting the HTTP server."""
    monkeypatch.setattr(sys, "argv", ["nva-livekit-gateway"])
    monkeypatch.setattr(gateway, "load_dotenv", lambda: None)
    if token is None:
        monkeypatch.delenv("LIVE_API_TOKEN", raising=False)
    else:
        monkeypatch.setenv("LIVE_API_TOKEN", token)
    run = Mock()
    monkeypatch.setattr(gateway.uvicorn, "run", run)

    with pytest.raises(ValueError, match="LIVE_API_TOKEN"):
        gateway.main()

    run.assert_not_called()


requires_fabric = pytest.mark.skipif(find_spec("nemo_fabric") is None, reason="Fabric SDK is optional")


@pytest.mark.parametrize(
    ("missing", "overrides", "error"),
    [
        ("nemo_fabric", {}, r"missing: nemo_fabric.*uv sync --group fabric"),
        ("mcp", {}, r"missing: mcp.*uv sync --group fabric"),
        (
            None,
            {"models": {"default": {"provider": "custom"}}},
            r"backend\.harness\.fabric\.models\.default\.model.*Field required",
        ),
        (
            None,
            {"models": {"default": {"provider": "custom", "api_key": "TEST-PRIVATE-VALUE"}}},
            r"backend\.harness\.fabric\.models\.default.*use api_key_env",
        ),
        pytest.param(
            None,
            {"models": {"default": {"provider": "TEST-PRIVATE-VALUE", "model": "test/fabric-worker"}}},
            r"backend\.harness\.fabric\.models\.default\.provider.*Fabric SDK",
            marks=requires_fabric,
        ),
        pytest.param(
            None,
            {"tools": {"enabled": ["TEST-PRIVATE-VALUE"], "blocked": ["TEST-PRIVATE-VALUE"]}},
            r"backend\.harness\.fabric\.tools.*Fabric SDK",
            marks=requires_fabric,
        ),
        pytest.param(None, {}, None, marks=requires_fabric),
    ],
)
def test_gateway_validates_fabric_before_serving(monkeypatch, missing, overrides, error):
    """Check the selected Fabric profile at startup without building the backend."""
    config = backend.example_config()
    config["core"]["backend"].update(
        adapter="harness",
        harness={
            "protocol": "fabric",
            "fabric": {
                "harness": {"adapter_id": "test.fabric.worker"},
                "models": {"default": {"provider": "custom", "model": "test/fabric-worker"}},
                **overrides,
            },
        },
    )
    monkeypatch.setattr(backend, "example_config", lambda: config)
    monkeypatch.setattr(harness_source, "find_spec", lambda name: None if name == missing else object())
    load = Mock(return_value=SimpleNamespace(recipe="server", llm_model="test/frontend"))
    monkeypatch.setattr(gateway, "load_config", load)
    monkeypatch.setattr(gateway, "backend_models", lambda _: ["test/direct-backend"])
    build = Mock(side_effect=AssertionError("The gateway must build Core lazily"))
    monkeypatch.setattr(gateway, "create_core", build)
    load_prompts = Mock(wraps=backend.load_prompts)
    monkeypatch.setattr(backend, "load_prompts", load_prompts)

    settings = LiveSettings(api_token="test-token")
    if error:
        with pytest.raises(ValueError, match=error) as refused:
            create_app(settings)
        assert "TEST-PRIVATE-VALUE" not in str(refused.value)
        load.assert_not_called()
    else:
        app = create_app(settings)
        load_prompts.assert_called_once_with()
        with TestClient(app) as client:
            headers = {"Authorization": "Bearer test-token"}
            info = client.get("/v1/live/info", headers=headers).json()
            assert info["backend_models"] == ["test/fabric-worker"]
            assert info["one_shot_models"] == ["test/direct-backend"]
            session = {
                "model": "live-1",
                "delegation": {"type": "responses", "responses": {"model": "test/direct-backend"}},
            }
            peer = Mock(side_effect=AssertionError("The peer must not be built"))
            monkeypatch.setattr(gateway, "LivePeer", peer)
            response = client.post(
                "/v1/live/sessions",
                json={
                    "transport": {"type": "webrtc", "sdp": "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n"},
                    "session": session,
                },
                headers=headers,
            )
            assert response.status_code == 400
            assert response.json()["error"]["param"] == "session.delegation.responses.model"
            peer.assert_not_called()
    build.assert_not_called()


def test_gateway_starts_one_worker_even_with_host_concurrency(monkeypatch):
    """The standalone entry point must keep its stateful routes in one process."""
    monkeypatch.setattr(sys, "argv", ["nva-livekit-gateway"])
    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    monkeypatch.setenv("UVICORN_WORKERS", "4")
    monkeypatch.setenv("LIVE_API_TOKEN", "test-token")
    monkeypatch.setenv("SERVICE_RECIPE", "server")
    monkeypatch.setattr(gateway, "load_dotenv", lambda: None)
    launched = []
    monkeypatch.setattr(
        gateway.uvicorn, "run", lambda app, **options: launched.append(gateway.uvicorn.Config(app, **options))
    )

    gateway.main()

    (config,) = launched
    assert config.workers == 1
    assert config.ws_per_message_deflate is False
    assert config.ws_max_size == MAX_EVENT_BYTES

    async def check_routes():
        bearer = {"Authorization": "Bearer test-token"}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=config.app), base_url="http://localhost"
        ) as client:
            for headers, status in (
                ({}, 401),
                ({"Authorization": "Bearer wrong-token"}, 401),
                ({**bearer, "Origin": "https://other.example"}, 403),
            ):
                assert (await client.get("/v1/live/info", headers=headers)).status_code == status
                assert (await client.post("/v1/live/sessions", headers=headers, json={})).status_code == status
            assert (await client.get("/v1/live/info", headers=bearer)).status_code == 200

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://localhost"
        ) as client:
            assert (await client.get("/v1/live/info", headers=bearer)).status_code == 404

    asyncio.run(check_routes())


def test_livekit_gateway_uses_one_current_catalog_per_session(tmp_path, monkeypatch):
    """An edited catalog applies to the next session without changing the previous session's prompts."""
    path = tmp_path / "prompts.yaml"
    catalog = yaml.safe_load(FBL_PROMPT_FILE.read_text(encoding="utf-8"))
    groups = catalog["agent_prompts"]
    groups["Talker"]["generic"]["content"] = "First Talker policy."
    groups["Cascade"]["writer_rules"]["content"] = "First Writer policy."
    path.write_text(yaml.safe_dump(catalog), encoding="utf-8")
    monkeypatch.setenv("PROMPT_FILE_PATH", str(path))
    factories = []
    monkeypatch.setattr(gateway, "mount_live", lambda _app, *, factory, **_options: factories.append(factory))
    create_app(LiveSettings(api_token="test-token"))
    (factory,) = factories
    config = SessionConfig.model_validate({"model": "live-1"})

    async def run():
        first = await factory(config, "websocket", None)
        groups["Talker"]["generic"]["content"] = "Edited Talker policy."
        groups["Cascade"]["writer_rules"]["content"] = "Edited Writer policy."
        path.write_text(yaml.safe_dump(catalog), encoding="utf-8")
        second = await factory(config, "websocket", None)
        override = await factory(
            config.model_copy(update={"instructions": "Application instructions."}), "websocket", None
        )
        for parts, version in ((first, "First"), (second, "Edited")):
            frontend = parts.frontend
            assert frontend.instructions == f"{version} Talker policy."
            assert frontend.frontend_options["prompts"].cascade.writer_rules == f"{version} Writer policy."
        assert override.frontend.instructions == "Application instructions."

    asyncio.run(run())


def test_livekit_gateway_passes_ready_decision_services_to_the_frontend(monkeypatch):
    """Use the deployed decision endpoints when composing a LiveKit Live session."""
    audio = AudioDecisionEndpoint("http://dialog-dcn:8610", 0.8)
    text = TextDecisionEndpoint("http://decision:8000/v1", "decision-8b", "shadow", 0.95, 0.3)
    ready = AsyncMock(return_value=DecisionModelEndpoints(audio, text))
    monkeypatch.setattr(gateway, "frontend_decision_models", ready)
    factories = []
    monkeypatch.setattr(gateway, "mount_live", lambda _app, *, factory, **_options: factories.append(factory))
    create_app(LiveSettings(api_token="test-token"))
    (factory,) = factories

    parts = asyncio.run(factory(SessionConfig.model_validate({"model": "live-1"}), "websocket", None))

    ready.assert_awaited_once_with(parts.frontend.models.recipe)
    assert parts.frontend.frontend_options["audio_decision"] == audio
    assert parts.frontend.frontend_options["text_decision"] == text


@pytest.mark.parametrize(
    ("recipe", "override", "frontend_model", "worker_model", "budget_field"),
    [
        ("server", None, "nemotron-3.5-super-vl-120b-a12b", "nemotron-3.5-super-vl-120b-a12b", None),
        (
            "single-gpu",
            None,
            "nemotron-3.5-lightning-30b-a3b",
            "nemotron-3.5-lightning-30b-a3b",
            "thinking_token_budget",
        ),
        ("cloud", None, "nemotron-3.5-lightning-30b-a3b", "nemotron-3.5-super-vl-120b-a12b", None),
        ("cloud", "nemotron-super", "nemotron-3.5-super-vl-120b-a12b", "nemotron-3.5-super-vl-120b-a12b", None),
        (
            "cloud",
            "nemotron-lightning",
            "nemotron-3.5-lightning-30b-a3b",
            "nemotron-3.5-lightning-30b-a3b",
            "reasoning_budget",
        ),
    ],
)
def test_livekit_fbl_recipe_defaults_apply_reasoning_by_role(
    monkeypatch, recipe, override, frontend_model, worker_model, budget_field
):
    """Resolve the frontend and Worker defaults and apply reasoning by role."""
    monkeypatch.setenv("SERVICE_RECIPE", recipe)
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    if override:
        monkeypatch.setenv("LLM_SERVICE", override)
    else:
        monkeypatch.delenv("LLM_SERVICE", raising=False)
    load_config = gateway.load_config
    build_core = backend.build_core

    def check_frontend(**kwargs):
        config = load_config(**kwargs)
        assert config.llm_extra_body["chat_template_kwargs"]["enable_thinking"] is False
        return config

    def check_backend(settings, *, endpoints, defaults, observe):
        assert defaults.model == f"nvidia/{worker_model}"
        selected = endpoints(defaults.model)
        assert selected == endpoints(None)
        body = selected.extra_params["extra_body"]
        assert body["chat_template_kwargs"] == {"enable_thinking": True}
        if budget_field:
            assert body[budget_field] == 256
        return build_core(settings, endpoints=endpoints, defaults=defaults, observe=observe)

    monkeypatch.setattr(gateway, "load_config", check_frontend)
    monkeypatch.setattr(backend, "build_core", check_backend)

    async def check_live_and_cafe():
        app = create_app(LiveSettings(api_token="test-token"))
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client,
        ):
            reply = await client.get("/v1/live/info", headers={"Authorization": "Bearer test-token"})
            assert reply.status_code == 200
            assert reply.json()["frontend"]["model"] == f"nvidia/{frontend_model}"
        core = backend.create_core(recipe, cafe=True)
        await core.aclose()

    asyncio.run(check_live_and_cafe())


def test_backend_discovery_and_model_overrides_use_the_same_registry_entries(monkeypatch):
    """Resolve advertised Lightning IDs through the LiveKit service and refuse unconfigured models."""
    monkeypatch.delenv("LLM_SERVICE", raising=False)
    lightning = "nvidia/nemotron-3.5-lightning-30b-a3b"
    super_vl = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert backend.backend_models("server") == [super_vl, lightning]

    async def check_endpoints():
        core = backend.create_core("server")
        try:
            endpoints = core.service.backend.source.endpoints
            assert endpoints(None).model == super_vl
            assert endpoints(lightning) == endpoints("nemotron-lightning")
            assert endpoints(lightning).base_url == "http://nvidia-llm:8000/v1"
            for model in ("nemotron-lightning-dynamo", "nemotron-bolt-4b", "nvidia/nemotron-3.5-bolt-e4b"):
                with pytest.raises(LookupError, match="Unknown backend model"):
                    endpoints(model)
        finally:
            await core.aclose()

    asyncio.run(check_endpoints())


def test_cafe_frontend_uses_the_delegation_display_label(monkeypatch):
    """Use Core's configured label to match a Café screen update to its receiver."""
    config = backend.example_config()
    label = "custom-cafe-display"
    config["cafe_core"]["delegation"] = {**config["cafe_core"]["delegation"], "display_label": label}
    monkeypatch.setattr(backend, "example_config", lambda: config)
    assert backend.frontend_settings(cafe=True)["display_label"] == label


@pytest.mark.parametrize("enabled_value", ["1", " TrUe ", "yes", "on"])
def test_native_cafe_preset_is_opt_in_and_exposes_its_tools(monkeypatch, enabled_value):
    """The same UI can offer delegated café service when the deployment enables it."""
    from nemotron_voice_agent.livekit.examples.generic_assistant import sip_setup, ui_server

    monkeypatch.delenv("LIVEKIT_FRONTEND_BACKEND", raising=False)
    assert get_scenario("cafe").id == "generic"
    assert "cafe" not in {preset["id"] for preset in scenario_catalog()}
    assert "get_menu" not in {tool["name"] for tool in ui_server.tool_catalog()}
    with pytest.raises(ValueError, match="unknown use case"):
        sip_setup.build_requests("+15551234567", "cafe", None, [])
    monkeypatch.setenv("LIVEKIT_FRONTEND_BACKEND", enabled_value)
    cafe = get_scenario("cafe")
    preset = next(entry for entry in scenario_catalog() if entry["id"] == "cafe")
    assert "Bluebird Cafe" in cafe.instructions
    assert "Bluebird Cafe" in cafe.greeting_text
    assert cafe.prepare_frontend is not None
    assert {"get_menu", "manage_cart", "place_order"} <= set(preset["tools"])
    assert set(preset["tools"]) <= {tool["name"] for tool in ui_server.tool_catalog()}
    *_, attributes = sip_setup.build_requests("+15551234567", "cafe", None, [])
    assert attributes["scenario"] == "cafe"
