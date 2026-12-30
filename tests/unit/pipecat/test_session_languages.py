# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D107

import sys
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch


class _FakeRivaSpeechRecognitionConfigRequest:
    def __init__(self, **kwargs):
        self.model_name = kwargs.get("model_name", "")
        self.model_name_was_set = "model_name" in kwargs


if "pipecat.services.nvidia.stt" not in sys.modules:
    pipecat = types.ModuleType("pipecat")
    services = types.ModuleType("pipecat.services")
    nvidia = types.ModuleType("pipecat.services.nvidia")
    stt = types.ModuleType("pipecat.services.nvidia.stt")
    tts = types.ModuleType("pipecat.services.nvidia.tts")
    stt.NvidiaSTTService = object
    tts.NvidiaTTSService = object
    tts.NvidiaTTSSettings = object
    sys.modules["pipecat"] = pipecat
    sys.modules["pipecat.services"] = services
    sys.modules["pipecat.services.nvidia"] = nvidia
    sys.modules["pipecat.services.nvidia.stt"] = stt
    sys.modules["pipecat.services.nvidia.tts"] = tts

if "riva.client.proto.riva_asr_pb2" not in sys.modules:
    riva = types.ModuleType("riva")
    client = types.ModuleType("riva.client")
    proto = types.ModuleType("riva.client.proto")
    riva_asr_pb2 = types.ModuleType("riva.client.proto.riva_asr_pb2")
    riva_tts_pb2 = types.ModuleType("riva.client.proto.riva_tts_pb2")
    riva_tts_pb2.RivaSynthesisConfigRequest = object
    sys.modules["riva.client.proto.riva_tts_pb2"] = riva_tts_pb2

    riva_asr_pb2.RivaSpeechRecognitionConfigRequest = _FakeRivaSpeechRecognitionConfigRequest
    sys.modules["riva"] = riva
    sys.modules["riva.client"] = client
    sys.modules["riva.client.proto"] = proto
    sys.modules["riva.client.proto.riva_asr_pb2"] = riva_asr_pb2

from nemotron_voice_agent.pipecat.shared.prewarm import (
    _parse_asr_config,
    build_session_languages,
    intersect_session_languages,
    prewarm_asr,
    prewarm_tts,
    validate_llm_session_language,
)


class _FakeModelConfig:
    def __init__(self, language_code: str):
        self.parameters = {"language_code": language_code}


class _FakeRecognitionConfig:
    def __init__(self, language_code: str):
        self.model_config = [_FakeModelConfig(language_code)]


class _FallbackASRStub:
    def __init__(self):
        self.requests: list[tuple[str, bool]] = []

    def GetRivaSpeechRecognitionConfig(self, request, timeout: float):
        self.requests.append((request.model_name, request.model_name_was_set))
        return _FakeRecognitionConfig("en-US,fr-FR,multi")


class _FakeNvidiaSTTService:
    last: "_FakeNvidiaSTTService | None" = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._asr_service = types.SimpleNamespace(stub=_FallbackASRStub())
        _FakeNvidiaSTTService.last = self

    def _initialize_client(self) -> None:
        pass


class SessionLanguageCatalogTests(unittest.TestCase):
    def test_tts_prewarm_deadline_reaches_rpc_and_allows_retry(self) -> None:
        calls = []

        def fetch(_request, *, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                raise TimeoutError("catalog deadline")
            return types.SimpleNamespace(model_config=[_FakeModelConfig("en-US")])

        class _FakeTTSService:
            def _initialize_client(self) -> None:
                self._service = types.SimpleNamespace(stub=types.SimpleNamespace(GetRivaSynthesisConfig=fetch))

        with (
            patch(
                "nemotron_voice_agent.pipecat.shared.prewarm._create_tts_service",
                side_effect=lambda *_: _FakeTTSService(),
            ),
            patch("nemotron_voice_agent.pipecat.shared.prewarm._TTS_PREWARM_RPC_TIMEOUT_SECS", 1),
            patch("nemotron_voice_agent.pipecat.shared.prewarm.config_store.get", return_value=None),
            patch("nemotron_voice_agent.pipecat.shared.prewarm.config_store.set"),
        ):
            failed = prewarm_tts("tts-retry.example:443", "Voice")
            config = prewarm_tts("tts-retry.example:443", "Voice")

        self.assertIn("timed out", failed["error"])
        self.assertEqual(calls, [1, 1])
        self.assertEqual(config["languages"], ["en-US"])

    def test_concurrent_requests_share_one_tts_catalog_fetch(self) -> None:
        fetch_started = threading.Event()
        second_lookup = threading.Event()
        release_fetch = threading.Event()
        lookups = 0

        class _BlockingTTS:
            def _initialize_client(self) -> None:
                fetch_started.set()
                if not release_fetch.wait(2):
                    raise RuntimeError("Timed out waiting for test to release fetch")

                self._service = types.SimpleNamespace(stub=types.SimpleNamespace(GetRivaSynthesisConfig=self.fetch))

            def fetch(self, _request, *, timeout):
                return types.SimpleNamespace(model_config=[_FakeModelConfig("en-US")])

        def cache_miss(_key):
            nonlocal lookups
            lookups += 1
            if lookups == 2:
                second_lookup.set()
            return None

        with (
            patch(
                "nemotron_voice_agent.pipecat.shared.prewarm._create_tts_service", return_value=_BlockingTTS()
            ) as make,
            patch("nemotron_voice_agent.pipecat.shared.prewarm.config_store.get", side_effect=cache_miss),
            patch("nemotron_voice_agent.pipecat.shared.prewarm.config_store.set"),
            ThreadPoolExecutor(max_workers=2) as callers,
        ):
            first = callers.submit(prewarm_tts, "coalesced-tts.example:443", "First")
            try:
                self.assertTrue(fetch_started.wait(1))
                second = callers.submit(prewarm_tts, "coalesced-tts.example:443", "Second")
                self.assertTrue(second_lookup.wait(1))
            finally:
                release_fetch.set()
            self.assertEqual(first.result(timeout=1)["defaultVoiceId"], "First")
            self.assertEqual(second.result(timeout=1)["defaultVoiceId"], "Second")
            make.assert_called_once()

    def test_tts_prewarm_timeout_does_not_wait_for_worker_shutdown(self) -> None:
        class _SlowTTSService:
            def _initialize_client(self) -> None:
                time.sleep(0.2)

        started = time.monotonic()
        with (
            patch("nemotron_voice_agent.pipecat.shared.prewarm._create_tts_service", return_value=_SlowTTSService()),
            patch("nemotron_voice_agent.pipecat.shared.prewarm._TTS_PREWARM_RPC_TIMEOUT_SECS", 0.01),
            patch("nemotron_voice_agent.pipecat.shared.prewarm.config_store.get", return_value=None),
        ):
            config = prewarm_tts("tts.example:443", "Voice")

        self.assertLess(time.monotonic() - started, 0.1)
        self.assertIn("timed out", config["error"])

    def test_static_asr_capabilities_intersect_tts_and_llm_without_grpc(self) -> None:
        tts = {"languages": ["de-DE", "de-AT", "es-US", "hi-IN", "fr-FR", "xx-XX"], "voices": []}
        for supported, llm, expected in (
            (["de", "es", "hi"], ["de", "es"], ["de-AT", "de-DE", "es-US"]),
            ("de,es,hi", None, ["de-AT", "de-DE", "es-US", "hi-IN"]),
            ([], None, []),
            (["ja"], None, []),
            (["de"], [], []),
        ):
            with (
                self.subTest(supported=supported, llm=llm),
                patch("nemotron_voice_agent.pipecat.shared.prewarm.prewarm_asr") as probe,
                patch("nemotron_voice_agent.pipecat.shared.prewarm.prewarm_tts", return_value=tts),
            ):
                catalog = build_session_languages(
                    "http://asr/v1",
                    "transcribe",
                    "",
                    "tts:50051",
                    "Voice",
                    llm_supported_languages=llm,
                    asr_supported_languages=supported,
                )
            probe.assert_not_called()
            self.assertEqual(catalog["languages"], expected)

    def test_empty_asr_catalog_falls_back_to_spanish_only(self) -> None:
        tts_config = {"languages": ["en-US", "es-US", "vi-VN", "zh-CN"], "voices": []}

        self.assertEqual(intersect_session_languages({"languages": []}, tts_config), ["es-US"])

    def test_empty_asr_catalog_does_not_return_tts_languages_when_spanish_is_unavailable(self) -> None:
        tts_config = {"languages": ["en-US", "vi-VN", "zh-CN"], "voices": []}

        self.assertEqual(intersect_session_languages({"languages": []}, tts_config), [])

    def test_runtime_asr_catalog_drives_intersection(self) -> None:
        tts_config = {"languages": ["en-US", "fr-FR"], "voices": []}

        languages = intersect_session_languages(
            {"languages": ["fr-FR"]},
            tts_config,
        )

        self.assertEqual(languages, ["fr-FR"])

    def test_llm_capabilities_filter_speech_languages_by_base_code(self) -> None:
        languages = intersect_session_languages(
            {"languages": ["de-DE", "el-GR", "en-US", "fr-FR"]},
            {"languages": ["de-DE", "el-GR", "en-US", "fr-FR"], "voices": []},
            ["de", "en", "fr"],
        )

        self.assertEqual(languages, ["de-DE", "en-US", "fr-FR"])

    def test_missing_llm_capabilities_preserve_custom_llm_behavior(self) -> None:
        languages = intersect_session_languages(
            {"languages": ["el-GR"]},
            {"languages": ["el-GR"], "voices": []},
            None,
        )

        self.assertEqual(languages, ["el-GR"])

    def test_empty_llm_capabilities_exclude_and_reject_all_languages(self) -> None:
        languages = intersect_session_languages(
            {"languages": ["de-DE", "en-US"]},
            {"languages": ["de-DE", "en-US"], "voices": []},
            [],
        )

        self.assertEqual(languages, [])
        with self.assertRaisesRegex(ValueError, "en-US.*not supported.*none"):
            validate_llm_session_language("en-US", [])

    def test_runtime_validation_rejects_unsupported_locale(self) -> None:
        with self.assertRaisesRegex(ValueError, "el-GR.*not supported"):
            validate_llm_session_language("el-GR", ["en", "de", "es", "fr", "it", "ja"])

    def test_runtime_validation_accepts_locale_for_supported_base_code(self) -> None:
        validate_llm_session_language("de-DE", ["de"])

    def test_asr_catalog_collects_languages_from_all_model_configs(self) -> None:
        raw_config = types.SimpleNamespace(
            model_config=[
                _FakeModelConfig("en-US,fr-FR"),
                _FakeModelConfig("de-DE,en-US"),
            ]
        )

        self.assertEqual(
            _parse_asr_config(raw_config),
            {"languages": ["en-US", "fr-FR", "de-DE"]},
        )

    def test_asr_prewarm_uses_default_config_request_without_model_name(self) -> None:
        _FakeNvidiaSTTService.last = None
        with (
            patch("nemotron_voice_agent.pipecat.shared.prewarm.NvidiaSTTService", _FakeNvidiaSTTService),
            patch(
                "nemotron_voice_agent.pipecat.shared.prewarm.riva_asr_pb2.RivaSpeechRecognitionConfigRequest",
                _FakeRivaSpeechRecognitionConfigRequest,
            ),
            patch("nemotron_voice_agent.pipecat.shared.prewarm.config_store.get", return_value=None),
            patch("nemotron_voice_agent.pipecat.shared.prewarm.config_store.set"),
        ):
            config = prewarm_asr(
                "parakeet-rnnt-asr:50052",
                "parakeet-1.1b-rnnt-multilingual-asr",
                "",
            )

        self.assertEqual(config["languages"], ["en-US", "fr-FR", "multi"])
        self.assertEqual(config["config_model"], "")
        self.assertIsNotNone(_FakeNvidiaSTTService.last)
        self.assertEqual(
            _FakeNvidiaSTTService.last._asr_service.stub.requests,
            [("", False)],
        )


if __name__ == "__main__":
    unittest.main()
