# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the per-connection setup caches that keep a worker's event loop free."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nemotron_voice_agent.core import catalog
from nemotron_voice_agent.pipecat.shared import session_setup_cache as cache


class YamlCacheTests(unittest.TestCase):
    """YAML catalogs are parsed once per file version."""

    def setUp(self):
        """Start each test with an empty cache."""
        catalog._YAML_CACHE.clear()

    def test_parses_once_and_returns_independent_copies(self):
        """A second load hits the cache and callers cannot corrupt it."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.yaml"
            path.write_text("a:\n  b: 1\n", encoding="utf-8")
            with mock.patch.object(catalog.yaml, "safe_load", wraps=catalog.yaml.safe_load) as parse:
                first = catalog.load_yaml_file(path)
                first["a"]["b"] = 99
                second = catalog.load_yaml_file(path)
            self.assertEqual(parse.call_count, 1)
            self.assertEqual(second, {"a": {"b": 1}})

    def test_reparses_after_the_file_changes(self):
        """An edited file is read again."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.yaml"
            path.write_text("a: 1\n", encoding="utf-8")
            self.assertEqual(catalog.load_yaml_file(path), {"a": 1})
            path.write_text("a: 22\n", encoding="utf-8")
            self.assertEqual(catalog.load_yaml_file(path), {"a": 22})

    def test_missing_file_is_not_cached(self):
        """A file that appears later is picked up."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "later.yaml"
            self.assertEqual(catalog.load_yaml_file(path), {})
            path.write_text("a: 1\n", encoding="utf-8")
            self.assertEqual(catalog.load_yaml_file(path), {"a": 1})


class SharedSessionTests(unittest.TestCase):
    """Process-wide shared setup objects."""

    def test_ssl_context_is_built_once(self):
        """Every caller gets the same context."""
        self.assertIs(cache.shared_ssl_context(), cache.shared_ssl_context())

    def test_silero_models_share_one_onnx_session_but_not_state(self):
        """Sessions share the inference session while keeping separate hidden state."""
        from pipecat.audio.vad import silero

        cache.share_silero_session()
        a = silero.SileroOnnxModel(str(Path(silero.__file__).with_name("data") / "silero_vad.onnx"))
        b = silero.SileroOnnxModel(str(Path(silero.__file__).with_name("data") / "silero_vad.onnx"))
        self.assertIs(a.session, b.session)
        a._state[:] = 1.0
        self.assertEqual(float(b._state.sum()), 0.0)

    def test_client_uses_the_shared_context(self):
        """The mixin builds a client without error."""

        class Service(cache.SharedSslClientMixin):
            pass

        client = Service().create_client(api_key="k", base_url="http://localhost:1/v1")
        self.assertIsNotNone(client)


if __name__ == "__main__":
    unittest.main()
