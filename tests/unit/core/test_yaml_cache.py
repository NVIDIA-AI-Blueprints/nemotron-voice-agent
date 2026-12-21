# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103

"""Cached YAML loading."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from nemotron_voice_agent.core.catalog import load_yaml_file


class LoadYamlFileCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "catalog.yaml"
        self.path.write_text("a: 1\n", encoding="utf-8")

    def test_an_unchanged_file_is_parsed_once(self) -> None:
        with patch("nemotron_voice_agent.core.catalog.yaml.safe_load", wraps=yaml.safe_load) as parse:
            load_yaml_file(self.path)
            load_yaml_file(self.path)

        self.assertEqual(parse.call_count, 1)

    def test_an_edited_file_is_read_again(self) -> None:
        self.assertEqual(load_yaml_file(self.path), {"a": 1})

        self.path.write_text("a: 2\nb: 3\n", encoding="utf-8")
        os.utime(self.path, ns=(1, 2_000_000_000))

        self.assertEqual(load_yaml_file(self.path), {"a": 2, "b": 3})

    def test_callers_get_their_own_copy(self) -> None:
        first = load_yaml_file(self.path)
        first["a"] = 99

        self.assertEqual(load_yaml_file(self.path), {"a": 1})

    def test_a_missing_file_is_empty(self) -> None:
        self.assertEqual(load_yaml_file(self.path.with_name("missing.yaml")), {})


if __name__ == "__main__":
    unittest.main()
