# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check runner bodies when the service eval wrapper relocates a manifest."""

from pathlib import Path

import yaml

from tests.evals.pipecat.service.run_cloud_tts_evals import _materialize_manifest


def test_materialized_manifest_preserves_runner_body_locations(tmp_path: Path) -> None:
    """Keep file references relative to the source manifest and preserve inline data."""
    manifest = tmp_path / "source" / "suite.yaml"
    manifest.parent.mkdir()
    relative_path = "runner_bodies/agent.json"
    absolute_path = str(manifest.parent / relative_path)
    inline_body = {"data": {"path": "fixtures/prompt.txt"}}
    source_bodies = [relative_path, {"path": relative_path}, absolute_path, inline_body]
    manifest.write_text(yaml.safe_dump({"suite": [{"runner_body": body} for body in source_bodies]}), encoding="utf-8")
    work_dir = tmp_path / "relocated"
    work_dir.mkdir()

    materialized = _materialize_manifest(manifest, work_dir)

    suite = yaml.safe_load(materialized.read_text(encoding="utf-8"))["suite"]
    assert [item["runner_body"] for item in suite] == [
        absolute_path,
        {"path": absolute_path},
        absolute_path,
        inline_body,
    ]
