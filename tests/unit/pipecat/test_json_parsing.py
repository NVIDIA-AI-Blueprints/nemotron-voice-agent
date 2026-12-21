# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D103

import pytest

from nemotron_voice_agent.pipecat.shared.json_parsing import extract_json_object, terminal_json_object


def test_extracts_first_object_before_trailing_object() -> None:
    assert extract_json_object('{"tts":"ok"} trailing {"debug":true}') == {"tts": "ok"}


def test_extracts_fenced_object_with_trailing_text() -> None:
    assert extract_json_object('```json\n{"observation":"waving"}\n```\nextra') == {"observation": "waving"}


def test_skips_malformed_prefix_before_valid_object() -> None:
    assert extract_json_object('broken {not json} then {"valid":1}') == {"valid": 1}


def test_returns_empty_for_no_object() -> None:
    assert extract_json_object("plain text") == {}


@pytest.mark.parametrize("allow_incomplete", [False, True])
@pytest.mark.parametrize("fenced", [False, True])
@pytest.mark.parametrize("draft", ['Draft {"speak":"Interrupted"', 'Draft {"speak":"Interrupted'])
@pytest.mark.parametrize("answer", ['{"speak":"Done","display":null}', '{"speak":"A closing } brace.","display":null}'])
def test_terminal_object_after_unclosed_prefix(allow_incomplete: bool, fenced: bool, draft: str, answer: str) -> None:
    suffix = f"```json\n{answer}\n```" if fenced else answer
    text = f"{draft}\n\n{suffix}"

    assert terminal_json_object(text, allow_prefix=True, strict=False, allow_incomplete=allow_incomplete) == answer
    assert terminal_json_object(text, allow_incomplete=allow_incomplete) is None


def test_incomplete_terminal_object_keeps_nested_object() -> None:
    text = '{"speak":"Interrupted","display":{"speak":"Nested","display":null}'

    assert terminal_json_object(text) is None
    assert terminal_json_object(text, allow_incomplete=True) == text
