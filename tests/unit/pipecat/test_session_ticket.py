# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D103

import base64
import os
from unittest.mock import patch

import pytest

from nemotron_voice_agent.pipecat.runtime import session_ticket
from nemotron_voice_agent.pipecat.runtime.session_ticket import TicketError, issue, redeem

CONFIG = {"pipeline_mode": "generic-assistant", "prompt_content": "Be brief. " * 50}


def test_round_trip_returns_config_and_session_id() -> None:
    token, ticket = issue(CONFIG)
    assert redeem(token) == ticket
    assert ticket.config == CONFIG and len(ticket.session_id) == 12


def test_each_issue_gets_a_new_session_id() -> None:
    assert issue(CONFIG)[1].session_id != issue(CONFIG)[1].session_id


def test_tampered_or_garbage_tickets_are_rejected() -> None:
    token, _ = issue(CONFIG)
    flipped = token[:-4] + ("AAAA" if token[-4:] != "AAAA" else "BBBB")
    for bad in (token + "A", flipped, token[: len(token) // 2], "", "x", "a.b", "é"):
        with pytest.raises(TicketError, match="Invalid session ticket"):
            redeem(bad)


def test_the_config_is_not_readable_from_the_ticket() -> None:
    token, _ = issue({"prompt_content": "Private launch plan for Project Aurora"})
    padded = token + "=" * (-len(token) % 4)
    assert b"Aurora" not in base64.urlsafe_b64decode(padded)
    assert "Aurora" not in token


def test_ticket_expires() -> None:
    token, _ = issue(CONFIG, ttl_secs=10, now=1000)
    assert redeem(token, now=1010).config == CONFIG
    with pytest.raises(TicketError, match="expired"):
        redeem(token, now=1011)


def test_a_ticket_from_another_secret_is_rejected() -> None:
    with patch.dict(os.environ, {session_ticket.SECRET_ENV: "replica-a"}):
        token, _ = issue(CONFIG)
        assert redeem(token).config == CONFIG
    with patch.dict(os.environ, {session_ticket.SECRET_ENV: "replica-b"}), pytest.raises(TicketError, match="Invalid"):
        redeem(token)


def test_workers_inherit_the_shared_secret() -> None:
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop(session_ticket.SECRET_ENV, None)
        session_ticket.share_secret_with_workers()
        first = os.environ[session_ticket.SECRET_ENV]
        session_ticket.share_secret_with_workers()  # never overwrites an operator-provided key
        assert os.environ[session_ticket.SECRET_ENV] == first


def test_an_empty_secret_counts_as_unset() -> None:
    with patch.dict(os.environ, {session_ticket.SECRET_ENV: ""}):
        session_ticket.share_secret_with_workers()
        assert os.environ[session_ticket.SECRET_ENV]


def test_oversized_config_is_refused() -> None:
    with pytest.raises(TicketError, match="too large"):
        issue({"prompt_content": os.urandom(20_000).hex()})


def test_a_config_that_compresses_small_but_could_not_be_redeemed_is_refused() -> None:
    with pytest.raises(TicketError, match="too large"):
        issue({"prompt_content": "A" * 300_000})
