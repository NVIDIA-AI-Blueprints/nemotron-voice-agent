# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the in-memory tool sources share: one receipt per call ID, errors as results, and the readback check."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Self

if TYPE_CHECKING:
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.port import (
        PlayedResult,
        ToolCallContext,
    )

_USD_AMOUNTS = re.compile(r"\$(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\.[0-9]{2}(?![0-9]|[.,][0-9])")


def spoken_amounts(text: str) -> set[str]:
    """Return the dollar amounts written in ``text`` with two decimals, without thousands separators."""
    return {amount.replace(",", "") for amount in _USD_AMOUNTS.findall(text)}


@dataclass(frozen=True)
class Readback:
    """The caller turn and pre-existing publications when a task obtained a preview."""

    caller_sequence: int
    prior_publications: frozenset[str]

    def heard(self, result: PlayedResult, context: ToolCallContext) -> bool:
        """Return whether ``result`` was published after the preview and played before the caller's current turn."""
        return (
            result.item_id not in self.prior_publications
            and self.caller_sequence < result.sequence < context.caller_sequence
        )


class SessionTools:
    """A server tool source that keeps one session's state in memory, made fresh for each session."""

    label: ClassVar[str]
    tool_names: ClassVar[frozenset[str]]
    # The tools that also take the host's evidence (``ToolCallContext``).
    contextual: ClassVar[frozenset[str]] = frozenset()

    def __init__(self):
        """Start with no receipts."""
        self.by_call: dict[str, str] = {}

    @classmethod
    def from_settings(cls, block: Mapping[str, Any]) -> Self:
        """Return a fresh source from its ``backend.tools.<label>`` block, which must be empty."""
        if not isinstance(block, Mapping) or block:
            raise ValueError(f"backend.tools.{cls.label} takes no settings; got {block!r}")
        return cls()

    async def execute(self, call_id: str, name: str, arguments: str) -> str:
        """Run a tool without playback or caller-turn evidence."""
        return await self.execute_with_context(call_id, name, arguments, None)

    async def execute_with_context(
        self, call_id: str, name: str, arguments: str, context: ToolCallContext | None
    ) -> str:
        """Run a call with host-published evidence and keep one receipt for its call ID."""
        # A repeated call_id must not repeat a change.
        if call_id in self.by_call:
            return self.by_call[call_id]
        if name not in self.tool_names:
            result = {"status": "error", "error": f"Unknown tool: {name}"}
        else:
            try:
                result = self.run(name, json.loads(arguments), context)
            except (ValueError, TypeError, KeyError, StopIteration, AttributeError) as exc:
                result = {"status": "error", "error": str(exc)}
        self.by_call[call_id] = json.dumps(result)
        return self.by_call[call_id]

    def run(self, name: str, args: dict[str, Any], context: ToolCallContext | None) -> dict[str, Any]:
        """Run tool ``name``, a method of the source; a contextual tool also gets the host's evidence."""
        return getattr(self, name)(args, context) if name in self.contextual else getattr(self, name)(args)
