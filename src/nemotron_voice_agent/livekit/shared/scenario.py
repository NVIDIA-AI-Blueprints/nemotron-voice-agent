# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Room scenario returned by LiveKit example providers."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Scenario:
    """A room use case with prompt text, tool definitions, and optional frontend preparation."""

    id: str
    name: str
    description: str
    instructions: str
    greeting: str  # instruction for the opening line
    greeting_text: str | None  # optional exact opening line; spoken as written, so the model is not called
    examples: tuple[str, ...]
    make_tools: Callable[[], list[Callable]] = field(repr=False)
    prepare_frontend: Callable[..., Awaitable[Any]] | None = field(default=None, repr=False)
    delegated_tools: Callable[[], list[dict]] | None = field(default=None, repr=False)
    llm_defaults: Mapping[str, str] = field(default_factory=dict, repr=False)

    def tool_names(self) -> list[str]:
        """Return this room's tools for the prompt picker."""
        if self.delegated_tools is not None:
            return [tool["name"] for tool in self.delegated_tools()]
        return [tool.__name__ for tool in self.make_tools()]
