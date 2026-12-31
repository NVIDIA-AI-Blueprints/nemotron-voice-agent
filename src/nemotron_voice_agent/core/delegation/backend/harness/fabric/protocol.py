# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind a delegated harness to one operator-owned Fabric profile."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import ValidationError

from nemotron_voice_agent.core.strict_settings import ConfigurationError

from ..protocol import HarnessCapabilities, McpServer, NativeCompletion, PermissionAnswer, PromptEnded, RuntimeLaunch
from .settings import FabricSettings, fabric_error_field

if TYPE_CHECKING:
    from nemo_fabric import FabricConfig

    from .client import FabricClient

_INSTRUCTIONS = ".fabric-instructions"


@dataclass(frozen=True)
class FabricAgent:
    """Capabilities and terminal semantics common to SDK-backed agents."""

    name: str
    capabilities: HarnessCapabilities
    turns_per_process: ClassVar[int | None] = None

    def environment(self) -> Mapping[str, str]:
        """Fabric resolves credentials from environment variable references in its profile."""
        return {}

    def prepare(self, folder: Path, instructions: str) -> tuple[str, ...]:
        """Stage the system instructions for opening the exact native session."""
        descriptor = os.open(folder / _INSTRUCTIONS, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(instructions)
        return ()

    def completion(self, event: PromptEnded) -> NativeCompletion:
        """Interpret native terminal status independently of usage and response text."""
        invoked = False if event.dispatch == "not_dispatched" else None
        if event.stop_reason == "cancelled":
            return NativeCompletion("cancelled", invoked, "the Fabric runtime cancelled the invocation")
        if event.error is not None:
            outcome = "failed" if event.terminal_confirmed or event.dispatch == "not_dispatched" else "unknown"
            return NativeCompletion(outcome, invoked, event.error)
        if event.stop_reason == "end_turn" and event.terminal_confirmed:
            return NativeCompletion("succeeded", invoked)
        return NativeCompletion("unknown", invoked)


class FabricProtocol:
    """Create one native runtime per harness session through the Fabric SDK."""

    def __init__(self, settings: FabricSettings, *, conductor_timeout: float):
        """Keep the selected target and the conductor's whole-turn deadline."""
        self.settings = settings
        self.agent = FabricAgent(
            settings.target,
            HarnessCapabilities(
                continuation=settings.retain_history, lists_tools_before_prompt=False, counter_scope="invocation"
            ),
        )
        self.conductor_timeout = conductor_timeout

    @classmethod
    def from_settings(cls, block: Mapping[str, Any]) -> FabricProtocol:
        """Use only the Fabric profile for target selection."""
        settings = FabricSettings.model_validate(block.get("fabric"))
        return cls(settings, conductor_timeout=block["conductor_timeout_seconds"] or block["turn_timeout_seconds"])

    def client(
        self,
        launch: RuntimeLaunch,
        *,
        permission: PermissionAnswer,
        start_timeout_seconds: float,
        stop_grace_seconds: float,
    ) -> FabricClient:
        """Make an SDK owner for the existing harness runtime pool."""
        from .client import FabricClient

        return FabricClient(self, launch.folder, start_timeout_seconds, stop_grace_seconds)

    def config(self, folder: Path, server: McpServer | None = None, *, role: str = "worker") -> FabricConfig:
        """Bind the system instructions and authenticated MCP door to the selected native runtime."""
        from nemo_fabric import FabricConfig

        document = self.settings.model_dump(
            exclude_none=True, mode="json", exclude={"attach", "mcp_server_name", "retain_history"}
        )
        document["metadata"] = {"name": "nva-delegation"}
        document["runtime"] = {"artifacts": str(folder / "artifacts")}
        # A worker's Core timeout pauses while the caller or app holds a tool call.
        if role == "conductor":
            document["runtime"]["timeout_seconds"] = self.conductor_timeout
        document["provenance"] = {"enabled": False}
        if self.settings.environment.provider == "local":
            document["environment"]["workspace"] = str(folder)
        if server is not None:
            instructions = (folder / _INSTRUCTIONS).read_text(encoding="utf-8")
            if instructions.strip():
                document["instructions"] = {"system": {"mode": "replace", "content": instructions}}
            document["mcp"] = {
                "servers": {
                    self.settings.mcp_server_name: {
                        "transport": "streamable-http",
                        "url": server.url,
                        "custom_headers": {"Authorization": f"Bearer {server.token}"},
                    },
                },
            }
        try:
            return FabricConfig.from_mapping(document)
        except ValidationError as refused:
            issue = refused.errors(include_input=False, include_context=False, include_url=False)[0]
            kind = issue["type"]
            field = fabric_error_field("backend.harness.fabric", issue["loc"], kind)
            raise ConfigurationError(f"{field}: rejected by the Fabric SDK ({kind})") from None
