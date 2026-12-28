# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator-owned Fabric settings for a delegated harness."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, StrictBool, StringConstraints, model_validator

from nemotron_voice_agent.core.delegation.config import Settings, Text
from nemotron_voice_agent.core.strict_settings import AbsoluteHostPath, ConfigurationError

EnvName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]


def fabric_error_field(root: str, location: tuple[str | int, ...], kind: str) -> str:
    """Identify the invalid field without copying unknown keys or names from operator mappings."""
    fields = [root]
    for index, name in enumerate(location[:-1] if kind == "extra_forbidden" else location):
        if index and location[index - 1] == "models" and name != "default":
            fields.append("<role>")
            continue
        fields.append(str(name))
        if name in {"agents", "connection", "env", "servers", "settings"}:
            break
    return ".".join(fields)


class FabricTarget(Settings):
    """A Fabric harness descriptor and optional harness-specific settings."""

    adapter_id: Text
    settings: dict[str, Any] = Field(default_factory=dict)


class FabricWorkflow(Settings):
    """A registered Fabric workflow and its construction settings."""

    target_id: Text
    settings: dict[str, Any] = Field(default_factory=dict)


class FabricModel(Settings):
    """One model role's reference in the Fabric profile."""

    model_config = ConfigDict(extra="allow", frozen=True)

    provider: Text
    model: Text
    base_url: Text | None = None
    api_key_env: EnvName | None = None
    temperature: float | None = None
    top_p: Annotated[float, Field(ge=0, le=1)] | None = None
    max_tokens: Annotated[int, Field(gt=0)] | None = None
    settings: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def reject_inline_key(cls, value: Any) -> Any:
        """Require the Fabric model credential to be an environment reference."""
        if isinstance(value, Mapping) and "api_key" in value:
            raise ConfigurationError("use api_key_env to reference the model credential")
        return value


class FabricModels(Settings):
    """The default model and any additional model roles used by the chosen harness."""

    model_config = ConfigDict(extra="allow", frozen=True)

    __pydantic_extra__: dict[str, FabricModel] = Field(init=False)
    default: FabricModel


class FabricEnvironment(Settings):
    """A local worker or an attached OpenShell sandbox."""

    provider: Literal["local", "openshell"] = "local"
    control_location: Literal["in_env_control"] = "in_env_control"
    workspace: Text | None = None
    env_names: tuple[EnvName, ...] = ()
    connection: dict[str, Any] = Field(default_factory=dict)
    settings: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_workspace(self) -> FabricEnvironment:
        """Require a task-visible workspace only for a borrowed environment."""
        if self.provider == "openshell":
            workspace = self.workspace or ""
            path = PurePosixPath(workspace)
            if not path.is_absolute() or ".." in path.parts or "\\" in workspace or "\0" in workspace:
                raise ConfigurationError("OpenShell requires workspace to be an absolute POSIX task path")
        elif self.workspace is not None:
            raise ConfigurationError("a local Fabric session uses its own isolated workspace")
        return self


class OpenShellAttachment(Settings):
    """Exact caller-owned sandbox identity validated through the Fabric SDK."""

    sandbox_name: Text
    sandbox_id: Text


class FabricTools(Settings):
    """Native tool selection supported by the chosen Fabric target."""

    enabled: tuple[Text, ...] | None = None
    blocked: tuple[Text, ...] = ()


class FabricDiscovery(Settings):
    """Additional directories where the SDK looks for operator-installed descriptors."""

    local_paths: tuple[AbsoluteHostPath, ...]


class FabricSettings(Settings):
    """One Fabric configuration for an FBL backend."""

    model_config = ConfigDict(extra="forbid", frozen=True, title="backend.harness.fabric")

    harness: FabricTarget | None = None
    workflow: FabricWorkflow | None = None
    retain_history: StrictBool = False
    environment: FabricEnvironment = Field(default_factory=FabricEnvironment)
    attach: OpenShellAttachment | None = None
    models: FabricModels
    tools: FabricTools = Field(default_factory=FabricTools)
    discovery: FabricDiscovery | None = None
    mcp_server_name: Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]+$")] = "fbl"

    @model_validator(mode="after")
    def check_binding(self) -> FabricSettings:
        """Require one registered target and exact identity for remote attachments."""
        if (self.harness is None) == (self.workflow is None):
            raise ConfigurationError("select exactly one of harness or workflow")
        if (self.environment.provider == "openshell") != (self.attach is not None):
            raise ConfigurationError("attach is required for OpenShell and only applies to OpenShell")
        return self

    @property
    def target(self) -> str:
        """The registered harness or workflow identifier."""
        return self.harness.adapter_id if self.harness else self.workflow.target_id
