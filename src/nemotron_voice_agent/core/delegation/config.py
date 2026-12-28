# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The delegation core's settings and texts as pydantic models, with every default; no provider is imported."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from types import MappingProxyType
from typing import Annotated, Any

from pydantic import (
    ConfigDict,
    Field,
    StrictStr,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from nemotron_voice_agent.core.strict_settings import (
    ConfigurationError,
    Seconds,
    Text,
    Tool,
    ToolSchema,
    WholeNumber,
    placed,
    with_blocks,
)
from nemotron_voice_agent.core.strict_settings import StrictSettings as Settings

# Each outcome text the IM returns to a conductor (texts.outcomes), with the fields it must hold.
OUTCOME_FIELDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"cancel_requested": ("work", "tasks"), "refused": ("reason",)}
)
REFUSAL_FIELDS: Mapping[str, tuple[str, ...]] = MappingProxyType({"ended": (), "idle": ()})
# The templates among the texts, with the fields each one must hold.
TEMPLATE_FIELDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "handover_line": ("delegation",),
        "records_block": ("records",),
        "task_line": ("task",),
        "task_status_label": ("task", "status"),
        "unknown_tool_output": ("name", "offered"),
        "failed_output": ("name", "error"),
        "misrouted_output": ("name",),
        "repeated_call_output": ("output",),
        "cut_output": ("chars",),
        "conductor_prompt": ("max_running",),
    }
)
WORK_TOOL_KEYS = ("show", "cancel_work", "set_work_state", "caller_message", "resolve_questions", "continue_after_call")
TASK_STATUS_KEYS = (
    "queued",
    "running",
    "waiting_client",
    "waiting_for_caller",
    "pausing",
    "paused",
    "answered",
    "failed",
    "cancelled",
    "continued",
    "stop_requested",
    "stopped",
    "unconfirmed",
)
DEFAULT_CONTEXT_TOKENS = 24_000
TEXTS_SOURCE = "agent_prompts.Core in core/fbl_prompts.yaml"

Count = Annotated[int, Field(strict=True, ge=0)]
NonNegativeSeconds = Annotated[float, Field(strict=True, ge=0)]


# What str.format raises for a field a template is not given, or one it reads past (``{name.x}``, ``{name[x]}``).
FORMAT_ERRORS = (KeyError, IndexError, AttributeError, TypeError, ValueError)


def template(text: str, names: Iterable[str], key: str) -> str:
    """Return the template ``text`` at ``key``; ``ValueError`` unless it holds each field of ``names`` and no other."""
    for name in names:
        if f"{{{name}}}" not in text:
            raise ValueError(f"{key} must hold {{{name}}}")
    try:
        text.format(**dict.fromkeys(names, ""))
    except FORMAT_ERRORS as exc:
        raise ValueError(f"{key} names a field it is not given: {exc}") from None
    return text


class DelegationSettings(Settings):
    """The IM's own settings (``delegation`` in the core's settings)."""

    model_config = ConfigDict(extra="forbid", frozen=True, title="delegation")

    # Requests admitted and not yet running; the next one is refused.
    max_pending_delegations: WholeNumber = 16
    # How long the app has to return tool outputs after the result window opens; None: no deadline.
    client_tool_timeout_seconds: Seconds | None = 60.0
    # How long the stop door waits for a run to confirm its stop.
    stop_timeout_seconds: Seconds = 10.0
    # How long running Works may go on at close; None: until they end.
    close_grace_seconds: Seconds | None = 5.0
    # The backstop on one Work, through the stop door; None: off.
    work_timeout_seconds: Seconds | None = 600.0
    # How long a conversation whose work continues after its call is kept after its last call's end, and again after
    # that work ends; when that time runs out, it closes, and work still running stops.
    after_call_seconds: Seconds = 172_800.0
    # The most conversations whose work still runs after their call, at once; a further continue_after_call is refused.
    # A kept conversation whose work has ended does not count: it holds only memory until its keep time ends.
    max_after_call_conversations: WholeNumber = 8
    # A name in texts.result_formats: plain or speak_display.
    result_format: Text = "plain"
    # The server label of the show item; the root hands it to the frontend too.
    display_label: Text = "delegation_core"
    # At most one progress note per delegation this often; 0: no notes.
    progress_note_seconds: NonNegativeSeconds = 1.0
    # The recently ended Works the work records list, before the open ones.
    records_max_works: Count = 5
    # The backend history's budget in tokens (fits a 32,768-token local window).
    context_tokens: WholeNumber = DEFAULT_CONTEXT_TOKENS
    # A longer tool output enters the backend history cut to its head and tail.
    tool_output_chars: WholeNumber = 8_000


class Texts(Settings):
    """The lines the IM and the backend write or add to a model's input, defined in fbl_prompts.yaml."""

    model_config = ConfigDict(extra="forbid", frozen=True, title="texts")

    caller_note: StrictStr
    voice_note: StrictStr
    result_formats: dict[str, StrictStr]
    result_repair_note: StrictStr = ""
    empty_result_note: StrictStr = ""
    question_pending_note: StrictStr = ""
    question_publication_note: StrictStr = ""
    handover_line: Text
    cancelled_line: Text
    unconfirmed_line: Text
    owed_output: Text
    routing_failed_output: Text
    routing_rejected_output: Text
    conductor_failed_output: Text
    capacity_unavailable_output: Text
    not_run_output: Text
    stopped_output: Text
    paused_output: Text
    control_worker_note: Text
    control_unavailable_line: Text
    control_uncertain_line: Text
    control_requested_line: Text
    stop_confirmed_line: Text = "I stopped the requested work that was still active."
    stop_unconfirmed_line: Text = "I could not confirm that all the requested work stopped."
    queued_cancelled_line: Text = "I cancelled the queued work."
    no_active_work_line: Text = "There are no active tasks to stop."
    already_ended_line: Text = "That work had already ended when I checked."
    pause_requested_line: Text
    paused_line: Text
    pause_unconfirmed_line: Text
    resume_requested_line: Text
    unavailable_output: Text
    continued_output: Text
    not_continued_output: Text
    after_call_output: Text
    clash_output: Text
    unlisted_output: Text
    unknown_tool_output: Text
    failed_output: Text
    misrouted_output: Text
    repeated_call_output: Text
    cut_output: Text
    none: Text
    records_block: Text
    closing_line: Text
    task_line: Text
    task_status_label: Text
    task_status: dict[str, Text]
    round_cap_note: Text
    conductor_prompt: Text
    outcomes: dict[str, Text]
    refusal_reasons: dict[str, Text]
    control_tools: dict[str, Tool]
    work_tools: dict[str, Tool]

    @field_validator(*TEMPLATE_FIELDS)
    @classmethod
    def holds_its_fields(cls, text: str, info: ValidationInfo) -> str:
        """Check that a template holds each field it is given (``TEMPLATE_FIELDS``) and names no other."""
        return template(text, TEMPLATE_FIELDS[info.field_name], info.field_name)

    @field_validator("outcomes")
    @classmethod
    def every_outcome(cls, outcomes: dict[str, str]) -> dict[str, str]:
        """Check that the outcomes are exactly those ``OUTCOME_FIELDS`` names, each holding its fields."""
        if set(outcomes) != set(OUTCOME_FIELDS):
            raise ValueError(f"outcomes must hold exactly {', '.join(OUTCOME_FIELDS)}")
        for key, names in OUTCOME_FIELDS.items():
            template(outcomes[key], names, f"outcomes.{key}")
        return outcomes

    @field_validator("refusal_reasons")
    @classmethod
    def every_reason(cls, reasons: dict[str, str]) -> dict[str, str]:
        """Check that the reasons are exactly those ``REFUSAL_FIELDS`` names, each holding its fields."""
        if set(reasons) != set(REFUSAL_FIELDS):
            raise ValueError(f"refusal_reasons must hold exactly {', '.join(REFUSAL_FIELDS)}")
        for key, names in REFUSAL_FIELDS.items():
            template(reasons[key], names, f"refusal_reasons.{key}")
        return reasons

    @field_validator("work_tools")
    @classmethod
    def every_work_tool(cls, tools: dict[str, ToolSchema]) -> dict[str, ToolSchema]:
        """Check that the work tools are exactly those ``WORK_TOOL_KEYS`` names."""
        if set(tools) != set(WORK_TOOL_KEYS):
            raise ValueError(f"work_tools must hold exactly {', '.join(WORK_TOOL_KEYS)}")
        return tools

    @field_validator("task_status")
    @classmethod
    def every_task_status(cls, statuses: dict[str, str]) -> dict[str, str]:
        """Require plain wording for every operational task state reported by Core."""
        if set(statuses) != set(TASK_STATUS_KEYS):
            raise ValueError(f"task_status must hold exactly {', '.join(TASK_STATUS_KEYS)}")
        return statuses

    def refusal(self, reason: str, **values: str) -> str:
        """Return the outcome of a refused decision: ``outcomes.refused`` with ``refusal_reasons[reason]`` filled in."""
        return self.outcomes["refused"].format(reason=self.refusal_reasons[reason].format(**values))


class BackendChoice(Settings):
    """Which backend adapter the core runs, and the blocks its source parses (``backend``)."""

    model_config = ConfigDict(extra="forbid", frozen=True, title="backend")

    # The default model's services slot and the backend prompt's key, which the composition root resolves.
    slot: Text
    prompt: Text
    adapter: Text = "llm"
    one_shot_adapter: Text = "llm"
    tools: dict[str, dict[str, Any]] = {}
    app_output_steps: dict[str, dict[str, Any]] = {}
    # Each adapter's own block, kept as written for its source to validate.
    blocks: dict[str, dict[str, Any]] = {}

    @model_validator(mode="before")
    @classmethod
    def adapter_blocks(cls, raw: Any) -> Any:
        """Gather every key that is not one of the choice's own as one adapter's block."""
        if not isinstance(raw, Mapping):
            return raw
        return with_blocks(raw, set(cls.model_fields) - {"blocks"})


class CoreSettings(Settings):
    """Everything the core's own settings and its texts set: the IM's settings, its texts, and the backend it runs."""

    model_config = ConfigDict(extra="forbid", frozen=True, title="the core's settings")

    delegation: DelegationSettings = Field(default_factory=DelegationSettings)
    texts: Texts
    backend: BackendChoice

    @model_validator(mode="after")
    def names_its_texts(self) -> CoreSettings:
        """Check that the result format the IM's settings name is one of the core's texts."""
        delegation, texts = self.delegation, self.texts
        if delegation.result_format not in texts.result_formats:
            raise ValueError(f"delegation.result_format {delegation.result_format!r} is not in texts.result_formats")
        return self

    @classmethod
    def parse(cls, data: Any, texts: Mapping[str, Any]) -> CoreSettings:
        """Return the core's settings ``data`` with its ``texts``, each text named by its place in the settings.

        A backend block's texts join it only when the settings have the block. A ``ValueError`` names a bad key or
        value, or a place of the texts that the settings set too.
        """
        if not isinstance(data, Mapping):
            raise ValueError("the core's settings must be a mapping")
        backend = data.get("backend")
        harness = backend.get("harness") if isinstance(backend, Mapping) else None
        declares_fabric = isinstance(harness, Mapping) and ("fabric" in harness or harness.get("protocol") == "fabric")
        try:
            return cls._parse(data, texts)
        except ValidationError as error:
            if not declares_fabric:
                raise
            issue = error.errors(include_input=False, include_context=False, include_url=False)[0]
            kind = issue["type"]
            location = issue["loc"][:-1] if kind == "extra_forbidden" else issue["loc"]
            field = ".".join(("core", *map(str, location[:2])))
            raise ConfigurationError(f"{field}: Invalid configuration ({kind})") from None
        except ValueError:
            if not declares_fabric:
                raise
            raise ConfigurationError("core: the settings and prompt catalog could not be combined") from None

    @classmethod
    def _parse(cls, data: Mapping[str, Any], texts: Mapping[str, Any]) -> CoreSettings:
        if "texts" in data:
            raise ValueError(f"the core's settings has unknown keys: texts, which comes from {TEXTS_SOURCE}")
        if not isinstance(texts, Mapping):
            raise ValueError("the core's texts must map each text's place to the text")
        words = placed(texts, "the core's text")
        unknown = set(words) - {"texts", "backend"}
        if unknown:
            raise ValueError(f"the core's texts name no place of its settings: {', '.join(sorted(unknown))}")
        values = {**data, **({"texts": words["texts"]} if "texts" in words else {})}
        if isinstance(data.get("backend"), Mapping):
            values["backend"] = _with_texts(data["backend"], words.get("backend", {}))
        return cls.model_validate(values)


def _with_texts(backend: Mapping[str, Any], texts: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``backend`` with the texts of each adapter's and app output step's block at their places."""
    if not isinstance(texts, Mapping):
        raise ValueError(f"backend comes from {TEXTS_SOURCE}")
    own = set(BackendChoice.model_fields) - {"blocks"}
    joined = dict(backend)
    for key, block in backend.items():
        if key == "app_output_steps" and isinstance(block, Mapping):
            steps = texts.get("app_output_steps", {})
            if not isinstance(steps, Mapping):
                raise ValueError(f"backend.app_output_steps comes from {TEXTS_SOURCE}")
            joined[key] = {
                name: _joined(f"backend.app_output_steps.{name}", step, steps.get(name, {}))
                if isinstance(step, Mapping)
                else step
                for name, step in block.items()
            }
        elif key not in own and isinstance(block, Mapping):
            joined[key] = _joined(f"backend.{key}", block, texts.get(key, {}))
    return joined


def _joined(where: str, block: Any, texts: Any) -> dict[str, Any]:
    """Return the settings' ``block`` at ``where`` with the core's ``texts`` at their places, which it may not set."""
    if not isinstance(block, Mapping) or not isinstance(texts, Mapping):
        raise ValueError(f"{where} comes from {TEXTS_SOURCE}")
    joined = deepcopy(dict(block))
    for key, text in texts.items():
        if key == "agents" and isinstance(block.get("agent"), str) and isinstance(text, Mapping):
            selected = block["agent"]
            defaults = {selected: text[selected]} if selected in text else {}
            if key in block:
                joined[key] = _joined(f"{where}.{key}", block[key], defaults)
            elif defaults:
                joined[key] = deepcopy(defaults)
            continue
        joined[key] = _joined(f"{where}.{key}", block[key], text) if key in block else deepcopy(text)
    return joined
