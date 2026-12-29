# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared Frontend/Backend Live settings."""

from typing import Annotated

from pydantic import Field

from nemotron_voice_agent.core.strict_settings import Seconds, StrictSettings, WholeNumber


class AppWaitConfig(StrictSettings):
    """Set the time before the frontend reports that it is waiting on the app."""

    # The app-wait line after this long; null: none. Below the core's deadline, so it comes before the work fails.
    app_wait_seconds: Seconds | None = 50.0


class DelegationConfig(AppWaitConfig):
    """What the voice does around its delegations: the app wait and spoken progress."""

    # A progress line may come after this long of silent work, a next one after a step ended or a note; null: none.
    progress_after_seconds: Seconds | None = 8.0
    # The progress lines offered for one delegation.
    progress_max_per_delegation: WholeNumber = 3


class ContextConfig(StrictSettings):
    """Set the frontend's model context budget."""

    context_tokens: WholeNumber = 16_000


class MemoryConfig(ContextConfig):
    """The frontend's model context and whole-turn compaction threshold."""

    compact_at: Annotated[float, Field(strict=True, gt=0, le=1)] = 0.8


class SpeechHoldConfig(StrictSettings):
    """Set the delay before one check-in while the caller has paused speech."""

    pause_check_in_seconds: Seconds | None = 20.0
