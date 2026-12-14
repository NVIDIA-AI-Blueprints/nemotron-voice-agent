# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Webcam vision worker subagent package."""

from .agent import (
    SPEAKER_STATE_PREFIXES,
    WEBCAM_CONTEXT_PREFIX,
    WEBCAM_FIRST_SIGHT_PREFIX,
    WEBCAM_SUMMARY_TASK_NAME,
    WebcamAgent,
    WebcamSteeringPrompts,
)

__all__ = [
    "SPEAKER_STATE_PREFIXES",
    "WEBCAM_CONTEXT_PREFIX",
    "WEBCAM_FIRST_SIGHT_PREFIX",
    "WEBCAM_SUMMARY_TASK_NAME",
    "WebcamAgent",
    "WebcamSteeringPrompts",
]
