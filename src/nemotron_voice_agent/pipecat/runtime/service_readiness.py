# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Service readiness failure details for Pipecat callers."""

from typing import Literal

_Reason = Literal["starting", "timeout", "unavailable"]


class ServiceNotReadyError(RuntimeError):
    """Carry a server-defined public service name and a diagnostic for local logs."""

    def __init__(self, service: str, reason: _Reason, detail: str) -> None:
        """Keep the existing detailed error for callers that already consume it."""
        super().__init__(detail)
        self.service = service
        self.reason = reason

    def public_message(self) -> str:
        """Describe why readiness failed without publishing service endpoints."""
        reason = {
            "starting": "is still starting",
            "timeout": "did not become ready before the deadline",
            "unavailable": "is unavailable",
        }[self.reason]
        return f"Selected {self.service} service {reason}."
