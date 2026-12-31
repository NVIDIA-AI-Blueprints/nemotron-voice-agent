# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public Realtime terminal details for model response outcomes."""

from typing import Any
from unicodedata import category

PROVIDER_ERROR_MESSAGE = "The upstream service could not complete the response."
INCOMPLETE_FINISH_REASONS = frozenset({"length", "content_filter"})


def has_speakable_text(text: str) -> bool:
    """Check for content beyond whitespace and Unicode punctuation."""
    return any(not char.isspace() and not category(char).startswith("P") for char in text)


def failed_model_output_details(code: str, message: str) -> dict[str, Any]:
    """Describe a provider failure without exposing private service details."""
    return {
        "type": "failed",
        "error": {"type": "server_error", "code": code, "message": message},
    }


def empty_model_output_details() -> dict[str, Any]:
    """Describe a completed model request that returned no user-visible output."""
    return failed_model_output_details("empty_llm_response", "The language model returned no output.")


def provider_error_details() -> dict[str, Any]:
    """Describe an upstream failure whose diagnostic output is private."""
    return failed_model_output_details("provider_error", PROVIDER_ERROR_MESSAGE)


def incomplete_model_output_details(finish_reason: str) -> dict[str, Any]:
    """Map model token and content cutoffs to Realtime status details."""
    return {"type": "incomplete", "reason": "max_output_tokens" if finish_reason == "length" else "content_filter"}
