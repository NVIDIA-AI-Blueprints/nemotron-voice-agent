# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record what played from LiveKit's native speech handles."""

from collections.abc import Iterator
from dataclasses import dataclass

from livekit.agents import llm, tts
from livekit.agents.voice import SpeechHandle

from .writer import Result


@dataclass
class Presentation:
    """Track one drafted or verbatim line through SDK playback."""

    text: str
    results: list[Result]
    earlier_playback: dict | None
    drafted: bool = False
    failure: tts.TTSError | None = None
    interrupted_by_tts: bool = False
    remaining: str = ""
    playback: dict | None = None
    awaiting_writer: bool = False
    interrupted: bool = False


def record_playback(
    handle: SpeechHandle,
    speech: Presentation | None,
    records: list[dict],
    *,
    sequence: Iterator[int],
    caller_sequence: int | None,
) -> tuple[dict, bool] | None:
    """Append playback evidence and report whether the speech was interrupted."""
    batch = speech.results if speech else []
    messages = [item for item in handle.chat_items if isinstance(item, llm.ChatMessage) and item.role == "assistant"]
    spoken = "\n".join(
        item.text_content
        for item in messages
        if item.text_content and item.metrics.get("started_speaking_at") is not None
    )
    if not spoken and not batch:
        return None
    failure = speech.failure if speech else None
    error = failure or handle.exception()
    cut = handle.interrupted or any(item.interrupted for item in messages)
    complete = bool(spoken) and not cut and error is None and not (speech and speech.awaiting_writer)
    if complete and speech and (earlier := speech.earlier_playback) is not None:
        if records and records[-1] is earlier and (caller_sequence is None or caller_sequence < earlier["sequence"]):
            spoken = " ".join(filter(None, (earlier["recorded_sentence_prefix"], spoken)))
            records.pop()
        elif earlier["recorded_sentence_prefix"]:
            complete = False
    state = "complete" if complete else "interrupted" if spoken and cut else "partial"
    if not spoken:
        state = "not_heard"
    evidence = [batch[0].evidence()] if len(batch) == 1 and batch[0].item else []
    seq = next(sequence)
    playback = {
        "sequence": seq,
        "line_id": seq,
        "kind": "result" if batch else "reply",
        "playback_state": state,
        "audio_started": bool(spoken),
        "recorded_sentence_prefix": spoken,
        "complete_conveyance": complete,
        "delegation_ids": list(dict.fromkeys(result.delegation for result in batch if result.delegation)),
        "work_refs": list(
            dict.fromkeys(result.attribution.branch_ref for result in batch if result.attribution is not None)
        ),
        "results": evidence,
    }
    records.append(playback)
    return playback, cut
