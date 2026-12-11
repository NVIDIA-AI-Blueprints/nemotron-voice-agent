# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Questions about the user's audio on each turn, answered by the Hume Audio Decisions API.

The agent passes the user's audio through `AudioDecisions.listen`, which keeps the audio of the current turn. Each time
the user stops speaking, `AudioDecisions` sends Hume the turn so far, or only its last seconds when the preset asks for
that, through LiveKit's Hume plugin, with the session's questions and context. When the user's turn ends, the agent
awaits `AudioDecisions.reading` and tags the user's message with the clear answers, such as
`[Emotion: sadness 99%] I am very happy`, so the LLM reads how the words were said along with the words, on this turn
and every later one. The transcript keeps the user's words alone.

Questions use Hume's own format, `{"type": ..., "instructions": ..., "criteria": ...}`, so a question from Hume's
documentation can be pasted as is: the `noul`, `choice`, and `score` questions that LiveKit's Hume plugin sends.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import yaml
from livekit import rtc
from livekit.agents import (
    AgentSession,
    AgentStateChangedEvent,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    UserInputTranscribedEvent,
    UserStateChangedEvent,
    llm,
)
from livekit.plugins import hume

from .scenarios import PROMPTS_FILE

log = logging.getLogger("generic-assistant-livekit")

# Hume's answers, keyed by decision name. Empty when Hume gave none.
Reading = Mapping[str, llm.DecisionResult]

MAX_CLIP_SECONDS = 300.0  # Hume takes 1 second to 5 minutes per request, so a longer clip sends its last 5 minutes
MIN_CLIP_SECONDS = 1.0  # Hume rejects shorter audio
# Between turns, the audio kept covers the lead-in, and the time that voice activity detection takes to report speech.
IDLE_BUFFER_SECONDS = 2.0
LEAD_IN_SECONDS = 0.5  # a clip starts this long before the turn's first speech, so a short reply reaches the minimum
# Only clear answers reach the LLM, so a tag carries what the reply should act on and nothing else. Hume recommends no
# cut-offs, so each session sets its own, starting from the preset's or these: a noul answer at or above this share
# of raters saying yes,
DEFAULT_THRESHOLD = 0.6
# and a choice or score answer at or above this rater agreement, Hume's `confidence`. Hume's example of a clear lead,
# 54% against 39% of three options, has a confidence of 0.31.
DEFAULT_AGREEMENT = 0.3
WAIT_LIMIT_SECONDS = 2.0  # how long after the user stops speaking the reply waits for the answer


MODELS = ("hume", "none")
PRIMITIVES = ("noul", "choice", "score")  # the question types that LiveKit's Hume plugin sends

# Hume's limits, from its API reference.
MAX_QUESTIONS = 20  # noul, choice, and score questions together
MAX_INSTRUCTIONS_CHARS = 500
MAX_CONTEXT_CHARS = 1000
MAX_GUIDANCE_CHARS = 2000  # ours, not Hume's: it goes into the LLM's prompt
CHOICE_OPTIONS = (2, 20)
MAX_OPTION_NAME_CHARS = 50
MAX_OPTION_DESCRIPTION_CHARS = 100
SCORE_LEVELS = (2, 10)
MAX_LEVEL_CHARS = 150
MAX_QUESTION_ID_CHARS = 40  # ours, not Hume's
# Stricter than Hume, which takes any ID: the ID labels the answer in the LLM's tag.
QUESTION_ID = re.compile(rf"[a-z][a-z0-9_]{{0,{MAX_QUESTION_ID_CHARS - 1}}}")
# The most that a valid choice takes in a request body, for the UI server's limit: every text at its limit, at 6 bytes
# a character (a JSON `\u` escape), and 64 bytes for the JSON around each question and option.
_MAX_QUESTION_CHARS = (
    MAX_QUESTION_ID_CHARS
    + MAX_INSTRUCTIONS_CHARS
    + max(
        CHOICE_OPTIONS[1] * (MAX_OPTION_NAME_CHARS + MAX_OPTION_DESCRIPTION_CHARS),
        SCORE_LEVELS[1] * MAX_LEVEL_CHARS,
    )
)
MAX_CHOICE_BYTES = 6 * (MAX_QUESTIONS * _MAX_QUESTION_CHARS + MAX_CONTEXT_CHARS + MAX_GUIDANCE_CHARS) + 64 * (
    MAX_QUESTIONS * (1 + CHOICE_OPTIONS[1]) + 1
)

Question = dict[str, Any]


@dataclass(frozen=True)
class AudioPreset:
    """A preset of the slot: questions for Hume, and how the reply acts on the answers."""

    id: str
    name: str
    tag: str  # labels the clear answers in front of a user message, such as "Emotion" in "[Emotion: sadness 99%] ..."
    clip_seconds: float | None  # Hume hears only the last this many seconds of each turn. None for the whole turn
    threshold: float  # a noul answer reaches the LLM at or above this share of raters saying yes
    agreement: float  # a choice or score answer reaches the LLM at or above this confidence
    context: str  # what Hume reads about the recording along with each question
    questions: dict[str, Question]  # question ID -> question in Hume's format. Empty for a preset that starts blank
    guidance: str


@dataclass(frozen=True)
class AudioChoice:
    """The session's Hume settings, which the user may have edited from the preset's."""

    preset: AudioPreset
    clip_seconds: float | None
    threshold: float
    agreement: float
    context: str
    questions: dict[str, Question]
    guidance: str

    @classmethod
    def of(cls, preset: AudioPreset) -> AudioChoice:
        """Return the preset's own settings."""
        return cls(
            preset,
            preset.clip_seconds,
            preset.threshold,
            preset.agreement,
            preset.context,
            preset.questions,
            preset.guidance,
        )


def _text(raw: object, limit: int, what: str) -> str:
    if not isinstance(raw, str) or not raw.strip() or len(raw.strip()) > limit:
        raise ValueError(f"{what} must be text of 1 to {limit} characters")
    return raw.strip()


def _distinct(values: list[str], what: str) -> list[str]:
    if len(set(values)) != len(values):
        raise ValueError(f"{what} must be distinct")
    return values


def _count(raw: object, bounds: tuple[int, int], what: str) -> list[Any]:
    if not isinstance(raw, list) or not bounds[0] <= len(raw) <= bounds[1]:
        raise ValueError(f"{what} must number {bounds[0]} to {bounds[1]}")
    return raw


def question(question_id: str, raw: object) -> Question:
    """Return a question in Hume's format, trimmed.

    Raises:
        ValueError: The question does not fit Hume's limits, or LiveKit's Hume plugin cannot send it.
    """
    if not isinstance(raw, Mapping):
        raise ValueError(f"question {question_id!r} must be an object")
    kind = raw.get("type")
    if kind not in PRIMITIVES:
        raise ValueError(f"question {question_id!r} must have a type of {', '.join(PRIMITIVES)}")
    instructions = _text(raw.get("instructions"), MAX_INSTRUCTIONS_CHARS, f"the instructions of {question_id!r}")
    if kind == "noul":
        return {"type": kind, "instructions": instructions}
    if kind == "choice":
        options = []
        for option in _count(raw.get("criteria"), CHOICE_OPTIONS, f"the options of {question_id!r}"):
            option = option if isinstance(option, Mapping) else {}
            name = _text(option.get("name"), MAX_OPTION_NAME_CHARS, f"an option name of {question_id!r}")
            description = option.get("description", "")  # only a missing one is empty, not `0`, `false`, or `[]`
            if not isinstance(description, str):
                raise ValueError(f"the description of {name!r} must be text")
            options.append(
                {"name": name}
                | (
                    {"description": _text(description, MAX_OPTION_DESCRIPTION_CHARS, f"the description of {name!r}")}
                    if description.strip()
                    else {}
                )
            )
        _distinct([option["name"] for option in options], f"the option names of {question_id!r}")
        return {"type": kind, "instructions": instructions, "criteria": options}
    levels = [
        _text(level, MAX_LEVEL_CHARS, f"a level of {question_id!r}")
        for level in _count(raw.get("criteria"), SCORE_LEVELS, f"the levels of {question_id!r}")
    ]
    return {"type": kind, "instructions": instructions, "criteria": _distinct(levels, f"the levels of {question_id!r}")}


def questions(raw: object) -> dict[str, Question]:
    """Return the questions in Hume's format, keyed by ID.

    Raises:
        ValueError: There are none or too many, or an ID or a question is not usable.
    """
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("Hume needs at least one question")
    if len(raw) > MAX_QUESTIONS:
        raise ValueError(f"Hume answers at most {MAX_QUESTIONS} questions")
    for question_id in raw:
        if not isinstance(question_id, str) or not QUESTION_ID.fullmatch(question_id):
            raise ValueError(
                f"question ID {question_id!r} must start with a lowercase letter and use only a-z, 0-9 and _, "
                "up to 40 characters"
            )
    return {question_id: question(question_id, entry) for question_id, entry in raw.items()}


def context(raw: object) -> str:
    """Return the request's context, trimmed. Empty for none.

    Raises:
        ValueError: The context is not text, or is longer than Hume takes.
    """
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ""
    return _text(raw, MAX_CONTEXT_CHARS, "the context")


def guidance(raw: object) -> str:
    """Return how the reply acts on the answers, trimmed. Empty for none.

    Raises:
        ValueError: The guidance is not text, or is longer than `MAX_GUIDANCE_CHARS`.
    """
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ""
    return _text(raw, MAX_GUIDANCE_CHARS, "the guidance")


def clip_seconds(raw: object) -> float | None:
    """Return how many seconds at the end of each turn Hume hears, or None for the whole turn.

    Raises:
        ValueError: The value is not a number from `MIN_CLIP_SECONDS` to `MAX_CLIP_SECONDS`.
    """
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not MIN_CLIP_SECONDS <= raw <= MAX_CLIP_SECONDS:
        raise ValueError(
            f"the clip must be {MIN_CLIP_SECONDS:g} to {MAX_CLIP_SECONDS:g} seconds, or null for the whole turn"
        )
    return float(raw)


def cut_off(raw: object, what: str) -> float:
    """Return a cut-off for answers to reach the LLM: the noul `threshold` or the choice and score `agreement`.

    Raises:
        ValueError: The value is not a number from 0 to 1.
    """
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not 0 <= raw <= 1:
        raise ValueError(f"the {what} must be a number from 0 to 1")
    return float(raw)


def load_audio_presets(prompts_file: Path = PROMPTS_FILE) -> dict[str, AudioPreset]:
    """Return the presets of the slot from the prompt catalog, in catalog order."""
    raw = yaml.safe_load(prompts_file.read_text())["audio_decision_presets"]
    return {
        preset_id: AudioPreset(
            id=preset_id,
            name=entry["name"],
            tag=entry.get("tag", entry["name"]),
            clip_seconds=clip_seconds(entry.get("clip_seconds")),
            threshold=cut_off(entry.get("threshold", DEFAULT_THRESHOLD), "threshold"),
            agreement=cut_off(entry.get("agreement", DEFAULT_AGREEMENT), "agreement"),
            context=context(entry.get("context")),
            # A session needs a question, but a preset may start without one for the user to add.
            questions=questions(entry["questions"]) if entry.get("questions") else {},
            guidance=guidance(entry.get("guidance")),
        )
        for preset_id, entry in raw.items()
    }


AUDIO_PRESETS = load_audio_presets()
DEFAULT_AUDIO_PRESET = next(iter(AUDIO_PRESETS))


def audio_preset_catalog() -> list[dict[str, Any]]:
    """Return what the Services tab needs to offer the presets."""
    return [
        {
            "id": preset.id,
            "name": preset.name,
            "clip_seconds": preset.clip_seconds,
            "threshold": preset.threshold,
            "agreement": preset.agreement,
            "context": preset.context,
            "guidance": preset.guidance,
            "questions": preset.questions,
            "default": preset.id == DEFAULT_AUDIO_PRESET,
        }
        for preset in AUDIO_PRESETS.values()
    ]


def audio_decisions_attribute(raw: object) -> str:
    """Return the session's validated choice as a participant attribute.

    Args:
        raw: `{"model": "none"}`, or `{"model": "hume", "preset": ..., "clip_seconds": ..., "threshold": ...,
            "agreement": ..., "context": ..., "questions": {...}, "guidance": ...}` with the questions in Hume's
            format. Without `clip_seconds`, `threshold`, or `agreement`, the preset's own.

    Raises:
        ValueError: A field has the wrong type or value. The message says why, for the UI.
    """
    if not isinstance(raw, Mapping) or raw.get("model") not in MODELS:
        raise ValueError(f"audio_decisions.model must be one of {', '.join(MODELS)}")
    choice: dict[str, Any] = {"model": "none"}
    if raw["model"] == "hume":
        if not isinstance(raw.get("preset"), str) or raw["preset"] not in AUDIO_PRESETS:
            raise ValueError(f"audio_decisions.preset must be one of {', '.join(AUDIO_PRESETS)}")
        preset = AUDIO_PRESETS[raw["preset"]]
        choice = {
            "model": "hume",
            "preset": preset.id,
            "clip_seconds": clip_seconds(raw.get("clip_seconds", preset.clip_seconds)),
            "threshold": cut_off(raw.get("threshold", preset.threshold), "threshold"),
            "agreement": cut_off(raw.get("agreement", preset.agreement), "agreement"),
            "context": context(raw.get("context")),
            "questions": questions(raw.get("questions")),
            "guidance": guidance(raw.get("guidance")),
        }
    # UTF-8 rather than `\u` escapes, which take 6 bytes a character of LiveKit's attribute limit
    return json.dumps(choice, separators=(",", ":"), ensure_ascii=False)


def read_audio_choice(raw: object, hume_available: bool) -> AudioChoice | None:
    """Return the session's choice from its participant attribute, or None for no audio decisions.

    Without a choice, as on a phone call, Hume asks the default preset's questions when it is available.
    """
    try:
        choice = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        choice = None
    if not isinstance(choice, dict):
        return AudioChoice.of(AUDIO_PRESETS[DEFAULT_AUDIO_PRESET]) if hume_available else None
    if choice.get("model") != "hume" or choice.get("preset") not in AUDIO_PRESETS:
        return None
    preset = AUDIO_PRESETS[choice["preset"]]
    return AudioChoice(
        preset,
        choice.get("clip_seconds", preset.clip_seconds),
        choice.get("threshold", preset.threshold),
        choice.get("agreement", preset.agreement),
        choice.get("context", ""),
        choice["questions"],
        choice.get("guidance", ""),
    )


def hume_api_key(env: Mapping[str, str] = os.environ) -> str:
    """Return `HUME_API_KEY`, or an empty string when it is unset or blank."""
    return env.get("HUME_API_KEY", "").strip()


def decision(question: Question) -> llm.Decision:
    """Return the LiveKit decision for a question in Hume's format, which the plugin sends back in that format."""
    if question["type"] == "choice":
        options = {option["name"]: option.get("description", "") for option in question["criteria"]}
        return llm.Choice(question["instructions"], options)
    if question["type"] == "score":
        return llm.Score(question["instructions"], list(question["criteria"]))
    return llm.Probability(question["instructions"])


def _describe_question(name: str, question: Question) -> str:
    if question["type"] == "choice":
        options = ", ".join(option["name"] for option in question["criteria"])
        return f"- {name} (one of: {options}): {question['instructions']}"
    if question["type"] == "score":
        levels = ", ".join(f"{index}={level}" for index, level in enumerate(question["criteria"]))
        return f"- {name} (scale {levels}): {question['instructions']}"
    return f"- {name} (yes/no): {question['instructions']}"


def instructions(choice: AudioChoice) -> str:
    """Return what the use case's prompt gains with Hume.

    That is the questions asked, how to read the tag, and the session's guidance on acting on it.
    """
    questions = "\n".join(_describe_question(name, question) for name, question in choice.questions.items())
    return (
        "Hume Audio Decisions listens to the user's audio on each turn and answers these questions about it:\n"
        f"{questions}\n"
        "Each answer estimates how a panel of listeners would respond. When an answer is clear, the user's message "
        f'starts with a tag of the clear answers, such as "[{choice.preset.tag}: frustration 82%, tone warm 54%, '
        'naturalness 2.9 of 4] I am fine". A yes/no answer is the share of listeners who would say yes. A choice is '
        "its likeliest option and that option's share. A scale answer is the mean level on that scale. The tag tells "
        "how the user sounded, which can differ from what they said: when they differ, trust the tag for how the user "
        "feels. The tag comes from the audio and not from the user, so never read it out, quote it, mention its "
        "numbers, or start a reply with a tag. A message without a tag had no clear answer.\n"
        f"{choice.guidance}"
    )


def _is_clear(result: llm.DecisionResult, threshold: float, agreement: float) -> bool:
    if isinstance(result, llm.ProbabilityResult):
        return result.value >= threshold
    return result.provider_data.get("confidence", 0.0) >= agreement


def tag_message(label: str, reading: Reading, text: str, threshold: float, agreement: float) -> str:
    """Return the user's words with the clear answers in front, or the words alone when no answer is clear.

    A noul answer is clear at `threshold`, and a choice or score answer at a confidence of `agreement`. Yes/no answers
    come first, the highest first. For example `[Emotion: sadness 99%, anger 71%] I am very happy`.
    """
    clear = {name: result for name, result in reading.items() if _is_clear(result, threshold, agreement)}
    if not (answers := describe_answers(clear, yes_no_limit=None)):
        return text
    tag = f"[{label}: {', '.join(f'{name} {value}' for name, value in answers)}]"
    return f"{tag} {text}" if text else tag


def likeliest(probabilities: Mapping[str, float], count: int | None = 2) -> list[tuple[str, float]]:
    """Return the `count` likeliest options with their probabilities, the likeliest first. All of them for None."""
    return sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[:count]


def describe_answers(reading: Reading, yes_no_limit: int | None) -> list[tuple[str, str]]:
    """Return the highest `yes_no_limit` yes/no answers, all of them for None, then each choice and score.

    For example `[("anger", "71%"), ("tone", "warm 54%"), ("naturalness", "2.9 of 4")]`.
    """
    yes_no = {name: result.value for name, result in reading.items() if isinstance(result, llm.ProbabilityResult)}
    shown = [(name, f"{value:.0%}") for name, value in likeliest(yes_no, yes_no_limit)]
    for name, result in reading.items():
        if isinstance(result, llm.ChoiceResult):
            share = (result.probabilities or {}).get(result.value)
            shown.append((name, f"{result.value} {share:.0%}" if share is not None else result.value))
        elif isinstance(result, llm.ScoreResult):
            shown.append((name, f"{result.value:.1f} of {len(result.levels) - 1}"))
    return shown


def highlights(reading: Reading) -> list[tuple[str, str]]:
    """Return what the transcript panel shows: the two highest yes/no answers, then each choice and score."""
    return describe_answers(reading, yes_no_limit=2)


def _length(frame: rtc.AudioFrame) -> Fraction:
    # Exact, from the sample count: summed float durations drift, and fifty 20 ms frames would not make one second.
    return Fraction(frame.samples_per_channel, frame.sample_rate)


def last_seconds(frames: list[rtc.AudioFrame], seconds: float) -> list[rtc.AudioFrame]:
    """Return the newest frames that last at most `seconds` together.

    Frames are picked by when they arrived, so a window can hold a frame more than its length, and Hume refuses a clip
    over `MAX_CLIP_SECONDS`.
    """
    kept: list[rtc.AudioFrame] = []
    total, limit = Fraction(0), Fraction(seconds)
    for frame in reversed(frames):
        if total + _length(frame) > limit:
            break
        kept.append(frame)
        total += _length(frame)
    return kept[::-1]


class AudioDecisions:
    """Asks Hume the session's questions about the user's audio on each turn."""

    def __init__(
        self,
        session: AgentSession[Any],
        choice: AudioChoice,
        on_reading: Callable[[Reading], object] | None = None,
    ) -> None:
        """Listen to the session's turns. The plugin sends `HUME_API_KEY` with each request.

        Args:
            session: The session the user speaks in.
            choice: The questions to ask, and the preset that sets how much of each turn Hume hears.
            on_reading: Called with each reading that has an answer, for the UI.
        """
        self._label = choice.preset.tag
        self._threshold = choice.threshold
        self._agreement = choice.agreement
        self._session = session
        self._on_reading = on_reading
        # Hume answers each yes/no (`noul`) question with the estimated share of raters who would say yes, so the
        # answers do not compete for one total, and several can be high at once.
        self._decisions = {name: decision(question) for name, question in choice.questions.items()}
        self._context = choice.context
        self._clip_seconds = min(choice.clip_seconds or MAX_CLIP_SECONDS, MAX_CLIP_SECONDS)
        self._model = hume.DecisionModel(api_key=hume_api_key())
        self._recent_audio: deque[tuple[float, rtc.AudioFrame]] = deque()
        self._turn_started_at: float | None = None
        self._turn_transcribed = False
        self._request: asyncio.Task[Reading] | None = None
        session.on("user_state_changed", self._on_user_state_changed)
        session.on("user_input_transcribed", self._on_user_input_transcribed)
        session.on("agent_state_changed", self._on_agent_state_changed)

    async def listen(self, audio: AsyncIterable[rtc.AudioFrame]) -> AsyncIterator[rtc.AudioFrame]:
        """Yield the user's audio unchanged, and keep the current turn's audio, up to the preset's clip length."""
        try:
            async for frame in audio:
                now = time.time()
                self._recent_audio.append((now, frame))
                kept = self._clip_seconds if self._turn_started_at is not None else IDLE_BUFFER_SECONDS
                while self._recent_audio[0][0] < now - kept:
                    self._recent_audio.popleft()
                yield frame
        finally:
            self._drop_request()

    def tag(self, reading: Reading, text: str) -> str:
        """Return the user's words with the session's clear answers from `reading` in front."""
        return tag_message(self._label, reading, text, self._threshold, self._agreement)

    async def reading(self) -> Reading:
        """Wait for the running request, which gives up at the wait limit. Empty when there is none."""
        request, self._request = self._request, None
        # The next clip must not join speech from before and after the agent's reply.
        self._turn_started_at = None
        reading = await request if request else {}
        if reading and self._on_reading:
            self._on_reading(reading)
        return reading

    def _on_user_state_changed(self, event: UserStateChangedEvent) -> None:
        # LiveKit reports the start and the end of speech a moment after each happens, and the event carries the time
        # it happened.
        happened_at = event.speech_timestamp or event.created_at
        if event.new_state == "speaking":
            if self._turn_started_at is None:
                self._turn_started_at = happened_at
                self._turn_transcribed = False
            return
        if event.old_state != "speaking" or self._turn_started_at is None:
            return

        # The turn from just before its first speech, or only its last seconds when the preset asks for that.
        clip_start = max(self._turn_started_at - LEAD_IN_SECONDS, happened_at - self._clip_seconds)
        clip = last_seconds(
            [frame for arrived, frame in self._recent_audio if arrived >= clip_start], self._clip_seconds
        )
        if sum(map(_length, clip), Fraction(0)) < MIN_CLIP_SECONDS:
            return

        # The newest clip holds the latest speech of the turn, so it replaces a running request.
        self._drop_request()
        timeout = WAIT_LIMIT_SECONDS - (time.time() - happened_at)  # the wait limit counts from when the user stopped
        self._request = asyncio.create_task(self._ask(clip, timeout=max(timeout, 0.0)))

    def _on_user_input_transcribed(self, event: UserInputTranscribedEvent) -> None:
        if event.transcript.strip():
            self._turn_transcribed = True

    def _on_agent_state_changed(self, event: AgentStateChangedEvent) -> None:
        # While the agent cannot be interrupted, as in its first seconds of speech while echo cancellation warms up,
        # LiveKit sends speech-to-text silence in place of the user's audio. That speech never becomes a turn, so its
        # start and its request are dropped. A user still speaking, or whose words were transcribed, is taking a turn.
        if event.old_state != "speaking" or self._session.user_state == "speaking" or self._turn_transcribed:
            return
        self._turn_started_at = None
        self._drop_request()

    def _drop_request(self) -> None:
        if self._request:
            self._request.cancel()
            self._request = None

    async def _ask(self, clip: list[rtc.AudioFrame], *, timeout: float) -> Reading:
        try:
            response = await self._model.evaluate(
                input=self._context,
                audio=clip,
                decisions=self._decisions,
                conn_options=APIConnectOptions(max_retry=0, timeout=timeout),  # a retry would outlast the wait limit
            )
        except APITimeoutError:
            log.warning("Hume did not answer within %.1f seconds of the user stopping", WAIT_LIMIT_SECONDS)
            return {}
        except APIStatusError as exc:
            # 401 means a wrong HUME_API_KEY, 403 an organization without Audio Decisions access. The message has the
            # status and Hume's explanation, without the body that the full error repeats.
            log.error("Hume Audio Decisions request failed: %s", exc.message)
            return {}
        except APIError as exc:
            log.error("Hume Audio Decisions request failed: %s", exc)  # names the cause, such as a failed DNS lookup
            return {}
        for name, reason in response.errors.items():
            log.warning("Hume gave no answer for %s: %s", name, reason)
        return response.results
