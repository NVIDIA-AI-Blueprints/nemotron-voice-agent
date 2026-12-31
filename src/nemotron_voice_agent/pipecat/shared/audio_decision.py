# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streaming audio-decision turn analysis and voice-emotion context injection.

Defines the vendor-neutral audio-decision contract (:class:`AudioDecisionQuestion`,
:class:`AudioDecisionUpdate`, :class:`AudioTurnEnd`, :class:`EmotionContextInjector`,
and :func:`create_audio_decision_turn_analyzer`) so examples depend on the
``audio-decisions`` service slot rather than a concrete backend.

Currently supported backends:
  - ``dialog-dcn``: :class:`DialogDCNStreamTurnAnalyzer` speaking the
    ``/v1/stream`` WebSocket protocol of PolyAI's Dialog-DCN-1 server.
"""

import asyncio
import contextlib
import json
import math
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from loguru import logger
from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, BaseTurnParams, EndOfTurnState
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
)
from pipecat.metrics.metrics import MetricsData, TurnMetricsData
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from websockets.asyncio.client import connect

from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER

TURN_QUESTION = "Has the user finished their turn, so the assistant should reply now?"
TURN_OPTIONS = ("Yes.", "No, the user paused mid-thought and will keep talking.")
TURN_LABELS = {TURN_OPTIONS[0]: "finished", TURN_OPTIONS[1]: "not_finished"}
SAMPLE_RATE = 16000
_STREAM_LOST_FALLBACK_MS = 1000.0
_EMOTION_TAG_PREFIX = "[voice emotion:"
_EMOTION_TAG_RE = re.compile(r"\[Voice emotion:[^\]]*\]\s*", re.IGNORECASE)


@dataclass(frozen=True)
class AudioDecisionQuestion:
    """A multiple-choice question evaluated alongside turn detection on the same stream.

    Parameters:
        id: Short identifier shown as the decision name in the UI.
        text: Plain-language question asked about the streamed user audio.
        options: Mapping of short UI label to the option text sent to the backend.
    """

    id: str
    text: str
    options: dict[str, str]


@dataclass(frozen=True)
class AudioDecisionUpdate:
    """One streamed decision tick from an audio-decisions backend.

    Parameters:
        audio_seconds: Seconds of user turn audio heard so far.
        latency_ms: Server answer latency for this tick, in milliseconds.
        finished: Probability that the user has finished their turn.
        answers: Per-question probability distribution keyed by short option label.
    """

    audio_seconds: float
    latency_ms: float
    finished: float
    answers: dict[str, dict[str, float]]


def audio_decision_message(update: AudioDecisionUpdate, *, turn_id: str = "turn") -> dict[str, Any]:
    """Format a streamed audio-decision tick as an ``audio-decisions`` server message for the UI.

    Args:
        update: The streamed answers for the current turn.
        turn_id: Question identifier that drives turn endings.

    Returns:
        A payload matching the ``audio-decisions`` RTVI message schema.
    """
    model_secs = round(update.latency_ms / 1000, 4)
    decisions = []
    for question_id, probs in update.answers.items():
        options = sorted(
            [{"label": label, "probability": round(probability, 4)} for label, probability in probs.items()],
            key=lambda option: option["probability"],
            reverse=True,
        )
        item: dict[str, Any] = {
            "name": "turn_end" if question_id == turn_id else question_id,
            "options": options,
            "model_secs": model_secs,
        }
        if question_id == turn_id:
            item["drives_turns"] = True
        decisions.append(item)
    return {
        "type": "audio-decisions",
        "clip_secs": round(update.audio_seconds, 2),
        "model_secs": model_secs,
        "latency_secs": model_secs,
        "turn_decision_secs": model_secs,
        "decisions": decisions,
    }


@dataclass(frozen=True)
class AudioTurnEnd:
    """Why an audio-decision turn analyzer ended a turn.

    Parameters:
        by_model: Whether the model's probability of a finished turn reached the threshold,
            rather than the silence fallback passing.
        finished: The model's latest probability of a finished turn.
        threshold: The threshold in force.
        silence_secs: The silence after the voice activity detector's stop, in seconds.
        latency_ms: How long the model took on its latest answer, in milliseconds.
        peak_finished: The highest finished-turn probability seen during the turn.
    """

    by_model: bool
    finished: float
    threshold: float
    silence_secs: float
    latency_ms: float
    peak_finished: float = 0.0


def _conversation(context: LLMContext | None, messages: int) -> list[dict[str, str]]:
    if not context or messages <= 0:
        return []
    lines = [
        {"role": m["role"], "text": m["content"].strip()}
        for m in context.get_messages()
        if isinstance(m, dict)
        and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str)
        and m["content"].strip()
    ]
    return lines[-messages:]


class DialogDCNStreamTurnAnalyzer(BaseTurnAnalyzer):
    """Ends the user's turn when Silero hears a stop and Dialog-DCN-1 hears the turn finished.

    A streaming turn model in Smart Turn's place in a
    :class:`~pipecat.turns.user_stop.TurnAnalyzerUserTurnStopStrategy`, next
    to Silero. The first speech of a turn opens a stream with the last
    ``preroll_secs`` of audio before it; every later frame of the turn goes to
    the stream, which closes when the turn ends. Failing the model, the turn
    ends once the user has been silent for ``silence_fallback_secs``. When the
    server can't be reached, only the fallback ends turns.

    Example::

        analyzer = DialogDCNStreamTurnAnalyzer(base_url="http://dialog-dcn:8000", context=context)
        params = LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer)])
        )
    """

    def __init__(
        self,
        *,
        base_url: str,
        context: LLMContext | None = None,
        threshold: float = 0.9,
        silence_fallback_secs: float | None = None,
        history_messages: int = 0,
        preroll_secs: float = 0.5,
        interval_ms: int = 100,
        extra_questions: Sequence[AudioDecisionQuestion] = (),
        on_update: Callable[[AudioDecisionUpdate], Awaitable[None]] | None = None,
        on_turn_end: Callable[[AudioTurnEnd], Awaitable[None]] | None = None,
    ):
        """Initialize the analyzer.

        Args:
            base_url: Where the Dialog-DCN-1 server is served, such as ``http://dialog-dcn:8000``.
            context: The conversation, whose latest messages go before each turn's audio.
            threshold: The probability of a finished turn from which the turn ends.
            silence_fallback_secs: Seconds of silence after speech that end the turn, or
                ``None`` to leave the turn to the model.
            history_messages: How many of the latest user and assistant messages to send; 0 sends audio only.
            preroll_secs: Seconds of audio before the first speech to send with it.
            interval_ms: How often the server answers while audio arrives, in milliseconds.
            extra_questions: Additional multiple-choice questions answered on the same audio stream.
            on_update: Called with each streamed tick's answers.
            on_turn_end: Called with why each turn ended.
        """
        super().__init__()
        base = base_url.rstrip("/")
        if base.startswith(("ws://", "wss://")):
            self._url = f"{base}/v1/stream"
        else:
            self._url = "ws" + base.removeprefix("http") + "/v1/stream"
        self._context = context
        self._threshold = threshold
        self._history_messages = history_messages
        self._preroll_bytes = int(preroll_secs * SAMPLE_RATE) * 2
        self._interval_ms = interval_ms
        self._extra_questions = tuple(extra_questions)
        self._on_update = on_update
        self._on_turn_end = on_turn_end
        self._label_maps: dict[str, dict[str, str]] = {
            "turn": dict(TURN_LABELS),
            **{q.id: {text: label for label, text in q.options.items()} for q in self._extra_questions},
        }
        self._params = BaseTurnParams()
        self._stop_ms = math.inf
        self.set_silence_fallback(silence_fallback_secs)
        self._preroll = bytearray()
        self._pending = bytearray()
        self._new_audio = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._end_task: asyncio.Task | None = None
        self._stream_failed = False
        self._finished = 0.0
        self._peak_finished = 0.0
        self._latency_ms = 0.0
        self._speech_triggered = False
        self._silence_ms = 0.0
        self._ended = False
        self._metrics: MetricsData | None = None
        self._warned_rate = False

    @property
    def speech_triggered(self) -> bool:
        """Whether the user has spoken since the turn began."""
        return self._speech_triggered

    @property
    def params(self) -> BaseTurnParams:
        """The analyzer's parameters, of which there are none to share."""
        return self._params

    def append_audio(self, buffer: bytes, is_speech: bool) -> EndOfTurnState:
        """Stream the turn's audio, and end the turn when Silero is quiet and the model hears it finished.

        Args:
            buffer: The audio, as 16-bit mono PCM.
            is_speech: Whether the voice activity detector hears the user speaking.

        Returns:
            Complete on the audio where the turn ends, otherwise incomplete.
        """
        if self.sample_rate != SAMPLE_RATE:
            if not self._warned_rate:
                logger.error(f"{type(self).__name__}: needs {SAMPLE_RATE} Hz input audio, got {self.sample_rate} Hz")
                self._warned_rate = True
            return EndOfTurnState.INCOMPLETE
        if is_speech:
            if not self._speech_triggered:
                self._stream_failed = False
            self._ended = False
            self._speech_triggered = True
            self._silence_ms = 0.0
            if (self._task is None or self._task.done()) and not self._stream_failed:
                self._open(bytes(self._preroll) + buffer)
                self._preroll.clear()
                return EndOfTurnState.INCOMPLETE
        if self._task is None and not self._speech_triggered:
            if self._preroll_bytes > 0:
                self._preroll += buffer
                del self._preroll[: -self._preroll_bytes]
            return EndOfTurnState.INCOMPLETE
        if self._task is not None and not self._task.done():
            self._pending += buffer
            self._new_audio.set()
        if is_speech or not self._speech_triggered:
            return EndOfTurnState.INCOMPLETE
        self._silence_ms += len(buffer) / 2 / SAMPLE_RATE * 1000
        if self._finished >= self._threshold:
            return self._end(by_model=True)
        effective_stop_ms = (
            _STREAM_LOST_FALLBACK_MS if (self._stream_failed and self._stop_ms == math.inf) else self._stop_ms
        )
        if self._silence_ms >= effective_stop_ms:
            return self._end(by_model=False)
        return EndOfTurnState.INCOMPLETE

    async def analyze_end_of_turn(self) -> tuple[EndOfTurnState, MetricsData | None]:
        """Whether the turn has ended, checked when Silero hears the user stop.

        Returns:
            Complete once the turn has ended, and the model's probability as turn metrics.
        """
        if not self._ended and self._speech_triggered and self._finished >= self._threshold:
            self._end(by_model=True)
        metrics, self._metrics = self._metrics, None
        return (EndOfTurnState.COMPLETE if self._ended else EndOfTurnState.INCOMPLETE), metrics

    def clear(self):
        """Forget the turn and close its stream."""
        self._ended = False
        self._speech_triggered = False
        self._stream_failed = False
        self._silence_ms = 0.0
        self._metrics = None
        self._close()

    async def cleanup(self):
        """Close the stream and cancel any pending turn-end callback."""
        await super().cleanup()
        for task in (self._task, self._end_task):
            if task:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._task = None
        self._end_task = None

    def set_silence_fallback(self, silence_fallback_secs: float | None) -> None:
        """Change the seconds of silence after speech that end the turn, during the call.

        Args:
            silence_fallback_secs: The new fallback, or ``None`` to leave the turn to the model.
        """
        self._stop_ms = math.inf if silence_fallback_secs is None else silence_fallback_secs * 1000

    def set_threshold(self, threshold: float) -> None:
        """Change the probability of a finished turn from which the turn ends, during the call.

        Args:
            threshold: The new threshold.
        """
        self._threshold = threshold

    def _end(self, *, by_model: bool) -> EndOfTurnState:
        reason = f"finished {self._finished:.2f}" if by_model else f"{self._silence_ms / 1000:.2f}s of silence"
        logger.info(f"{type(self).__name__}: turn ended on {reason} (threshold {self._threshold})")
        self._metrics = TurnMetricsData(
            processor=str(self), is_complete=True, probability=self._finished, e2e_processing_time_ms=self._silence_ms
        )
        if self._on_turn_end:
            end = AudioTurnEnd(
                by_model,
                self._finished,
                self._threshold,
                self._silence_ms / 1000,
                self._latency_ms,
                self._peak_finished,
            )
            self._end_task = asyncio.get_running_loop().create_task(self._notify_turn_end(end))
        self._ended = True
        self._speech_triggered = False
        self._stream_failed = False
        self._silence_ms = 0.0
        self._close()
        return EndOfTurnState.COMPLETE

    async def _notify_turn_end(self, end: AudioTurnEnd) -> None:
        if not self._on_turn_end:
            return
        try:
            await self._on_turn_end(end)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"{type(self).__name__}: turn-end callback failed: {e!r}")

    def _open(self, audio: bytes) -> None:
        self._finished = 0.0
        self._peak_finished = 0.0
        self._pending = bytearray(audio)
        self._new_audio.set()
        questions = [{"id": "turn", "text": TURN_QUESTION, "options": list(TURN_OPTIONS)}]
        questions.extend(
            {"id": q.id, "text": q.text, "options": list(q.options.values())} for q in self._extra_questions
        )
        start = {
            "type": "start",
            "messages": _conversation(self._context, self._history_messages),
            "questions": questions,
            "interval_ms": self._interval_ms,
        }
        self._task = asyncio.get_running_loop().create_task(self._stream(start))

    def _close(self) -> None:
        task, self._task = self._task, None
        if task:
            task.cancel()
        self._pending.clear()
        self._finished = 0.0
        self._peak_finished = 0.0

    async def _stream(self, start: dict) -> None:
        try:
            async with connect(self._url, open_timeout=5, max_size=None) as websocket:
                await websocket.send(json.dumps(start))

                async def send() -> None:
                    while True:
                        await self._new_audio.wait()
                        self._new_audio.clear()
                        audio, self._pending = bytes(self._pending), bytearray()
                        if audio:
                            await websocket.send(audio)

                sender = asyncio.create_task(send())
                try:
                    async for message in websocket:
                        update = json.loads(message)
                        if update.get("type") == "error":
                            raise RuntimeError(update.get("message"))
                        if update.get("type") == "answers":
                            parsed: dict[str, dict[str, float]] = {}
                            for item in update.get("answers", []):
                                qid = item.get("id", "")
                                labels = self._label_maps.get(qid, {})
                                parsed[qid] = {
                                    labels.get(opt, opt): float(prob) for opt, prob in item.get("probs", {}).items()
                                }
                            self._finished = parsed.get("turn", {}).get("finished", self._finished)
                            self._peak_finished = max(self._peak_finished, self._finished)
                            self._latency_ms = float(update.get("latency_ms", 0.0))
                            audio_seconds = float(update.get("audio_seconds", 0.0))
                            logger.debug(
                                f"{type(self).__name__}: {audio_seconds:.2f}s heard, "
                                f"finished {self._finished:.3f}, {self._latency_ms:.0f} ms, "
                                f"silence {self._silence_ms:.0f} ms"
                            )
                            if self._on_update and parsed:
                                try:
                                    await self._on_update(
                                        AudioDecisionUpdate(
                                            audio_seconds=audio_seconds,
                                            latency_ms=self._latency_ms,
                                            finished=self._finished,
                                            answers=parsed,
                                        )
                                    )
                                except asyncio.CancelledError:
                                    raise
                                except Exception as e:
                                    logger.warning(f"{type(self).__name__}: update callback failed: {e!r}")
                finally:
                    sender.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await sender
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"{type(self).__name__}: lost the stream to {self._url}: {e!r}")
            self._finished = 0.0
            self._stream_failed = True
        finally:
            if self._task is asyncio.current_task():
                self._task = None


class EmotionContextInjector(FrameProcessor):
    """Attach the latest non-neutral voice emotion to outbound LLM requests only.

    Sits between the user aggregator and the LLM. Leaves the stored context
    untouched so chat history stays clean and vLLM prefix caching on the static
    system prompt and earlier turns remains intact.
    """

    def __init__(
        self,
        *,
        question_id: str = "emotion",
        min_confidence: float = 0.55,
        ignore_labels: frozenset[str] = frozenset({"neutral"}),
    ) -> None:
        """Build the processor for ``question_id`` with confidence gating."""
        super().__init__()
        self._question_id = question_id
        self._min_confidence = min_confidence
        self._ignore_labels = ignore_labels
        self._latest: tuple[str, float] | None = None

    def update(self, update: AudioDecisionUpdate) -> None:
        """Record the top emotion probability from the latest streamed tick."""
        probs = update.answers.get(self._question_id)
        if not probs:
            return
        label, prob = max(probs.items(), key=lambda item: item[1])
        self._latest = (label, prob)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Forward frames; append a tone tag suffix to the latest user turn when confident."""
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            latest, self._latest = self._latest, None
            if latest is not None:
                label, prob = latest
                if label not in self._ignore_labels and prob >= self._min_confidence:
                    tagged = self._tagged_frame(frame, label, prob)
                    if tagged is not None:
                        await self.push_frame(tagged, direction)
                        return
        await self.push_frame(frame, direction)

    def _tagged_frame(self, frame: LLMContextFrame, label: str, prob: float) -> LLMContextFrame | None:
        source = frame.context
        messages = list(source.get_messages())
        tag = f"[Voice emotion: {label}]"
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            if not isinstance(msg, dict) or msg.get("role") == "system":
                continue
            if msg.get("role") != "user":
                return None
            content = msg.get("content")
            if isinstance(content, str):
                messages[idx] = {**msg, "content": f"{content} {tag}"}
            elif isinstance(content, list):
                messages[idx] = {**msg, "content": [*content, {"type": "text", "text": f" {tag}"}]}
            else:
                return None
            logger.info(f"EmotionContextInjector: injected {tag} (p={prob:.2f})")
            context = LLMContext(messages, tools=source.tools, tool_choice=source.tool_choice)
            tagged = LLMContextFrame(context=context, speculation=frame.speculation)
            tagged.metadata.update(frame.metadata)
            return tagged
        return None


class EmotionTagFilter(FrameProcessor):
    """Strip any accidental ``[Voice emotion: ...]`` tag echoed by the LLM before TTS.

    Runs downstream of the LLM with zero buffering on normal tokens; only holds
    a short partial buffer while an open ``[`` could still complete a voice
    emotion tag across token boundaries.
    """

    def __init__(self) -> None:
        """Start with an empty partial-tag buffer."""
        super().__init__()
        self._pending: tuple[LLMTextFrame, str] | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Forward frames, removing any echoed voice-emotion tags from LLM text."""
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InterruptionFrame):
            self._pending = None
            await self.push_frame(frame, direction)
            return

        pending = self._pending
        if pending is not None and (
            pending[0].metadata.get(REALTIME_RESPONSE_OWNER) != frame.metadata.get(REALTIME_RESPONSE_OWNER)
        ):
            pending = None
        if isinstance(frame, LLMFullResponseEndFrame):
            if pending is not None:
                source, remainder = pending
                self._pending = None
                await self.push_frame(self._with_text(source, remainder), direction)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMTextFrame):
            self._pending = None
            prefix = pending[1] if pending is not None else ""
            if not prefix and "[" not in frame.text:
                await self.push_frame(frame, direction)
                return

            text = _EMOTION_TAG_RE.sub("", prefix + frame.text)
            idx = text.rfind("[")
            if idx != -1:
                tail = text[idx:]
                low = tail.lower()
                if "]" not in tail and (_EMOTION_TAG_PREFIX.startswith(low) or low.startswith(_EMOTION_TAG_PREFIX)):
                    self._pending = (frame, tail)
                    text = text[:idx]
            if text:
                await self.push_frame(self._with_text(frame, text), direction)
            return

        await self.push_frame(frame, direction)

    @staticmethod
    def _with_text(source: LLMTextFrame, text: str) -> LLMTextFrame:
        """Give filtered text its own frame ID while keeping its response and delivery options."""
        rewritten = LLMTextFrame(text=text)
        rewritten.metadata.update(source.metadata)
        rewritten.pts = source.pts
        rewritten.transport_source = source.transport_source
        rewritten.transport_destination = source.transport_destination
        rewritten.interruptible = source.interruptible
        rewritten.skip_tts = source.skip_tts
        rewritten.includes_inter_frame_spaces = source.includes_inter_frame_spaces
        rewritten.append_to_context = source.append_to_context
        return rewritten


def create_audio_decision_turn_analyzer(
    backend: str,
    *,
    base_url: str,
    context: LLMContext | None = None,
    threshold: float = 0.8,
    silence_fallback_secs: float | None = 2.0,
    history_messages: int = 0,
    extra_questions: Sequence[AudioDecisionQuestion] = (),
    on_update: Callable[[AudioDecisionUpdate], Awaitable[None]] | None = None,
    on_turn_end: Callable[[AudioTurnEnd], Awaitable[None]] | None = None,
) -> BaseTurnAnalyzer:
    """Build the streaming audio-decision turn analyzer for a configured slot backend."""
    normalized = (backend or "dialog-dcn").strip().lower()
    if normalized == "dialog-dcn":
        return DialogDCNStreamTurnAnalyzer(
            base_url=base_url,
            context=context,
            threshold=threshold,
            silence_fallback_secs=silence_fallback_secs,
            history_messages=history_messages,
            extra_questions=extra_questions,
            on_update=on_update,
            on_turn_end=on_turn_end,
        )
    raise ValueError(f"Unsupported audio-decisions backend: {backend!r}")
