# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind NVIDIA ASR drain completion to a Realtime turn's native commit."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from livekit import rtc
from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, APIConnectOptions, LanguageCode, stt
from livekit.agents.types import NotGivenOr
from livekit.agents.utils import aio
from livekit.plugins.nvidia import stt as nvidia_stt


@dataclass
class _TurnTranscript:
    segments: list[stt.SpeechData] = field(default_factory=list)
    final: stt.SpeechEvent | None = None
    revision: int = 0

    def settle(self, revision: int) -> stt.SpeechEvent | None:
        """Retire the given turn without changing any newer transcript."""
        if revision != self.revision:
            return None
        final, self.final = self.final, None
        self.segments.clear()
        self.revision += 1
        return final


@dataclass(frozen=True)
class _CommitReceipt:
    pending: Callable[[], bool]
    revision: int


@dataclass(frozen=True)
class _CommitFlush(nvidia_stt.SpeechStream._FlushSentinel):
    receipt: _CommitReceipt | None


@dataclass
class _CommitBoundary(stt.SpeechEvent):
    receipt: _CommitReceipt | None = None
    drained: bool = False


@dataclass(kw_only=True)
class _TranscriptEvent(stt.SpeechEvent):
    original: stt.SpeechEvent
    revision: int


class _TranscriptEvents:
    """Tag queued recognition events while preserving the SDK queue and metrics tee."""

    def __init__(self, channel: aio.Chan[stt.SpeechEvent], transcript: _TurnTranscript) -> None:
        self._channel = channel
        self._transcript = transcript
        self._next_revision = transcript.revision

    def send_nowait(self, event: stt.SpeechEvent) -> None:
        if isinstance(event, _CommitBoundary) and event.receipt is not None:
            self._next_revision = event.receipt.revision + 1
        elif event.type in (stt.SpeechEventType.INTERIM_TRANSCRIPT, stt.SpeechEventType.FINAL_TRANSCRIPT):
            event = _TranscriptEvent(
                type=event.type, original=event, revision=max(self._next_revision, self._transcript.revision)
            )
        self._channel.send_nowait(event)

    @property
    def closed(self) -> bool:
        return self._channel.closed

    def close(self) -> None:
        self._channel.close()


class _CommitInput(nvidia_stt.SpeechStream._InputChan):
    """Carry each native commit on its flush marker in the SDK's timed audio queue."""

    reserved: _CommitReceipt | None = None
    received: _CommitReceipt | None = None

    def send_nowait(self, value: rtc.AudioFrame | nvidia_stt.SpeechStream._FlushSentinel) -> None:
        """Attach the pending receipt without changing SDK resampling or flush ordering."""
        if isinstance(value, nvidia_stt.SpeechStream._FlushSentinel):
            value = _CommitFlush(self.reserved)
            self.reserved = None
        super().send_nowait(value)

    def recv_nowait(self) -> rtc.AudioFrame | nvidia_stt.SpeechStream._FlushSentinel:
        """Expose the receipt for the marker the provider sender is processing."""
        value = super().recv_nowait()
        self.received = value.receipt if isinstance(value, _CommitFlush) else None
        return value


class RealtimeNvidiaSpeechStream(nvidia_stt.SpeechStream):
    """Publish one final transcript per native commit after NVIDIA ASR drains."""

    def __init__(
        self, *, stt: nvidia_stt.STT, conn_options: APIConnectOptions, language: str, transcript: _TurnTranscript
    ) -> None:
        """Keep native flush ownership on the stream and transcript ownership on the caller turn."""
        super().__init__(stt=stt, conn_options=conn_options, language=language)
        self._input_ch = _CommitInput()
        self._event_ch = _TranscriptEvents(self._event_ch, transcript)
        self._draining_receipt: _CommitReceipt | None = None
        self._draining_attempt: nvidia_stt._RecognitionAttempt | None = None
        self._transcript = transcript

    def reserve_commit(self, pending: Callable[[], bool]) -> None:
        """Reserve this stream's next pinned SDK flush for one native commit."""
        reserved = self._input_ch.reserved
        if reserved is None or not reserved.pending():
            self._input_ch.reserved = _CommitReceipt(pending, self._transcript.revision)

    async def __anext__(self) -> stt.SpeechEvent:
        """Keep available speech as interim text until the ordered drain boundary."""
        while True:
            event = await super().__anext__()
            if isinstance(event, _CommitBoundary):
                if (receipt := event.receipt) is not None:
                    final = self._transcript.settle(receipt.revision)
                    if final is not None and event.drained and receipt.pending():
                        return final
                continue
            if not isinstance(event, _TranscriptEvent):
                return event
            if event.revision != self._transcript.revision:
                continue
            event = event.original

            latest = event.alternatives[0]
            if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                self._transcript.segments.append(latest)
                parts = self._transcript.segments
            else:
                parts = [*self._transcript.segments, latest]
            if len(parts) > 1:
                transcript = replace(
                    latest,
                    text=" ".join(part.text for part in parts),
                    start_time=parts[0].start_time,
                    words=[word for part in parts for word in part.words or ()] or None,
                )
                event = replace(event, alternatives=[transcript])
            if event.type == stt.SpeechEventType.INTERIM_TRANSCRIPT:
                self._transcript.final = None
                return event
            self._transcript.final = event
            return replace(event, type=stt.SpeechEventType.INTERIM_TRANSCRIPT)

    def _handle_response(self, response: Any, attempt: nvidia_stt._RecognitionAttempt) -> None:
        receipt = self._draining_receipt
        if attempt is self._draining_attempt and receipt is not None and not receipt.pending():
            for result in response.results:
                if result.alternatives:
                    self._mark_provider_progress()
                    if result.is_final and result.alternatives[0].transcript.strip():
                        attempt.mark_final_transcript()
            return
        super()._handle_response(response, attempt)

    async def _finish_recognition_segment(
        self,
        attempt: nvidia_stt._RecognitionAttempt,
        start_replay: Callable[[list[bytes], float], nvidia_stt._RecognitionAttempt],
    ) -> None:
        receipt, self._input_ch.received = self._input_ch.received, None
        self._draining_receipt = receipt
        self._draining_attempt = attempt

        def replay(chunks: list[bytes], offset: float) -> nvidia_stt._RecognitionAttempt:
            retried = start_replay(chunks, offset)
            self._draining_attempt = retried
            return retried

        drained = False
        try:
            await super()._finish_recognition_segment(attempt, replay)
            drained = not self._input_ch.closed
        finally:
            self._event_ch.send_nowait(
                _CommitBoundary(type=stt.SpeechEventType.END_OF_SPEECH, receipt=receipt, drained=drained)
            )
            # A connection retry must not replay a retired segment across its consumed flush marker.
            if receipt is not None and not receipt.pending() and self._attempt is self._draining_attempt:
                self._attempt = None
            self._draining_receipt = None
            self._draining_attempt = None


class RealtimeNvidiaSTT(nvidia_stt.STT):
    """Use the native NVIDIA streaming recognizer with commit receipts."""

    def __init__(self, **kwargs: Any) -> None:
        """Retain recognized segments when the SDK opens a replacement stream."""
        super().__init__(**kwargs)
        self._transcript = _TurnTranscript()

    def clear_turn(self) -> None:
        """Isolate new input from events still queued on the stream being cleared."""
        self._transcript = _TurnTranscript()

    def settle_on_commit(self, future: asyncio.Future[str]) -> None:
        """Retire input on native completion even if its flush never drains."""
        transcript = self._transcript
        revision = transcript.revision
        future.add_done_callback(lambda _: transcript.settle(revision))

    def stream(
        self, *, language: NotGivenOr[str] = NOT_GIVEN, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> RealtimeNvidiaSpeechStream:
        """Create a streaming recognizer whose flush is visible to the adapter."""
        if self._opts.inference_mode == "offline":
            raise ValueError("stream() requires inference_mode='streaming'; use recognize() for offline models")
        effective_language = self._opts.language_code if language is NOT_GIVEN else LanguageCode(language)
        return RealtimeNvidiaSpeechStream(
            stt=self, conn_options=conn_options, language=effective_language, transcript=self._transcript
        )
