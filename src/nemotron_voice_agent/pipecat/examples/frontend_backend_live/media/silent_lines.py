# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep sentence text behind the audio written by the output transport."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    CancelFrame,
    DataFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    OutputAudioRawFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_output import BaseOutputTransport

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.spoken import Outcome
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.talker import RESPONSE_KEY

if TYPE_CHECKING:
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.spoken import SpokenLines

STITCHED_FAILURE_KEY = "stitched_synthesis_failed"
PLAYBACK_KEY = "frontend_playback"
_PCM_POSITION = "frontend_pcm_position"
_PCM_SENTENCE = "frontend_pcm_sentence"
_PCM_DRAIN = "frontend_pcm_drain"


@dataclass
class AudioWriteGap(DataFrame):
    """The duration of an audio write the output transport did not confirm."""

    duration: Fraction
    retryable: bool


class PlaybackOutput(BaseOutputTransport):
    """Report transport write gaps and drain per-sentence audio before forwarding its text."""

    def __init__(self, *args, **kwargs):
        """Keep incomplete PCM packets and the resampler before the transport."""
        super().__init__(*args, **kwargs)
        self._pcm_resampler = create_stream_resampler(clear_after_secs=None)
        self._pcm_rate: int | None = None
        self._pcm_source: OutputAudioRawFrame | None = None
        self._pcm_remainder = b""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Keep sentence text ordered behind any buffered tail."""
        if direction is FrameDirection.DOWNSTREAM and self.audio_chunk_size:
            if isinstance(frame, OutputAudioRawFrame):
                await self._write_pcm(frame)
                return
            if (
                isinstance(frame, (TTSTextFrame, SilentSentence))
                and _PCM_DRAIN in frame.metadata
                and _PCM_SENTENCE in frame.metadata
            ):
                await self._drain_pcm()
                frame.metadata[_PCM_DRAIN] = self.sample_rate
            elif isinstance(frame, TTSStoppedFrame):
                await self._drain_pcm()
            elif isinstance(frame, (CancelFrame, InterruptionFrame, LLMFullResponseStartFrame)):
                await self._pcm_resampler.reset()
                self._pcm_source = None
                self._pcm_remainder = b""
        await super().process_frame(frame, direction)

    async def _write_pcm(self, frame: OutputAudioRawFrame) -> None:
        if self._pcm_rate is not None and self._pcm_rate != frame.sample_rate:
            if self._pcm_source is not None:
                await self._queue_packets(self._pcm_source, await self._pcm_resampler.flush())
            self._pcm_resampler = create_stream_resampler(clear_after_secs=None)
        self._pcm_rate = frame.sample_rate
        self._pcm_source = frame
        pcm = await self._pcm_resampler.resample(frame.audio, frame.sample_rate, self.sample_rate)
        await self._queue_packets(frame, pcm)

    async def _drain_pcm(self) -> None:
        """Send the sentence's partial packet without synthesizing an end-of-speech event."""
        if source := self._pcm_source:
            pcm = self._pcm_remainder + await self._pcm_resampler.flush()
            pad = -len(pcm) % self.audio_chunk_size
            self._pcm_remainder = b""
            await self._queue_packets(source, pcm + bytes(pad))
            self._pcm_source = None

    async def _queue_packets(self, source: OutputAudioRawFrame, pcm: bytes) -> None:
        pcm = self._pcm_remainder + pcm
        complete = len(pcm) - len(pcm) % self.audio_chunk_size
        self._pcm_remainder = pcm[complete:]
        if complete:
            packet = replace(source, audio=pcm[:complete], sample_rate=self.sample_rate)
            packet.transport_destination = source.transport_destination
            packet.interruptible = source.interruptible
            await super().process_frame(packet, FrameDirection.DOWNSTREAM)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        """Put unsuccessful writes in the same order as successful audio."""
        samples, rate = frame.num_frames, frame.sample_rate
        try:
            written = await super().write_audio_frame(frame)
        except Exception:
            await self.push_frame(AudioWriteGap(Fraction(samples, rate), retryable=False))
            raise
        if not written:
            await self.push_frame(AudioWriteGap(Fraction(samples, rate), self.playback_writable()))
        return written

    def playback_writable(self) -> bool:
        """Whether the output can still attempt another write."""
        return self.is_usable


@dataclass
class SentenceSynthesisFailed(DataFrame):
    """A failed sentence in the same audio queue as its text."""

    context_id: str


@dataclass
class SilentSentence(DataFrame):
    """Keep the position of an unspoken sentence without passing it as heard text."""

    words: str


class SilentSentences(FrameProcessor):
    """Drop text whose sentence failed or received no audio in per-sentence TTS."""

    def __init__(self, **kwargs):
        """Start with no audio yet."""
        super().__init__(**kwargs)
        self._audio = False
        self._failed_context: str | None = None

    async def process_frame(self, frame, direction: FrameDirection) -> None:
        """Use the sentence's ordered synthesis and audio evidence before passing its text on."""
        await super().process_frame(frame, direction)
        if direction is FrameDirection.DOWNSTREAM:
            if isinstance(frame, OutputAudioRawFrame) and frame.audio:
                self._audio = True
            elif isinstance(frame, SentenceSynthesisFailed):
                self._failed_context = frame.context_id
                return
            elif isinstance(frame, TTSTextFrame):
                failed = self._failed_context is not None and self._failed_context == frame.context_id
                had_audio, self._audio = self._audio, False
                if failed:
                    self._failed_context = None
                if failed or not had_audio:
                    silent = SilentSentence(frame.raw_text or frame.text)
                    silent.transport_destination = frame.transport_destination
                    silent.interruptible = frame.interruptible
                    silent.pts = frame.pts
                    frame = silent
                if had_audio and not frame.pts:
                    frame.metadata[_PCM_DRAIN] = None
            elif isinstance(frame, (LLMFullResponseStartFrame, InterruptionFrame)):
                self._audio = False
                self._failed_context = None
        await self.push_frame(frame, direction)


class SentenceAudioPositions(FrameProcessor):
    """Attach each text boundary to the sample duration sent into the output transport."""

    def __init__(self):
        """Begin with an empty audio stream."""
        super().__init__()
        self._position = Fraction()
        self._sentence_start = self._sentence_end = Fraction()

    async def process_frame(self, frame, direction: FrameDirection) -> None:
        """Mark text and stop boundaries before Pipecat resamples or buffers audio."""
        await super().process_frame(frame, direction)
        if direction is FrameDirection.DOWNSTREAM:
            if isinstance(frame, OutputAudioRawFrame):
                self._position += Fraction(frame.num_frames, frame.sample_rate)
            elif isinstance(frame, (TTSTextFrame, SilentSentence)):
                if self._position != self._sentence_end or isinstance(frame, SilentSentence):
                    self._sentence_start, self._sentence_end = self._sentence_end, self._position
                frame.metadata[_PCM_SENTENCE] = self._sentence_start, self._sentence_end
            elif isinstance(frame, TTSStoppedFrame):
                frame.metadata[_PCM_POSITION] = self._position
            elif isinstance(frame, (LLMFullResponseStartFrame, InterruptionFrame)):
                self._position = Fraction()
                self._sentence_start = self._sentence_end = self._position
        await self.push_frame(frame, direction)


class PlaybackText(FrameProcessor):
    """Release only audible text and link Pipecat's turn boundaries to the associated response."""

    def __init__(self, lines: SpokenLines, **kwargs):
        """Record confirmed output inline so an interruption cannot flush queued evidence."""
        super().__init__(enable_direct_mode=True, **kwargs)
        self.lines = lines
        self._response: int | None = None
        self._playing = False
        self._position = Fraction()
        self._held: deque[tuple[Fraction, Fraction, TTSTextFrame, int]] = deque()
        self._gaps: list[tuple[Fraction, Fraction]] = []
        self._sentences: list[tuple[str, bool]] = []
        self._synthesis_failed = False
        self._retryable: bool | None = None

    async def process_frame(self, frame, direction: FrameDirection) -> None:
        """Read the playout of each response as its frames leave the output; pass every frame a caller heard."""
        await super().process_frame(frame, direction)
        frames = self._read(frame) if direction is FrameDirection.DOWNSTREAM else [frame]
        for each in frames:
            await self.push_frame(each, direction)

    def _read(self, frame) -> list[Frame]:
        if isinstance(frame, LLMFullResponseStartFrame) and RESPONSE_KEY in frame.metadata:
            self._reset(frame.metadata[RESPONSE_KEY])
        elif isinstance(frame, AudioWriteGap):
            if self._response is None:
                return []
            start = self._position
            self._position += frame.duration
            self._gaps.append((start, self._position))
            self._retryable = frame.retryable and self._retryable is not False
            return self._spoken_text()
        elif isinstance(frame, OutputAudioRawFrame) and self._response is not None and frame.audio:
            self._position += Fraction(frame.num_frames, frame.sample_rate)
            if not self._playing:
                self._playing = True
                self.lines.started(self._response)
            return [frame, *self._spoken_text()]
        elif isinstance(frame, (TTSTextFrame, SilentSentence)):
            start, end = frame.metadata.pop(_PCM_SENTENCE, (Fraction(), Fraction()))
            rate = frame.metadata.pop(_PCM_DRAIN, None)
            if self._response is not None:
                if rate is not None:
                    self._drained_sentence(start, end, rate)
                if isinstance(frame, TTSTextFrame):
                    self._held.append((start, end, frame, len(self._sentences)))
                    self._sentences.append((frame.raw_text or frame.text, False))
                    return self._spoken_text()
                self._sentences.append((frame.words, False))
                self._synthesis_failed = True
            if isinstance(frame, SilentSentence):
                return []
        elif isinstance(frame, TTSStoppedFrame):
            # Pipecat may pad its final packet. That padding cannot cover the next speech segment.
            boundary = frame.metadata.pop(_PCM_POSITION, self._position)
            self._position = min(self._position, boundary)
            self._clip_gaps(boundary)
        elif isinstance(frame, LLMFullResponseEndFrame) and RESPONSE_KEY in frame.metadata:
            outcome = Outcome.HEARD
            # Pipecat's own write timeout can leave text waiting without a reported gap.
            if self._gaps or self._held:
                outcome = Outcome.PLAYBACK_FAILED
            elif self._synthesis_failed or frame.metadata.get(STITCHED_FAILURE_KEY):
                outcome = Outcome.SYNTHESIS_FAILED
            if playback := self.lines.ended(
                frame.metadata[RESPONSE_KEY], outcome=outcome, retryable=self._retryable is True
            ):
                frame.metadata[PLAYBACK_KEY] = replace(playback, sentences=tuple(self._sentences))
                frame.interruptible = False
            self._reset(None)
        elif isinstance(frame, InterruptionFrame):
            if playback := self.lines.cut(self._response, newest=frame.metadata.get(RESPONSE_KEY)):
                outcome = playback.outcome
                if self._gaps:
                    outcome = Outcome.PLAYBACK_FAILED
                elif self._synthesis_failed:
                    outcome = Outcome.SYNTHESIS_FAILED
                frame.metadata[PLAYBACK_KEY] = replace(playback, outcome=outcome, sentences=tuple(self._sentences))
            self._reset(None)
        return [frame]

    def _drained_sentence(self, start: Fraction, end: Fraction, rate: int) -> None:
        """Test sentence coverage at the output rate, then discard padding."""
        duration = end - start
        if duration and self._position < start + Fraction(max(1, int(duration * rate)), rate):
            self._gaps.append((max(start, self._position), end))
        self._position = end
        self._clip_gaps(end)

    def _clip_gaps(self, boundary: Fraction) -> None:
        self._gaps = [(start, min(end, boundary)) for start, end in self._gaps if start < boundary]

    def _spoken_text(self) -> list[Frame]:
        frames: list[Frame] = []
        while self._playing and self._held and self._held[0][1] <= self._position:
            start, end, frame, sentence = self._held.popleft()
            if not any(gap_start < end and start < gap_end for gap_start, gap_end in self._gaps):
                words, _ = self._sentences[sentence]
                self._sentences[sentence] = words, frame.append_to_context
                frames.append(frame)
        if frames and self._response is not None:
            self.lines.record_sentences(self._response, self._sentences)
        return frames

    def _reset(self, response: int | None) -> None:
        self._response = response
        self._playing = False
        self._position = Fraction()
        self._held.clear()
        self._gaps.clear()
        self._sentences.clear()
        self._synthesis_failed = False
        self._retryable = None
