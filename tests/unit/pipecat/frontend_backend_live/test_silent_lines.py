# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107

"""What reads each line's playout after the output: a sentence's text goes on only if audio came for it."""

import asyncio
import unittest

import numpy as np
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    EndWorkerFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TextType,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.tests.utils import SleepFrame, run_test

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.media.silent_lines import (
    PLAYBACK_KEY,
    PlaybackOutput,
    PlaybackText,
    SentenceAudioPositions,
    SentenceSynthesisFailed,
    SilentSentences,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.spoken import Line, LineKind, Outcome, SpokenLines
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.talker import RESPONSE_KEY
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.voice import Voice
from nemotron_voice_agent.pipecat.shared.delegation_contract import CALLER_CONTEXT
from tests.unit.pipecat.frontend_helpers import CONFIG, PROMPTS, AudioSink, Port


class Settled:
    def __init__(self, *, report_sections=False):
        self.events = []
        self.report_sections = report_sections

    def heard(self, line):
        if self.report_sections:
            self.events.append((line.outcome, line.heard, line.confirmed_items))
        else:
            self.events.append(("playback_failed" if line.outcome is Outcome.PLAYBACK_FAILED else "heard", line.heard))

    def not_heard(self, line, *, audio_exhausted=False):
        self.events.append("not_heard")

    def say_again(self, line):
        self.events.append("again")


class Sink(AudioSink):
    """Pipecat's own output transport, set to write each chunk at once."""

    def __init__(self, *, rejected=(), blocked=0, rate=24000, **kwargs):
        super().__init__(**kwargs)
        self._params.audio_out_sample_rate = rate
        self.rejected = rejected
        self.blocked = blocked
        self.writes = 0
        self.written: list[bytes] = []
        if blocked:
            self._params.audio_out_write_timeout_secs = 0.02

    async def write_audio_frame(self, frame) -> bool:
        self.writes += 1
        if self.writes == self.blocked:
            await asyncio.Future()
        if self.writes in self.rejected:
            return False
        if isinstance(frame, TTSAudioRawFrame):
            self.written.append(frame.audio)
        return True


class Output(PlaybackOutput, Sink):
    """Exercise the same write tracking used by the Live transports."""


def response(frame):
    frame.metadata[RESPONSE_KEY] = 1
    return frame


def text(words):
    return TTSTextFrame(text=words, text_type=TextType.SENTENCE)


def audio(ms=100, *, extra_samples=0):
    return TTSAudioRawFrame(audio=b"\x10\x10" * (24 * ms + extra_samples), sample_rate=24000, num_channels=1)


async def speak(
    *sentences,
    chunk_ms=200,
    cut=False,
    rejected=(),
    blocked=0,
    output=None,
    report_sections=False,
    playout=None,
    before_cut=None,
):
    """Return the playout receipt using Pipecat's actual recorded transcript."""
    settled = Settled(report_sections=report_sections)
    if playout is None:
        spoken = SpokenLines(settled, observe=lambda *a, **k: None)
        speech = Line(LineKind.REPLY, "Hi. How can I help?", number=1, item_ends=((3, ("first",)), (19, ("second",))))
    else:
        spoken, speech = playout
    spoken.handed(speech)
    line = [response(LLMFullResponseStartFrame()), TTSStartedFrame(), *sentences]
    assistant = LLMAssistantAggregator(LLMContext())
    interruption = InterruptionFrame()
    end = response(LLMFullResponseEndFrame())
    output = output or Output(chunk_ms=chunk_ms, rejected=rejected, blocked=blocked)
    played = PlaybackText(spoken)

    @assistant.event_handler("on_assistant_turn_stopped")
    async def settle_playout(_, message):
        boundary = interruption if message.interrupted else end
        if playback := boundary.metadata.get(PLAYBACK_KEY):
            spoken.played(playback, message.content)

    @played.event_handler("on_after_process_frame")
    async def cut_after_marker(_, frame):
        if cut and frame is sentences[-1]:
            if before_cut is not None:
                before_cut()
            await output.queue_frame(interruption)
            await output.queue_frame(EndWorkerFrame())

    @assistant.event_handler("on_after_process_frame")
    async def settle_playout_without_transcript(aggregator, frame):
        if isinstance(frame, InterruptionFrame) and getattr(aggregator, "_assistant_turn_interrupted", False):
            return
        if playback := frame.metadata.get(PLAYBACK_KEY):
            asyncio.get_running_loop().call_soon(spoken.played, playback, "")

    pipeline = Pipeline([SilentSentences(), SentenceAudioPositions(), output, played, assistant])
    if not cut:
        line.extend([TTSStoppedFrame(), end])
    async with asyncio.timeout(5):
        await run_test(pipeline, frames_to_send=line, send_end_frame=not cut)
    return settled.events


class SilentLinesTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_next_turn_carries_confirmed_sentences_before_playout_settles(self):
        prompts = PROMPTS.cascade
        result = {"delegation_id": "del_1", "item_id": "answer_1"}
        for complete in (True, False):
            with self.subTest(complete=complete):
                voice = Voice(
                    config=CONFIG,
                    prompts=prompts,
                    lines=PROMPTS.lines,
                    empty_turn_note=prompts.empty_turn_note,
                    delegation=Port(),
                    item_text=lambda _: "",
                )
                line = Line(LineKind.RESULT, "Hi. How can I help?", results=True, number=1, publication_items=(result,))
                early = []

                def record_caller(line=line, voice=voice, early=early):
                    self.assertIsNone(line.outcome)
                    voice.heard_log.caller("Yes, thanks.")
                    early.append(voice.heard_log.delegation_input()[0][0][CALLER_CONTEXT])

                await speak(
                    audio(),
                    text("Hi."),
                    audio(),
                    text("How can I help?") if complete else TTSStartedFrame(),
                    chunk_ms=100,
                    cut=True,
                    playout=(voice.spoken, line),
                    before_cut=record_caller,
                )
                [context] = early
                [before_cut] = context["playback"]
                self.assertLess(before_cut["sequence"], context["caller_turns"][0][0])
                self.assertEqual(before_cut["recorded_sentence_prefix"], line.text if complete else "Hi.")
                self.assertEqual(before_cut["complete_conveyance"], complete)
                self.assertEqual(before_cut["results"], [result])
                [after_cut] = voice.heard_log.delegation_input()[0][0][CALLER_CONTEXT]["playback"]
                if complete:
                    self.assertEqual(after_cut, before_cut)
                else:
                    self.assertEqual(after_cut["playback_state"], "interrupted")
                    self.assertEqual(after_cut["recorded_sentence_prefix"], "Hi.")
                    self.assertFalse(after_cut["complete_conveyance"])

    async def test_only_a_sentence_that_got_audio_passes_its_text_on(self):
        for name, (sentences, outcome) in {
            "a sentence with no audio goes no further; the next is heard": (
                [text("Hi."), audio(), audio(), audio(), text("How can I help?")],
                [("heard", "How can I help?")],
            ),
            "a line whose sentences all got no audio is said once more": (
                [text("Hi."), text("How can I help?")],
                ["again"],
            ),
            "a short first sentence is heard independently of the next sentence": (
                [audio(), text("Hi."), audio(), audio(), audio(), text("How can I help?")],
                [("heard", "Hi. How can I help?")],
            ),
            "a line that played in part is heard and not said once more": (
                [audio(), audio(), text("Hi."), text("How can I help?")],
                [("heard", "Hi.")],
            ),
            "audio alone supplies no words": (
                [audio(), audio()],
                [("heard", "")],
            ),
        }.items():
            with self.subTest(name):
                self.assertEqual(await speak(*sentences), outcome)

        for chunk_ms in (50, 100):
            for cut in (True, False):
                with self.subTest(chunk_ms=chunk_ms, cut=cut):
                    end = TTSStartedFrame() if cut else text("How can I help?")
                    outcome = await speak(audio(chunk_ms), text("Hi."), audio(30), end, chunk_ms=chunk_ms, cut=cut)
                    self.assertEqual(outcome, [("heard", "Hi." if cut else "Hi. How can I help?")])
            with self.subTest(chunk_ms=chunk_ms, earlier_padding=True):
                outcome = await speak(
                    audio(10),
                    text("Hi."),
                    TTSStoppedFrame(),
                    TTSStartedFrame(),
                    audio(30),
                    TTSStartedFrame(),
                    chunk_ms=chunk_ms,
                    cut=True,
                )
                self.assertEqual(outcome, [("heard", "Hi.")])

    async def test_an_idle_gap_does_not_erase_a_finished_sentence(self):
        for rate, chunk_ms, first in ((24000, 50, audio(60)), (8000, 100, audio(100, extra_samples=1))):
            with self.subTest(rate=rate, chunk_ms=chunk_ms):
                output = Output(chunk_ms=chunk_ms, rate=rate)
                heard = await speak(first, text("Hi."), SleepFrame(3.3), TTSStartedFrame(), output=output, cut=True)
                self.assertEqual(heard, [("heard", "Hi.")])
                resampler = create_stream_resampler()
                pcm = await resampler.resample(first.audio, first.sample_rate, rate) + await resampler.flush()
                packet_bytes = rate * chunk_ms * 2 // 1000
                written = b"".join(output.written)
                self.assertEqual(written[len(pcm) :], bytes(-len(pcm) % packet_bytes))
                np.testing.assert_allclose(
                    np.frombuffer(written[: len(pcm)], dtype=np.int16),
                    np.frombuffer(pcm, dtype=np.int16),
                    rtol=0,
                    atol=2,
                )

    async def test_a_cut_lines_audio_never_counts_for_the_next_line(self):
        frames = [
            response(LLMFullResponseStartFrame()),
            TTSStartedFrame(),
            audio(),  # the line is cut while its first sentence is synthesized: its text never comes
            SleepFrame(0.05),
            InterruptionFrame(),
            response(LLMFullResponseStartFrame()),
            TTSStartedFrame(),
            text("Hi."),
            audio(),
            text("How can I help?"),
        ]
        down, _ = await run_test(SilentSentences(), frames_to_send=frames)
        self.assertEqual([frame.text for frame in down if isinstance(frame, TTSTextFrame)], ["How can I help?"])

    async def test_a_rejected_write_only_invalidates_the_sentences_it_overlaps(self):
        for first_audio, cut in ((30, False), (100, False), (100, True)):
            with self.subTest(first_audio=first_audio, cut=cut):
                heard = await speak(
                    audio(first_audio),
                    text("Hi."),
                    TTSStoppedFrame(),
                    TTSStartedFrame(),
                    audio(100),
                    text("How can I help?"),
                    chunk_ms=100,
                    cut=cut,
                    rejected=(1,),
                )
                self.assertEqual(heard, [("playback_failed", "How can I help?")])
        heard = await speak(audio(110), text("Hi."), audio(100), text("How can I help?"), chunk_ms=100, rejected=(2,))
        self.assertEqual(heard, [("playback_failed", "How can I help?")])

    async def test_a_native_write_timeout_keeps_only_the_audio_the_transport_wrote(self):
        heard = await speak(audio(), text("Hi."), audio(), text("How can I help?"), chunk_ms=100, blocked=2)
        self.assertEqual(heard, [("playback_failed", "Hi.")])

    async def test_audio_failure_confirms_only_the_sections_that_played(self):
        for first_missing in (False, True):
            with self.subTest(first_missing=first_missing):
                sentences = (
                    (text("Hi."), audio(), text("How can I help?"))
                    if first_missing
                    else (audio(), text("Hi."), text("How can I help?"))
                )
                words, section = ("How can I help?", "second") if first_missing else ("Hi.", "first")
                self.assertEqual(
                    await speak(*sentences, report_sections=True),
                    [(Outcome.SYNTHESIS_FAILED, words, frozenset((section,)))],
                )
        for first_ms, rejected in ((0, ()), (30, (1,)), (100, (1,)), (100, ())):
            with self.subTest(first_ms=first_ms, rejected=rejected):
                first = text("Hi.")
                first.context_id = "first"
                outcome = Outcome.PLAYBACK_FAILED if rejected else Outcome.SYNTHESIS_FAILED
                played = await speak(
                    *((audio(first_ms),) if first_ms else ()),
                    SentenceSynthesisFailed(first.context_id),
                    first,
                    audio(),
                    text("How can I help?"),
                    chunk_ms=100,
                    rejected=rejected,
                    report_sections=True,
                )
                self.assertEqual(played, [(outcome, "How can I help?", frozenset(("second",)))])

    async def test_zero_written_audio_retries_only_on_an_available_output(self):
        class ClosedOutput(Output):
            def playback_writable(self):
                return False

        self.assertEqual(await speak(audio(), text("Hi."), chunk_ms=100, rejected=(1,)), ["again"])
        self.assertEqual(
            await speak(audio(), text("Hi."), output=ClosedOutput(chunk_ms=100, rejected=(1,))),
            [("playback_failed", "")],
        )
        self.assertEqual(await speak(audio(), text("Hi."), chunk_ms=100, blocked=1), [("playback_failed", "")])
