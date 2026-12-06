# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107
"""The voice's lines, settled by the playout the edge after the output reports and the words the aggregator records."""

import unittest

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.spoken import Line, LineKind, Outcome, SpokenLines

TEXT = "First part. Your order number is A B 12."


class Settled:
    def __init__(self):
        self.events: list[tuple] = []

    def heard(self, line):
        self.events.append(("heard", line.heard, line.outcome is Outcome.CUT))

    def not_heard(self, line, *, audio_exhausted=False):
        self.events.append(("not_heard",))

    def say_again(self, line):
        self.events.append(("again",))


def playing(*, text=TEXT, tells=(), started=True):
    """Return lines with ``text`` handed and started if ``started``, and their :class:`Settled`."""
    settled = Settled()
    spoken = SpokenLines(settled, observe=lambda *a, **k: None)
    spoken.handed(Line(LineKind.REPLY, text, tells=tells, number=1))
    if started:
        spoken.started(1)
    return spoken, settled


class SpokenLinesTests(unittest.TestCase):
    def test_a_cut_with_audio_but_no_recorded_words_settles_with_an_empty_prefix(self):
        spoken, settled = playing()
        spoken.played(spoken.cut(1), "")
        self.assertEqual(settled.events, [("heard", "", True)])

    def test_a_cut_settles_once_the_aggregator_reports_words(self):
        spoken, settled = playing(tells=("del_1",))
        cut = spoken.cut(1)
        self.assertEqual(settled.events, [])
        self.assertTrue(spoken.in_flight())
        [line] = spoken.context_lines(("del_1",), ())
        evidence = spoken.presentation(line)
        self.assertEqual((evidence["recorded_sentence_prefix"], evidence["state"]), ("", "playing"))
        self.assertEqual(evidence["text"], TEXT)
        self.assertFalse(evidence["complete_conveyance"])
        self.assertTrue(spoken.played(cut, "First part."))
        self.assertFalse(spoken.played(cut, ""))
        self.assertEqual(settled.events, [("heard", "First part.", True)])
        self.assertFalse(spoken.in_flight())
        self.assertEqual(spoken.context_lines(("del_1",), ()), (line,))
        evidence = spoken.presentation(line)
        self.assertEqual((evidence["recorded_sentence_prefix"], evidence["state"]), ("First part.", "cut"))

    def test_a_cut_before_any_audio_played_settles_at_once(self):
        spoken, settled = playing(started=False)
        spoken.handed(Line(LineKind.REPLY, "Next line.", number=2))
        spoken.handed(Line(LineKind.REPLY, "Future line.", number=3))
        self.assertIsNone(spoken.cut(1, newest=2))
        self.assertEqual(settled.events, [("not_heard",), ("not_heard",)])
        self.assertEqual(tuple(spoken.lines), (3,))

    def test_a_whole_line_keeps_the_aggregator_words(self):
        spoken, _ = playing(text="First part.\nYour order number is A B 12.", tells=("del_1",))
        first = spoken.ended(1)
        spoken.handed(Line(LineKind.REPLY, "Second line.", tells=("del_2",), number=2))
        spoken.started(2)
        second = spoken.ended(2)
        spoken.played(first, "First part. \nYour order number is A B 12.")
        [first_line] = spoken.context_lines(("del_1",), ())
        self.assertEqual(first_line.heard, "First part. \nYour order number is A B 12.")
        self.assertTrue(spoken.presentation(first_line)["complete_conveyance"])
        [second_line] = spoken.context_lines(("del_2",), ())
        self.assertFalse(second_line.fully_played)
        spoken.played(second, "Second line.")
        self.assertEqual(spoken.context_lines(("del_2",), ()), (second_line,))
        self.assertTrue(second_line.fully_played)

    def test_a_silent_sentence_never_promotes_generated_text_to_playback(self):
        spoken, settled = playing(tells=("del_1",))
        stamp = spoken.context_stamp(("del_1",), ())
        playback = spoken.ended(1)
        self.assertEqual(settled.events, [])
        self.assertEqual(spoken.context_stamp(("del_1",), ()), stamp)
        spoken.played(playback, "")
        self.assertEqual(settled.events, [("heard", "", False)])
        self.assertNotEqual(spoken.context_stamp(("del_1",), ()), stamp)
        [line] = spoken.context_lines(("del_1",), ())
        evidence = spoken.presentation(line)
        self.assertEqual(evidence["recorded_sentence_prefix"], "")
        self.assertTrue(evidence["audio_started"])
        self.assertFalse(evidence["complete_conveyance"])


class ScopedSpokenLinesTests(unittest.TestCase):
    def make(self):
        return SpokenLines(Settled(), observe=lambda *a, **kw: None)

    def heard(self, spoken, line):
        spoken.handed(line)
        spoken.started(line.number)
        spoken.played(spoken.ended(line.number), line.text)

    def test_consumed_inflight_or_queued_progress_does_not_resurrect_when_audio_settles(self):
        for already_handed in (False, True):
            with self.subTest(already_handed=already_handed):
                spoken = self.make()
                line = Line(LineKind.STATUS, "Old A progress.", ("D3",), number=1, work_tells=frozenset(("A",)))
                spoken.register(line)
                if already_handed:
                    spoken.handed(line)
                    spoken.started(1)
                spoken.forget_work("A")
                if not already_handed:
                    line.number = 9
                    spoken.handed(line)
                    spoken.started(9)
                spoken.played(spoken.ended(line.number), line.text)
                self.assertEqual(line.heard, line.text)
                self.assertEqual(spoken.context_lines((), ("A",)), ())
                self.assertEqual(spoken.context_lines(("D3",), ()), ())
                later = Line(LineKind.STATUS, "New A evidence.", number=10, work_tells=frozenset(("A",)))
                self.heard(spoken, later)
                self.assertEqual(spoken.context_lines((), ("A",)), (later,))

    def test_host_binding_associates_actual_unscoped_leadin_without_retagging_or_splitting(self):
        spoken = self.make()
        request = ((1, "Check both."),)
        line = Line(LineKind.LEAD_IN, "Checking both.", ("D3",), tells=("D3",), number=1, handoff_request=request)
        spoken.handed(line)
        spoken.started(1)
        spoken.played(spoken.cut(1), "Checking")
        self.assertFalse(spoken.heard_handoff(line.text, "D3", None, request))
        line = Line(LineKind.LEAD_IN, line.text, ("D3",), tells=("D3",), number=2, handoff_request=request)
        self.heard(spoken, line)
        spoken.bind_work("A", "D3")
        self.assertTrue(spoken.heard_handoff(line.text, "D3", "A", request))
        self.assertFalse(spoken.heard_handoff(line.text, "D3", "A", ((2, "Check both."),)))
        self.assertFalse(spoken.heard_handoff(line.text + " One is ready.", "D3", "A", request))
        spoken.bind_work("B", "D3")
        self.assertFalse(spoken.heard_handoff(line.text, "D3", "A", request))
        self.assertEqual(line.work_tells, frozenset())
        self.assertEqual(line.delegation_ids, ("D3",))
        self.assertEqual(
            [said.heard for said in spoken.context_lines((), ("A", "B"))],
            ["Checking", line.text],
        )
        spoken.forget_work("A")
        self.assertIs(spoken.context_lines((), ("B",))[-1], line)
        self.assertIs(spoken.context_lines(("D3",), ())[-1], line)
        spoken.forget_work("B")
        self.assertEqual(spoken.context_lines(("D3",), ()), ())
