# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107
"""Branch-specific Voice composition/turnover using actual records, without a model or playback worker."""

import asyncio
import json
import unittest
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.utils.string import TextPartForConcatenation, concatenate_aggregated_text

from nemotron_voice_agent.core.fbl_decision import TalkerDecision
from nemotron_voice_agent.core.fbl_delegations import ReadyResult
from nemotron_voice_agent.core.fbl_ownership import OwnerView, WorkOwnership
from nemotron_voice_agent.core.work_provenance import (
    Attribution,
    Binding,
    OwnerState,
    TaskFact,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.config_manager.schema import MemoryConfig
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.spoken import Line, LineKind, Outcome
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.talker import TalkerCall
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.voice import (
    CALLER,
    RESULT,
    NamedNotice,
    Routing,
    Voice,
    message_tokens,
)
from tests.unit.pipecat.frontend_helpers import CONFIG, PROMPTS, Port


def voice(*, known_origins=True):
    result = Voice(
        config=CONFIG,
        prompts=PROMPTS.cascade,
        lines=PROMPTS.lines,
        empty_turn_note="",
        delegation=Port(),
        item_text=lambda item: "",
        observe=lambda *args, **kw: None,
        clock=lambda: 12.0,
    )
    result.context = LLMContext([])
    return result, shared_ownership(result.worknote, known_origins=known_origins)


def shared_ownership(note, *, known_origins=True):
    """Open two independent Work branches and give both to one response."""
    ownership = WorkOwnership()
    if known_origins:
        for branch, did in (("A", "D1"), ("B", "D2")):
            note.confirm(note.reserve("request " + branch), did)
            note.running(did)
            ownership.transports["O" + branch] = did
            ownership.bindings[branch] = Binding(branch, "O" + branch, 0)
            ownership.owners["O" + branch] = OwnerView(0, OwnerState((branch,), pending=True))
        note.sync_ownership(ownership)
    note.confirm(note.reserve("request A and B together"), "D3")
    note.running("D3")
    ownership.transports["O3"] = "D3"
    ownership.bindings = {branch: Binding(branch, "O3", 1) for branch in ("A", "B")}
    ownership.owners["O3"] = OwnerView(1, OwnerState(("A", "B"), pending=True))
    ownership.composite.add("O3")
    note.sync_ownership(ownership)
    return ownership


def fact_line(voice, branch, number):
    line = Line(
        LineKind.STATUS,
        "fact " + branch,
        ("D3",),
        tells=("D3",),
        number=number,
        work_refs=frozenset((branch,)),
        work_tells=frozenset((branch,)),
    )
    voice.spoken.handed(line)
    voice.spoken.started(number)
    voice.spoken.played(voice.spoken.ended(number), line.text)
    return line


class BranchVoiceTests(unittest.TestCase):
    def test_finished_streaming_reply_uses_recorded_audio_before_response_end(self):
        first = "First sentence."
        for final, heard, outcome in (
            (first, first, Outcome.HEARD),
            (first + " More to come.", first, Outcome.CUT),
            ("Other sentence.", first, Outcome.CUT),
            (first, "", Outcome.NOT_HEARD),
        ):
            with self.subTest(final=final, outcome=outcome):
                v, _ = voice()
                number = v.response_started()
                v.speaking(first)
                line = v.spoken.lines[number]
                if heard:
                    v.spoken.started(number)
                    v.spoken.record_sentences(number, ((heard, True),))
                self.assertTrue(line.streaming)
                self.assertFalse(line.audio_complete)

                routing = TalkerCall(plan=Routing((), "", False), said=final)
                v.finished(routing, TalkerDecision("speak", final))

                self.assertFalse(line.streaming)
                self.assertEqual(line.heard, heard)
                self.assertEqual(line.audio_complete, outcome is Outcome.HEARD)
                if outcome is Outcome.HEARD:
                    self.assertEqual(v.heard_log.entries[-1].presentation, "complete")
                playback = v.spoken.cut(number)
                if playback is not None:
                    v.spoken.played(playback, heard)
                self.assertIs(line.outcome, outcome)

    def test_mixed_results_keep_their_own_writer_history_policy(self):
        ordinary = ReadyResult("D3", "answer-B", "B result", attribution=Attribution("B", "O3", 1))
        focused = ReadyResult("D3", "answer-A", "A result", attribution=Attribution("A", "O3", 1, focused=True))
        question = ReadyResult("D3", "question", "Which booking?", routing_question=True)
        outcome = ReadyResult("D3", "stop-result", "I stopped the requested work.", source_outcome=True)
        for first, second in (
            (focused, ordinary),
            (ordinary, focused),
            (question, ordinary),
            (ordinary, question),
            (question, focused),
            (focused, question),
            (outcome, ordinary),
        ):
            with self.subTest(first=first.item_id, second=second.item_id):
                v, _ = voice()
                v.instructions.append("Speak Spanish.")
                original = {"role": "user", "content": "Move the booking."}
                later = {"role": "user", "content": "Cancel the afternoon booking."}
                earlier_answer = {"role": "assistant", "content": "The old balance was thirty dollars."}
                history = [earlier_answer, original]
                v.context.set_messages(list(history))
                v.input_delivery[id(original)] = {"delegation_id": "D3"}
                for result in (first, second):
                    v.worknote.answered("D3", attribution=result.attribution, item_id=result.item_id)
                v.ready(first)
                v.talker = SimpleNamespace(response_format=None)
                v.call = initial = v._relay_call(v._take())
                v.talker = None
                v.ready(second)
                self.assertFalse(initial.cut)
                self.assertFalse(initial.plan.moved(v))
                v.call = None
                v.talker = SimpleNamespace(response_format=None)
                deferred = v._relay_call(v._take())
                for call, result in ((initial, first), (deferred, second)):
                    self.assertEqual([item.said for item in call.plan.batch], [result])
                    messages = call.request.messages(history)
                    self.assertEqual(earlier_answer in messages, result is not question)
                    self.assertIn(result.speak, messages[-1]["content"])
                    if result is outcome:
                        self.assertIn(v.prompts.source_outcome.strip(), messages[0]["content"])
                        self.assertNotIn(v.prompts.answer.strip(), messages[0]["content"])
                    if result is focused:
                        reference = {"role": "user", "content": v.prompts.result_label + "Earlier booking confirmed."}
                        v._register(reference, RESULT)
                        v.context.set_messages([*history, later, reference])
                        self.assertTrue(call.plan.moved(v))
                        updated, retained = v._prepare_relay(call.plan.batch)
                        current = updated.request.messages(retained)
                        self.assertEqual(current[1:4], [earlier_answer, original, later])
                        self.assertNotIn("Earlier booking confirmed.", json.dumps(current))
                        expected = f'Caller request: "request A"\n{result.speak}'
                        self.assertIn(expected, current[-1]["content"])
                        self.assertNotIn(later["content"], current[-1]["content"])
                        self.assertNotIn(ordinary.speak, current[-1]["content"])
                        v.context.set_messages(list(history))
                    if result is question:
                        self.assertIn("Speak Spanish.", messages[0]["content"])
                        self.assertIn(v.prompts.routing_question.strip(), messages[0]["content"])
                        self.assertIn(original["content"], messages[-2]["content"])
                        self.assertNotIn("request A and B together", messages[-1]["content"])
                        v.context.add_message(later)
                        self.assertTrue(call.plan.moved(v))
                        for retained in ([*history, later], [earlier_answer, later]):
                            v.context.set_messages(retained)
                            current = v._relay_call(call.plan.batch).request.messages(retained)
                            self.assertIn(later["content"], current[-2]["content"])
                            self.assertNotIn(earlier_answer, current)

    def test_writer_context_and_delivered_result_consume_only_named_branch(self):
        v, _ = voice()
        a, b = fact_line(v, "A", 1), fact_line(v, "B", 2)
        attr = Attribution("A", "O3", 1, focused=True)
        v.worknote.answered("D3", attribution=attr, item_id="answer-A")
        v.ready(ReadyResult("D3", "answer-A", "A result", attribution=attr))
        batch = v._take()
        content, _, note, _ = v._update(batch)
        self.assertEqual(content, 'Caller request: "request A"\nA result')
        self.assertIn("fact A", note)
        self.assertNotIn("fact B", note)
        self.assertNotIn("request A and B together", note)
        self.assertIn(v.prompts.writer_notes.pending.format(work="- request B — awaiting its own result"), note)
        contexts = {row["branch_ref"]: row["relationship"] for row in v.worknote.newer_requests((), ("A",))}
        self.assertEqual(contexts, {"A": "same_branch", "B": "other_open_source_relevance_unknown"})
        line = v.delivered(batch, "A result")
        self.assertEqual(line.work_refs, frozenset(("A",)))
        self.assertEqual(v.spoken.context_lines((), ("A",)), (a,))
        self.assertEqual(v.worknote.entries["D3"].ready, 1, "creating a candidate does not settle its result")
        self.assertEqual(v.hand(v.guard_presentation(line, batch)), "A result")
        self.assertEqual(v.spoken.context_lines((), ("A",)), (line,))
        self.assertEqual(line.heard, "")
        self.assertEqual(v.spoken.context_lines((), ("B",)), (b,))
        self.assertEqual((a.heard, b.heard), ("fact A", "fact B"))
        v._done(line.items)
        self.assertEqual(v.worknote.entries["D3"].ready, 0)
        protected = {"role": "user", "content": "Earlier delivery is uncertain."}
        old = {"role": "user", "content": "old " * 1_450}
        kept = {"role": "user", "content": "Keep any history that fits."}
        latest = {"role": "user", "content": "Skip the lookup."}
        v.context.set_messages([protected, old, kept, latest])
        v.decided.update((id(turn), turn) for turn in v.context.get_messages())
        v.input_delivery[id(protected)] = {"state": "unknown"}
        v.talker = SimpleNamespace(response_format=None)
        v.spoken.handed(Line(LineKind.STATUS, "Unplayed wording", ("D3",), work_refs=frozenset(("A",))))
        history = v._read(exclude=v._writer_exclusions(batch))
        full = v._relay_call(batch, history).request.messages(history)
        limit = sum(map(message_tokens, full)) - 1
        v.config = CONFIG.model_copy(update={"memory": MemoryConfig(context_tokens=limit, compact_at=1.0)})
        self.assertTrue(v.bound())
        self.assertIn(old, v.context.get_messages())
        relay, history = v._prepare_relay(batch)
        wire = relay.request.messages(history)
        self.assertEqual(v.context.get_messages(), [protected, kept, latest])
        self.assertEqual(wire[1:4], [protected, kept, latest])
        self.assertIn("A result", wire[-1]["content"])
        self.assertIn("An earlier update is queued.", wire[-2]["content"])
        compact = v._relay_call(batch).request.messages(history)
        limit = sum(map(message_tokens, compact))
        v.config = CONFIG.model_copy(update={"memory": MemoryConfig(context_tokens=limit)})
        relay, history = v._prepare_relay(batch)
        self.assertEqual(relay.request.messages(history), compact)

    def test_writer_keeps_played_words_and_recovers_a_blended_reply_as_one(self):
        v, _ = voice()
        v.ready(
            ReadyResult("D3", "result-A", "7 is available.\n\nShall I book it?", attribution=Attribution("A", "O3", 1))
        )
        v.ready(ReadyResult("D3", "result-B", "The movie was stopped.", attribution=Attribution("B", "O3", 1)))
        batch = v._take()
        content, _, _, _ = v._update(batch)
        self.assertEqual(
            content,
            'Caller request: "request A"\n7 is available.\n\nShall I book it?\n\n'
            'Caller request: "request B"\nThe movie was stopped.',
        )
        prefix = "Seven is available."
        words = f"{prefix} Shall I book it?"
        for item in batch:
            v.worknote.answered("D3", attribution=item.said.attribution, item_id=item.said.item_id)
        line = v._relay_call(batch).plan.delivered(v, TalkerDecision("speak", words))
        self.assertEqual(v.hand(line), words)
        v.spoken.started(line.number)
        v.spoken.played(v.spoken.cut(line.number), prefix)
        self.assertEqual(v.worknote.entries["D3"].ready, 2)
        pending = v._take()
        self.assertEqual(pending, batch)
        [presented] = v.spoken.context_lines((), ("A", "B"))
        presentation = v.spoken.presentation(presented)
        self.assertEqual(presentation["results"], [])
        self.assertEqual(presentation["recorded_sentence_prefix"], prefix)
        self.assertFalse(presentation["complete_conveyance"])
        transcript, _ = v.heard_log.delegation_input()
        spoken = transcript[0]["content"][0]["text"].splitlines()[-1]
        receipt = json.loads(spoken.partition(": ")[2])
        for field in ("results", "recorded_sentence_prefix", "complete_conveyance"):
            self.assertEqual(receipt[field], presentation[field], field)

        first_request = {"role": "user", "content": "request A"}
        second_request = {"role": "user", "content": "request B"}
        v._register(first_request, CALLER)
        v._register(second_request, CALLER)
        history = [first_request, second_request]
        retry = v._relay_call(pending, history)
        unfinished = retry.request.messages(history)[-1]["content"]
        self.assertIn("Shall I book it?", unfinished)
        self.assertNotIn("The movie was stopped.", unfinished)
        self.assertNotIn("Earlier caller request", unfinished)
        resumed = "Shall I book the seven o'clock slot?"
        new = retry.plan.delivered(v, TalkerDecision("speak", resumed))
        self.assertEqual(v.hand(new), resumed)
        v.spoken.started(new.number)
        v.spoken.played(v.spoken.ended(new.number), resumed)
        self.assertEqual(v.spoken.presentation(new)["results"], [])
        self.assertEqual(v.worknote.entries["D3"].ready, 0)

    def test_an_unheard_writer_draft_keeps_the_original_result_ready(self):
        v, _ = voice()
        facts = "It arrives Friday from Cedar Parcel. Tracking number ABC123."
        apology = "I am sorry. I will stop now."
        v.ready(ReadyResult("D3", "delivery", facts))
        batch = v._take()
        self.assertIn(facts, v._relay_call(batch).request.tail)

        line = v.delivered(batch, apology)
        v.hand(line)
        v.spoken.started(line.number)
        v.spoken.played(v.spoken.cut(line.number), "")

        retry = v._relay_call(v._take(), [{"role": "user", "content": "Please continue."}])
        self.assertEqual(retry.plan.batch, tuple(batch))
        self.assertIn(facts, retry.request.tail)
        self.assertNotIn(apology, retry.request.unfinished)

    def test_recovers_partly_played_wording_when_the_new_blend_was_unheard(self):
        v, _ = voice()
        original = "The train leaves at nine."
        v.ready(ReadyResult("D3", "train", original, attribution=Attribution("A", "O3", 1)))
        first = v.delivered(v._take(), f"{original} The observation car is open.")
        v.hand(first)
        v.spoken.started(first.number)
        v.spoken.played(v.spoken.cut(first.number), original)

        v.ready(ReadyResult("D3", "hotel", "The hotel opens at three.", attribution=Attribution("B", "O3", 1)))
        wording = "The observation car is open, and the hotel starts taking arrivals at three."
        v.responses += 1
        blended = v.delivered(v._take(), wording)
        v.hand(blended)
        v.spoken.started(blended.number)
        v.spoken.played(v.spoken.cut(blended.number), "")

        ready, unfinished, _, _ = v._update(v._take())
        self.assertIn("The hotel opens at three.", ready)
        self.assertEqual(unfinished, "The observation car is open.")
        self.assertNotIn(original, unfinished)

    def test_cut_replay_is_separate_from_an_unplayed_sibling(self):
        v, _ = voice()
        for task, text in (("A", "The train leaves at nine."), ("B", "The hotel opens at three.")):
            attr = Attribution(task, "O3", 1)
            v.worknote.answered("D3", attribution=attr, item_id=task)
            v.ready(ReadyResult("D3", task, text, attribution=attr))
        batch = v._take()
        line = v.delivered(batch[:1], "The train leaves at nine. Tickets go on sale at eight.")
        v.hand(line)
        v.spoken.started(line.number)
        prefix = "The train leaves at nine."
        v.spoken.played(v.spoken.cut(line.number), prefix)
        v.owe_again(batch[1:])

        retry = v._relay_call(v._take())
        unfinished, ready = [message["content"] for message in retry.request.messages(())[-2:]]
        self.assertIn(
            v.prompts.writer_notes.unfinished.format(text="Tickets go on sale at eight."),
            unfinished,
        )
        self.assertIn('Request for this update: "request A"', retry.request.background)
        self.assertNotIn("request A", unfinished)
        self.assertIn("The hotel opens at three.", ready)
        self.assertNotIn(prefix, unfinished)
        self.assertNotIn("The hotel opens at three.", unfinished)
        self.assertNotIn("Tickets go on sale at eight.", ready)
        combined = retry.plan.delivered(
            v, TalkerDecision("speak", "Tickets go on sale at eight, and the hotel opens at three.")
        )
        self.assertEqual(v.hand(combined), "Tickets go on sale at eight, and the hotel opens at three.")

    def test_routing_question_keeps_later_turns_after_its_request_is_trimmed(self):
        for source_visible, source_sequence in ((True, True), (False, True), (False, False)):
            with self.subTest(source_visible=source_visible, source_sequence=source_sequence):
                v, _ = voice()
                earlier, original, cancel, thanks = (
                    {"role": "user", "content": text}
                    for text in ("Tell me the time.", "Move my booking.", "Cancel that request.", "Thanks.")
                )
                for message in (earlier, original, cancel, thanks):
                    v._register(message, CALLER)
                    v.noted[id(message)] = (message, v.heard_log.caller(message["content"]))
                v.worknote.confirm(v.worknote.reserve(original["content"]), "D4")
                if source_sequence:
                    v.worknote.remember_request_turns("D4", ((v.noted[id(original)][1], original["content"]),))
                v.input_delivery[id(original)] = {"state": "accepted", "delegation_id": "D4"}
                history = [earlier, original, cancel, thanks] if source_visible else [earlier, cancel, thanks]
                v.context.set_messages(history)
                v.ready(ReadyResult("D4", "question", "Which booking?", routing_question=True))

                request = v._relay_call(v._take(), history).request
                self.assertFalse(request.include_history)
                self.assertIn('Request for this update: "Move my booking."', request.background)
                label = "Later caller turn" if source_sequence else "Retained caller turn"
                self.assertIn(f'{label}: "Cancel that request."', request.background)
                self.assertIn(f'{label}: "Thanks."', request.background)
                self.assertEqual("Tell me the time." in request.background, not source_sequence)
                self.assertNotIn('Later caller turn: "Tell me the time."', request.background)

    def test_writer_restores_only_missing_turns_of_the_same_accepted_request(self):
        v, ownership = voice()
        caller = [
            {"role": "user", "content": "I am in France."},
            {"role": "user", "content": "Yes."},
            {"role": "user", "content": "Yes."},
        ]
        for message in caller:
            v._register(message, CALLER)
            sequence = v.heard_log.caller(message["content"])
            v.noted[id(message)] = (message, sequence)
            v.input_delivery[id(message)] = {"state": "accepted", "delegation_id": "D1"}
        v.worknote.confirm(v.worknote.reserve(" ".join(message["content"] for message in caller)), "D1")
        v.worknote.remember_request_turns(
            "D1", tuple((v.noted[id(message)][1], message["content"]) for message in caller)
        )
        v.worknote.confirm(v.worknote.reserve("An older unrelated request."), "D0")
        v.worknote.ended("D0")
        ownership.request_sources["A"] = frozenset(("D1",))
        v.worknote.sync_ownership(ownership)
        attribution = Attribution("A", "O3", 1)
        v.worknote.answered("D3", attribution=attribution, item_id="roaming")
        v.ready(ReadyResult("D3", "roaming", "Check your roaming settings.", attribution=attribution))
        batch = v._take()

        for history in (caller, caller[2:]):
            with self.subTest(remaining=len(history)):
                v.context.set_messages(history)
                call = v._relay_call(batch, history)
                messages = call.request.messages(history)
                self.assertEqual(messages[1 : len(history) + 1], history)
                text = "\n".join(message["content"] for message in messages[1:])
                self.assertEqual(text.count("I am in France."), 1)
                self.assertEqual(text.count("Yes."), 2)
                self.assertNotIn("An older unrelated request.", text)
                self.assertIn("Check your roaming settings.", text)

    def test_incomplete_raw_fallback_records_only_the_missing_result(self):
        v, _ = voice()
        request = {"role": "user", "content": "Check the train and the hotel."}
        v.context.set_messages([request])
        v._register(request, CALLER)
        v.input_delivery[id(request)] = {"delegation_id": "D3", "instruction_revision": 0}
        for branch, words in (("A", "The train leaves at nine."), ("B", "The hotel opens at three.")):
            attribution = Attribution(branch, "O3", 1)
            v.worknote.answered("D3", attribution=attribution, item_id=branch)
            v.ready(ReadyResult("D3", branch, words, attribution=attribution))
        batch = v._take()
        words = tuple(item.said.speak for item in batch)
        line = v.relay_fallback(batch)
        v.hand(line)
        v.spoken.started(line.number)
        playback = v.spoken.ended(line.number, outcome=Outcome.SYNTHESIS_FAILED)
        v.spoken.played(replace(playback, sentences=((words[0], False), (words[1], True))), words[1])

        self.assertFalse(v.worknote.pending_publications())
        self.assertEqual(line.confirmed_items, {batch[1]})
        [spoken, unspoken] = [entry for entry in v.heard_log.entries if entry.presentation]
        self.assertEqual((spoken.presentation, spoken.heard_prefix), ("partial", words[1]))
        self.assertEqual(unspoken.presentation, "not_conveyed")
        self.assertEqual([item["item_id"] for item in unspoken.results], ["A"])

    def test_fallback_preserves_each_result_boundary_after_an_interruption(self):
        for inside_second_result in (False, True):
            with self.subTest(inside_second_result=inside_second_result):
                v, ownership = voice()
                request = {"role": "user", "content": "Check the train and the hotel."}
                v.context.set_messages([request])
                v._register(request, CALLER)
                v.input_delivery[id(request)] = {"delegation_id": "D3", "instruction_revision": 0}
                train_sentences = ("The train leaves at nine.", "Tickets go on sale at eight.")
                train = " ".join(train_sentences)
                hotel_first = "The hotel opens at three."
                hotel_end = "The restaurant closes at ten."
                hotel = f"{hotel_first} {hotel_end}" if inside_second_result else hotel_first
                table = "The table is available at seven."
                results = (("A", train), ("B", hotel), ("C", table))
                ownership.bindings["C"] = Binding("C", "O3", 1)
                ownership.owners["O3"] = OwnerView(1, OwnerState(("A", "B", "C"), pending=True))
                v.worknote.sync_ownership(ownership)
                for branch, words in results:
                    attribution = Attribution(branch, "O3", 1)
                    v.worknote.answered("D3", attribution=attribution, item_id=branch)
                    v.ready(ReadyResult("D3", branch, words, attribution=attribution))
                batch = v._take()
                line = v.relay_fallback(batch)
                self.assertEqual(v.hand(line), f"{train}\n{hotel}\n{table}")
                v.spoken.started(line.number)
                playback = v.spoken.cut(line.number)
                sentences = (*train_sentences, "\n" + hotel_first)
                heard = concatenate_aggregated_text([TextPartForConcatenation(text, False) for text in sentences])
                self.assertFalse(line.text.startswith(heard))
                v.spoken.played(replace(playback, sentences=tuple((text, True) for text in sentences)), heard)

                remaining = v._take()
                if inside_second_result:
                    self.assertEqual(remaining, batch[1:])
                    for heard in ("", hotel_end):
                        v.responses += 1
                        resumed = v.relay_fallback(remaining)
                        self.assertEqual(v.hand(resumed), f"{hotel_end}\n{table}")
                        v.spoken.started(resumed.number)
                        v.spoken.played(v.spoken.cut(resumed.number), heard)
                        remaining = v._take()
                self.assertEqual(v.worknote.pending_publications(), {("D3", "C")})
                self.assertEqual(remaining, [batch[2]])

    def test_interrupted_answer_waits_for_a_newer_delegated_result(self):
        for focused, individual_playback, mixed, identical in (
            (False, False, False, False),
            (True, False, False, False),
            (False, True, False, False),
            (False, True, True, False),
            (False, True, False, True),
        ):
            with self.subTest(focused=focused, individual=individual_playback, mixed=mixed, identical=identical):
                v, ownership = voice()
                v.reader.ownership = ownership
                original = Attribution("A", "O3", 1)
                v.worknote.answered("D3", attribution=original, item_id="original")
                v.ready(ReadyResult("D3", "original", "The train leaves at nine.", attribution=original))
                if mixed:
                    sibling = Attribution("B", "O3", 1)
                    v.ready(ReadyResult("D3", "other", "Museum admission is free.", attribution=sibling))
                original_batch = v._take()
                earlier = original_batch[0]
                line = v.delivered(original_batch, " ".join(item.said.speak for item in original_batch))
                v.hand(line)
                v.spoken.started(line.number)
                v.spoken.played(v.spoken.cut(line.number), earlier.said.speak if mixed else "")

                question = (
                    "When does the hotel open? Also find dinner prices." if focused else "When does the hotel open?"
                )
                caller = {"role": "user", "content": question}
                v._register(caller, CALLER)
                v.context.add_message(caller)
                v.decided[id(caller)] = caller
                v.input_delivery[id(caller)] = {"state": "accepted", "delegation_id": "D4"}
                v.worknote.confirm(v.worknote.reserve(question), "D4")
                attribution = None
                if focused or individual_playback:
                    attribution = Attribution(
                        "C", "O4", 1, focused=focused, task_ref="hotel", individual_playback=individual_playback
                    )
                    ownership.transports["O4"] = "D4"
                    ownership.bindings.update({ref: Binding(ref, "O4", 1) for ref in ("C", "D")})
                    if individual_playback:
                        ownership.bindings["C"] = replace(ownership.bindings["C"], predecessors=("A",))
                    ownership.request_sources.update({ref: frozenset(("D4",)) for ref in ("C", "D")})
                    ownership.owners["O4"] = OwnerView(
                        1,
                        OwnerState(("C", "D"), pending=True),
                        tasks=(
                            TaskFact("hotel", "C", "Find hotel hours", "running"),
                            TaskFact("dinner", "D", "Find dinner prices", "running"),
                        ),
                        task_bindings=frozenset((("C", 1), ("D", 1))),
                    )
                    v.worknote.sync_ownership(ownership)
                    if individual_playback:
                        v.work_binding("C", "D4", predecessors=("A",))
                self.assertFalse(v._due())
                self.assertEqual(v._take(), [])

                fresh = earlier.said.speak if identical else "The hotel opens at three."
                v.worknote.answered("D4", attribution=attribution, item_id="new")
                v.ready(ReadyResult("D4", "new", fresh, attribution=attribution))
                if individual_playback:
                    sibling = Attribution("D", "O4", 1)
                    v.ready(ReadyResult("D4", "dinner", "Dinner is $35.", attribution=sibling))
                    v.ready(ReadyResult("D4", "dessert", "Dessert is included.", attribution=sibling))
                if individual_playback or focused:
                    self.assertTrue(v._due())
                    batch = v._take()
                    self.assertEqual([item.said.item_id for item in batch], ["new"])
                    self.assertIn(earlier, v.owed)
                    if individual_playback:
                        v.talker = SimpleNamespace(response_format=None)
                        reply = v._relay_call(batch, [caller])
                        unfinished, ready = [message["content"] for message in reply.request.messages([caller])[-2:]]
                        if mixed:
                            self.assertIn("Museum admission is free.", unfinished)
                            self.assertNotIn("The train leaves at nine.", unfinished)
                        else:
                            self.assertIn("The train leaves at nine.", unfinished)
                        self.assertIn(fresh, ready)
                        self.assertFalse(reply.plan.moved(v))
                        spoken = reply.plan.delivered(v, TalkerDecision("speak", fresh))
                        self.assertEqual([row["item_id"] for row in v.spoken.presentation(spoken)["results"]], ["new"])
                        v.talker = None
                        view = ownership.owners["O4"]
                        ownership.owners["O4"] = replace(
                            view,
                            revision=2,
                            state=replace(view.state, settled=("C",)),
                        )
                        v.responses += 1
                        v.hand(spoken)
                        v.spoken.started(spoken.number)
                        v.spoken.played(v.spoken.ended(spoken.number), spoken.text)
                        self.assertIn(earlier, v.owed)
                        ready_items = [item.said.item_id for item in v._ready_batch()]
                        self.assertEqual(
                            ready_items,
                            ["original", "other", "dinner", "dessert"]
                            if mixed
                            else [
                                "dinner",
                                "dessert",
                            ],
                        )
                else:
                    v.talker = SimpleNamespace(response_format=None)
                    retry = v._relay_call(v._take(), [caller])
                    self.assertFalse(retry.request.unfinished)
                    self.assertIn("The train leaves at nine.", retry.request.tail)
                    self.assertIn("The hotel opens at three.", retry.request.tail)

    def test_trusted_receipt_only_replaces_its_linked_cart_wording_when_terminal(self):
        for interrupted, continuing in product((False, True), repeat=2):
            with self.subTest(interrupted=interrupted, continuing=continuing):
                v, ownership = voice()
                v.reader.ownership = ownership
                old = ReadyResult(
                    "D3",
                    "cart",
                    "There are two espressos. Would you like to order?",
                    attribution=Attribution("A", "O3", 1),
                )
                v.worknote.answered(old.delegation_id, attribution=old.attribution, item_id=old.item_id)
                v.ready(old)
                if interrupted:
                    line = v.delivered(v._take(), old.speak)
                    v.hand(line)
                    v.spoken.started(line.number)
                    v.spoken.played(v.spoken.cut(line.number), "There are two espressos.")

                v.worknote.confirm(v.worknote.reserve("Place my order."), "D4")
                ownership.transports["O4"] = "D4"
                ownership.bindings["C"] = Binding("C", "O4", 0, predecessors=("A",), predecessor_items=("cart",))
                state = OwnerState(("C",), pending=True) if continuing else OwnerState(("C",), settled=("C",))
                ownership.owners["O4"] = OwnerView(0, state)
                ownership.request_sources["C"] = frozenset(("D4",))
                v.worknote.sync_ownership(ownership)
                v.work_binding("C", "D4", predecessors=("A",), predecessor_items=("cart",))
                receipt = ReadyResult(
                    "D4",
                    "receipt",
                    "Your pickup order has been placed.",
                    attribution=Attribution(
                        "C", "O4", 0, individual_playback=continuing, verbatim=True, committed=True
                    ),
                )
                independent = ReadyResult(
                    "D3", "menu", "Blueberry muffins are available.", attribution=Attribution("B", "O3", 1)
                )
                for result in (receipt, independent):
                    v.worknote.answered(result.delegation_id, attribution=result.attribution, item_id=result.item_id)
                    v.ready(result)

                batch = v._take()
                self.assertEqual([item.said for item in batch], [receipt])
                line = v.delivered(batch, "")
                self.assertEqual(v.hand(line), receipt.speak)
                v.spoken.started(line.number)
                v.spoken.played(v.spoken.ended(line.number), receipt.speak)
                self.assertEqual(("D3", "cart") in v.worknote.pending_publications(), continuing)
                if continuing:
                    self.assertFalse(v._interrupted_until_caller)
                    ownership.owners["O4"] = OwnerView(1, OwnerState(("C",), settled=("C",)))
                    self.assertEqual([item.said for item in v._take()], [old, independent])
                else:
                    self.assertEqual([item.said for item in v._take()], [independent])
                    self.assertEqual(v._take(), [])

    def test_committed_receipt_survives_handover_and_pending_unrelated_work(self):
        for older_pending in (False, True):
            with self.subTest(older_pending=older_pending):
                v, ownership = voice()
                v.reader.ownership = ownership
                older = ReadyResult("D3", "menu", "Muffins are available.", attribution=Attribution("B", "O3", 1))
                attribution = Attribution("A", "O3", 1, verbatim=True)
                stale = ReadyResult("D3", "proposal", "Should I place your order?", attribution=attribution)
                receipt = ReadyResult(
                    "D3",
                    "receipt",
                    "Your pickup order has been placed.",
                    attribution=replace(attribution, committed=True),
                )
                if older_pending:
                    v.worknote.answered(older.delegation_id, attribution=older.attribution, item_id=older.item_id)
                    v.ready(older)
                    line = v.delivered(v._take(), older.speak)
                    v.hand(line)
                    v.spoken.started(line.number)
                    v.spoken.played(v.spoken.cut(line.number), "Muffins")
                for result in (stale, receipt):
                    v.worknote.answered(result.delegation_id, attribution=result.attribution, item_id=result.item_id)
                    v.ready(result)

                v.worknote.confirm(v.worknote.reserve("Check that order."), "D4")
                ownership.transports["O4"] = "D4"
                ownership.bindings["A"] = Binding("A", "O4", 2)
                ownership.owners["O4"] = OwnerView(2, OwnerState(("A",), pending=True))
                ownership.request_sources["A"] = frozenset(("D3", "D4"))
                v.worknote.sync_ownership(ownership)
                v.work_binding("A", "D4")

                latest = {"role": "user", "content": "Check the closing time."}
                v.worknote.confirm(v.worknote.reserve(latest["content"]), "D5")
                v.worknote.running("D5")
                v._register(latest, CALLER)
                v.context.set_messages([latest])
                v.input_delivery[id(latest)] = {"state": "accepted", "delegation_id": "D5"}

                batch = v._take()
                self.assertEqual([item.said for item in batch], [receipt])
                line = v.delivered(batch, "")
                self.assertEqual(v.hand(line), receipt.speak)
                v.spoken.started(line.number)
                v.spoken.played(v.spoken.ended(line.number), receipt.speak)
                self.assertNotIn(("D3", "receipt"), v.worknote.pending_publications())
                self.assertEqual(v._ready_batch(), ())

    def test_accepted_continuation_holds_its_earlier_unplayed_section(self):
        for link, mixed in (
            ({"predecessors": ("A",)}, False),
            ({"predecessor_items": ("departure",)}, False),
            ({}, False),
            ({"predecessors": ("A",)}, True),
        ):
            with self.subTest(link=link, mixed=mixed):
                v, ownership = voice()
                v.reader.ownership = ownership
                departure = ReadyResult(
                    "D3", "departure", "The train leaves at nine.", attribution=Attribution("A", "O3", 1)
                )
                hotel_branch = "A" if "predecessor_items" in link else "B"
                hotel = ReadyResult(
                    "D3", "hotel", "The hotel opens at three.", attribution=Attribution(hotel_branch, "O3", 1)
                )
                for result in (departure, hotel):
                    v.worknote.answered("D3", attribution=result.attribution, item_id=result.item_id)
                v.ready(departure)
                prefix = "There is one departure."
                suffix = "It leaves at nine, local time."
                if mixed:
                    v.commentary("All times are local.", "D3")
                else:
                    v.ready(hotel)
                batch = v._take()
                draft = v._relay_call(batch).plan
                words = f"{prefix} {suffix}" if mixed else "Train and hotel information."
                line = draft.delivered(v, TalkerDecision("speak", words))
                if mixed:
                    self.assertEqual(v.hand(line), words)
                    v.spoken.started(line.number)
                    v.spoken.played(v.spoken.cut(line.number), prefix)
                    v.ready(hotel)

                caller = {"role": "user", "content": "Actually, check the later train."}
                v._register(caller, CALLER)
                v.context.add_message(caller)
                v.decided[id(caller)] = caller
                v.input_delivery[id(caller)] = {"state": "accepted", "delegation_id": "D4"}
                v.worknote.confirm(v.worknote.reserve(caller["content"]), "D4")
                ownership.transports["O4"] = "D4"
                branch, revision = ("C", 0) if link else ("A", 2)
                ownership.bindings[branch] = Binding(branch, "O4", revision, **link)
                ownership.owners["O4"] = OwnerView(0, OwnerState((branch,), pending=True))
                self.assertFalse(v._held_for_updates(batch))
                ownership.request_sources[branch] = frozenset(("D4",))
                v.worknote.sync_ownership(ownership)

                later = {"role": "user", "content": "Thanks."}
                v._register(later, CALLER)
                v.context.add_message(later)
                original_config = v.config
                v.config = original_config.model_copy(update={"memory": MemoryConfig(context_tokens=20)})
                v.bound()
                v.config = original_config
                self.assertEqual(v.context.get_messages(), [later])
                self.assertNotIn(id(caller), v.input_delivery)

                self.assertTrue(draft.moved(v))
                if not mixed:
                    self.assertEqual(v.hand(line), "")
                self.assertEqual([item.said.item_id for item in v._take()], ["hotel"])
                self.assertEqual(v._take(), [])
                waiting = list(v.owed)
                self.assertEqual(waiting, batch if mixed else batch[:1])
                v.owed.clear()
                self.assertIsNone(v.relay_fallback(waiting))
                self.assertEqual(list(v.owed), waiting)
                self.assertIn(("D3", "departure"), v.worknote.pending_publications())
                ownership.owners["O4"] = OwnerView(1, OwnerState((branch,), settled=(branch,), failed=(branch,)))
                released = v._take()
                self.assertEqual(released, waiting)
                if mixed:
                    self.assertEqual(
                        v._relay_call(released).request.unfinished,
                        v.prompts.writer_notes.unfinished.format(text=suffix),
                    )

    def test_writer_takes_only_the_results_that_fit(self):
        v, _ = voice()
        caller = {"role": "user", "content": "Check the train and hotel."}
        v._register(caller, CALLER)
        v.context.set_messages([caller])
        for item in ("train", "hotel"):
            v.ready(ReadyResult("D3", item, "The route details and available times. " * 25))
        batch = v._ready_batch()
        relay = v._relay_call(batch[:1], [caller])
        limit = sum(map(message_tokens, relay.request.messages([caller])))
        v.config = CONFIG.model_copy(update={"memory": MemoryConfig(context_tokens=limit)})
        self.assertEqual(v._take(), list(batch[:1]))
        self.assertEqual(list(v.owed), list(batch[1:]))
        self.assertEqual(v.context.get_messages(), [caller])

    def test_writer_preserves_the_position_of_an_answer_that_passed_held_speech(self):
        v, _ = voice()
        v.ready(ReadyResult("D3", "original", "The train leaves at nine."))
        batch = v._take()
        line = v.delivered(batch, "The train leaves at nine.")
        v.hand(line)
        v.spoken.started(line.number)
        v.spoken.played(v.spoken.cut(line.number), "")

        caller = {"role": "user", "content": "When does the hotel open?"}
        v._register(caller, CALLER)
        v.context.add_message(caller)
        v.decided[id(caller)] = caller
        v.input_delivery[id(caller)] = {"state": "accepted", "delegation_id": "D4"}
        v.worknote.confirm(v.worknote.reserve(caller["content"]), "D4")
        v.ready(ReadyResult("D3", "held", "Would you like a seat assignment?"))
        held = v.owed[-1]
        v._interrupted_until_caller[held] = Line(LineKind.RESULT, "Would you approve the change?")
        v.ready(ReadyResult("D5", "fresh", "Museum admission is free."))

        call = asyncio.run(v.next_call(v.context))
        self.assertEqual([item.said.item_id for item in call.plan.batch], ["fresh"])
        self.assertFalse(call.cut)

        v.worknote.ended("D4")
        self.assertTrue(call.plan.moved(v))
        v.ready(ReadyResult("D5", "later", "The museum opens at noon."))
        self.assertTrue(call.cut)
        v.owed.remove(held)
        v.dropped(call)
        self.assertEqual([item.said.item_id for item in v.owed], ["original", "fresh", "later"])

    def test_latest_request_outcome_replaces_an_older_draft_before_playback(self):
        v, _ = voice()
        v.ready(ReadyResult("D3", "original", "The train leaves at nine."))
        interrupted = v.delivered(v._take(), "The train leaves at nine.")
        v.hand(interrupted)
        v.spoken.started(interrupted.number)
        v.spoken.played(v.spoken.cut(interrupted.number), "")

        caller = {"role": "user", "content": "Cancel the train search."}
        v._register(caller, CALLER)
        v.context.add_message(caller)
        v.decided[id(caller)] = caller
        v.input_delivery[id(caller)] = {"state": "accepted", "delegation_id": "D4"}
        v.worknote.confirm(v.worknote.reserve(caller["content"]), "D4")
        outcome = ReadyResult("D4", "stop-train", "I stopped checking trains.", source_outcome=True)
        v.worknote.answered("D4", item_id=outcome.item_id)
        v.worknote.ended("D4")
        v.ready(ReadyResult("D5", "museum", "Museum admission is free."))

        earlier = asyncio.run(v.next_call(v.context))
        self.assertEqual([item.said.item_id for item in earlier.plan.batch], ["original", "museum"])
        line = earlier.plan.delivered(v, TalkerDecision("speak", "The train leaves at nine. Museum admission is free."))
        v.ready(outcome)

        self.assertTrue(earlier.plan.moved(v))
        self.assertEqual(v.hand(line), "")
        v.call = None
        self.assertEqual([item.said for item in v._take()], [outcome])
        self.assertEqual([item.said.item_id for item in v.owed], ["original", "museum"])

    def test_shorter_recovery_does_not_free_room_for_more_owed_results(self):
        v, _ = voice()
        for item in ("train", "hotel"):
            v.ready(ReadyResult("D3", item, "The route details and available times. " * 50))
        original = v._take()
        original_tokens = sum(map(message_tokens, v._relay_call(original).request.messages(())))
        prefix = "The train leaves at nine."
        line = v.delivered(original, f"{prefix} The hotel opens at three.")
        v.hand(line)
        v.spoken.started(line.number)
        v.spoken.played(v.spoken.cut(line.number), prefix)

        v.ready(ReadyResult("D3", "dinner", "The menu and the table availability. " * 50))
        batch = v._ready_batch()
        self.assertEqual(len(batch), 3)
        self.assertEqual(v._fit_batch(batch), batch)
        history = v._read(exclude=v._writer_exclusions(batch))
        self.assertLess(
            sum(map(message_tokens, v._relay_call(batch, history).request.messages(history))), original_tokens
        )
        v.config = CONFIG.model_copy(update={"memory": MemoryConfig(context_tokens=original_tokens + 100)})
        self.assertEqual(v._take(), original)
        self.assertEqual([item.said.item_id for item in v._take()], ["dinner"])

    def test_writer_presents_continuation_results_without_losing_their_publication_ids(self):
        older = "Your appointment starts at nine. Bring your ID."
        for link, accepted, repeated in (
            ({"predecessors": ("A",)}, True, False),
            ({"predecessor_items": ("appointment",)}, True, False),
            ({"predecessors": ("A",)}, False, False),
            ({}, True, False),
            ({"predecessors": ("A",)}, True, True),
        ):
            with self.subTest(link=link, accepted=accepted, repeated=repeated):
                current = older if repeated else "Your appointment now starts at noon."
                independent = older if repeated else "The hotel opens at three."
                v, ownership = voice()
                v.reader.ownership = ownership
                caller = {"role": "user", "content": "Actually, check the later appointment."}
                v._register(caller, CALLER)
                v.context.add_message(caller)
                if accepted:
                    v.worknote.confirm(v.worknote.reserve(caller["content"]), "D4")
                v.input_delivery[id(caller)] = {"state": "accepted" if accepted else "attempted", "delegation_id": "D4"}
                ownership.transports["O4"] = "D4"
                ownership.bindings["C"] = Binding("C", "O4", 0, **link)
                ownership.owners["O4"] = OwnerView(0, OwnerState(("C",), settled=("C",)))
                ownership.request_sources["C"] = frozenset(("D4",))
                v.worknote.sync_ownership(ownership)
                for result in (
                    ReadyResult("D3", "appointment", older, attribution=Attribution("A", "O3", 1)),
                    ReadyResult("D3", "hotel", independent, attribution=Attribution("B", "O3", 1)),
                    ReadyResult("D4", "updated", current, attribution=Attribution("C", "O4", 0)),
                ):
                    v.worknote.answered(result.delegation_id, attribution=result.attribution, item_id=result.item_id)
                    v.ready(result)

                call = v._relay_call(v._take(), [caller])
                self.assertIn(current, call.request.tail)
                self.assertIn(independent, call.request.tail)
                earlier = bool(link) and accepted and not repeated
                self.assertEqual(older in call.request.background, earlier)
                self.assertEqual(older in call.request.tail, not earlier)
                if repeated:
                    self.assertEqual(call.request.tail.count(older), 2)
                self.assertFalse(call.request.unfinished)
                spoken = current if repeated else f"{current} Bring your ID. {independent}"
                line = call.plan.delivered(v, TalkerDecision("speak", spoken))
                self.assertEqual([item.said.item_id for item in line.items], ["appointment", "hotel", "updated"])

    def test_writer_budget_keeps_a_correction_with_its_earlier_answer(self):
        earlier = "Your appointment starts at nine."
        correction = "Your appointment now starts at noon." + " Bring your appointment confirmation." * 30
        independent = "The hotel opens at three."
        for compact_history, cut_after in product((True, False), (None, "A", "B")):
            with self.subTest(compact_history=compact_history, cut_after=cut_after):
                v, ownership = voice()
                v.reader.ownership = ownership
                caller = {"role": "user", "content": "Check my appointment time and the hotel hours."}
                history = [caller]
                if compact_history:
                    history.insert(0, {"role": "user", "content": "Earlier travel details. " * 30})
                v.context.set_messages(history)
                v.decided.update((id(turn), turn) for turn in history)
                v.input_delivery[id(caller)] = {
                    "state": "accepted",
                    "delegation_id": "D3",
                    "instruction_revision": 0,
                }
                ownership.bindings["C"] = Binding("C", "O3", 1, predecessors=("A",))
                ownership.owners["O3"] = OwnerView(1, OwnerState(("A", "B", "C"), settled=("A", "B", "C")))
                ownership.request_sources["C"] = frozenset(("D3",))
                v.worknote.sync_ownership(ownership)
                for branch, words in (("A", earlier), ("B", independent), ("C", correction)):
                    attribution = Attribution(branch, "O3", 1)
                    v.worknote.answered("D3", attribution=attribution, item_id=branch)
                    v.ready(ReadyResult("D3", branch, words, attribution=attribution))
                    if branch == cut_after:
                        original = v._take()
                        played = "I found the appointment."
                        wording = " ".join((played, *(item.said.speak for item in original)))
                        number = v.response_started()
                        v.hand(v.delivered(original, wording))
                        v.spoken.started(number)
                        notes = ((played, True),)
                        v.spoken.record_sentences(number, notes)
                        playback = v.spoken.cut(number)
                        v.spoken.played(replace(playback, sentences=notes), played)

                batch = v._ready_batch()
                self.assertTrue(all(v._raw_current(item) for item in batch))
                request = v._relay_call(batch, history).request
                limit = sum(map(message_tokens, request.messages(history))) - 1
                v.config = CONFIG.model_copy(update={"memory": MemoryConfig(context_tokens=limit, compact_at=1.0)})

                call = asyncio.run(v.next_call(v.context))
                self.assertFalse(v.owed)
                if compact_history:
                    self.assertEqual(call.plan.batch, batch)
                    self.assertEqual(v.context.get_messages(), [caller])
                    self.assertIn(earlier, call.request.unfinished if cut_after else call.request.background)
                    self.assertNotIn(earlier, call.request.tail)
                    self.assertIn(correction, call.request.tail)
                    self.assertIn(independent, call.request.unfinished if cut_after == "B" else call.request.tail)
                else:
                    v.response_started()
                    spoken = v.finished(call, None)
                    expected = correction if cut_after == "B" else independent + "\n" + correction
                    self.assertEqual(spoken, expected)
                    pending = {("D3", "C")} if cut_after == "B" else {("D3", "B"), ("D3", "C")}
                    self.assertEqual(v.worknote.pending_publications(), pending)

    def test_writer_shows_identical_linked_ready_and_unfinished_wording_once(self):
        words = "The appointment is confirmed."
        prefix = "I found the booking."
        for links, previous_branches, fresh, merged in (
            ({"predecessors": ("A",)}, ("A",), words, True),
            ({"predecessor_items": ("A",)}, ("A",), words, True),
            ({"predecessors": ("B",)}, ("A",), words, False),
            ({"predecessors": ("A",)}, ("A",), "The appointment now starts at noon.", False),
            ({"predecessors": ("A",)}, ("A", "B"), words, False),
        ):
            with self.subTest(links=links, previous_branches=previous_branches, fresh=fresh):
                v, ownership = voice()
                v.reader.ownership = ownership
                ownership.bindings["C"] = Binding("C", "O3", 1, **links)
                ownership.owners["O3"] = OwnerView(1, OwnerState(("A", "B", "C"), pending=True))
                v.worknote.sync_ownership(ownership)
                for branch in previous_branches:
                    attribution = Attribution(branch, "O3", 1)
                    v.worknote.answered("D3", attribution=attribution, item_id=branch)
                    v.ready(ReadyResult("D3", branch, words, attribution=attribution))
                original = v.delivered(v._take(), f"{prefix} {words}")
                v.hand(original)
                v.spoken.started(original.number)
                v.spoken.played(v.spoken.cut(original.number), prefix)
                self.assertEqual(original.heard, prefix)
                attribution = Attribution("C", "O3", 1)
                v.worknote.answered("D3", attribution=attribution, item_id="C")
                v.ready(ReadyResult("D3", "C", fresh, attribution=attribution))

                retry = v._relay_call(v._take())
                self.assertIn(fresh, retry.request.tail)
                self.assertEqual(bool(retry.request.unfinished), not merged)
                self.assertNotIn(prefix, retry.request.unfinished)
                if not merged:
                    self.assertIn(words, retry.request.unfinished)
                    continue

                ending = "I can send you the booking details."
                delivered = retry.plan.delivered(v, TalkerDecision("speak", f"{words} {ending}"))
                self.assertEqual([item.said.item_id for item in delivered.items], ["A", "C"])
                v.hand(delivered)
                v.spoken.started(delivered.number)
                v.spoken.played(v.spoken.cut(delivered.number), words)
                self.assertEqual(delivered.heard, words)
                self.assertEqual(v.worknote.pending_publications(), {("D3", "A"), ("D3", "C")})
                resumed = v._relay_call(v._take())
                self.assertIn(ending, resumed.request.unfinished)
                self.assertNotIn(words, resumed.request.unfinished)
                completed = resumed.plan.delivered(v, TalkerDecision("speak", ending))
                v.hand(completed)
                v.spoken.started(completed.number)
                v.spoken.played(v.spoken.ended(completed.number), ending)
                self.assertFalse(v.worknote.pending_publications())

    def test_writer_resumes_an_exact_linked_draft_at_its_recorded_cut(self):
        prefix = "I found the booking."
        remaining = "The appointment is confirmed."
        original_words = f"{prefix} {remaining}"
        for predecessor, fresh, evidence, merged in (
            ("A", original_words, "history", True),
            ("A", original_words, "playback note", True),
            ("A", original_words, "unavailable", False),
            ("B", original_words, "playback note", False),
            ("A", f"I found only one booking. {remaining}", "playback note", False),
        ):
            with self.subTest(predecessor=predecessor, fresh=fresh, evidence=evidence):
                v, ownership = voice()
                v.reader.ownership = ownership
                ownership.bindings["C"] = Binding("C", "O3", 1, predecessors=(predecessor,))
                ownership.owners["O3"] = OwnerView(1, OwnerState(("A", "B", "C"), pending=True))
                v.worknote.sync_ownership(ownership)
                attribution = Attribution("A", "O3", 1)
                v.worknote.answered("D3", attribution=attribution, item_id="A")
                v.ready(ReadyResult("D3", "A", original_words, attribution=attribution))
                original = v.delivered(v._take(), original_words)
                v.hand(original)
                v.spoken.started(original.number)
                cut = replace(v.spoken.cut(original.number), sentences=((prefix, True), (remaining, False)))
                v.spoken.played(cut, prefix)
                if evidence == "unavailable":
                    v.spoken.forget_work("A")
                elif evidence == "history":
                    v.context.add_message({"role": "assistant", "content": prefix + v.prompts.cut_mark})
                recap = "Could you repeat the entire update from the start?"
                v.context.add_message({"role": "user", "content": recap})
                attribution = Attribution("C", "O3", 1)
                v.worknote.answered("D3", attribution=attribution, item_id="C")
                v.ready(ReadyResult("D3", "C", fresh, attribution=attribution))

                retry = v._relay_call(v._take(), v._read())
                messages = retry.request.messages(v._read())
                self.assertEqual(bool(retry.request.unfinished), not merged)
                if not merged:
                    self.assertIn(fresh, retry.request.tail)
                    self.assertIn(remaining, retry.request.unfinished)
                    continue
                self.assertIn(remaining, retry.request.tail)
                self.assertNotIn(prefix, retry.request.tail)
                self.assertTrue(any(prefix in row["content"] for row in messages))
                self.assertTrue(any(row["content"] == recap for row in messages))
                self.assertEqual(sum(row["content"].count(remaining) for row in messages), 1)

                repeated = retry.plan.delivered(v, TalkerDecision("speak", original_words))
                self.assertEqual(repeated.text, original_words)
                self.assertEqual([item.said.item_id for item in repeated.items], ["A", "C"])
                v.hand(repeated)
                v.spoken.started(repeated.number)
                v.spoken.played(v.spoken.cut(repeated.number), prefix)
                self.assertEqual(v.worknote.pending_publications(), {("D3", "A"), ("D3", "C")})
                resumed = v._relay_call(v._take(), v._read())
                self.assertIn(remaining, resumed.request.unfinished)
                self.assertNotIn(prefix, resumed.request.unfinished)
                completed = resumed.plan.delivered(v, TalkerDecision("speak", remaining))
                v.hand(completed)
                v.spoken.started(completed.number)
                v.spoken.played(v.spoken.ended(completed.number), remaining)
                self.assertFalse(v.worknote.pending_publications())

    def test_legacy_handover_holds_the_earlier_answer_while_work_is_running(self):
        v, _ = voice()
        for source in ("old", "independent", "updated"):
            v.worknote.confirm(v.worknote.reserve(source), source)
            v.worknote.running(source)
        for source in ("old", "independent"):
            v.ready(ReadyResult(source, source, f"Answer for {source}."))
        caller = {"role": "user", "content": "Check the updated time."}
        v._register(caller, CALLER)
        v.context.set_messages([caller])
        v.input_delivery[id(caller)] = {"state": "accepted", "delegation_id": "updated"}
        self.assertEqual(v.worknote.hand_over("old", "updated"), "updated")
        self.assertEqual([item.said.item_id for item in v._take()], ["independent"])
        self.assertEqual(v._take(), [])
        v.worknote.ended("updated")
        self.assertEqual([item.said.item_id for item in v._take()], ["old"])

    def test_writer_uses_played_history_without_past_raw_results(self):
        v, ownership = voice()
        sources = {"A": frozenset(("D3",)), "B": frozenset(("D3",))}
        v.reader.ownership.request_sources.update(sources)
        ownership.request_sources.update(sources)
        ownership.owners["O3"] = OwnerView(
            1,
            OwnerState(("A", "B"), pending=True),
            tasks=(
                TaskFact("first", "A", "Check the room", "answered"),
                TaskFact("second", "B", "Check the price", "answered"),
            ),
            task_bindings=frozenset((("A", 1), ("B", 1))),
        )
        v.worknote.sync_ownership(ownership)
        a = Attribution("A", "O3", 1, focused=True, task_ref="first")
        b = Attribution("B", "O3", 1, focused=True, task_ref="second")
        v.ready(ReadyResult("D3", "result-A", "First backend result.", attribution=a))
        first = v.delivered(v._take(), "First spoken result.")
        v.hand(first)
        v.spoken.started(first.number)
        v.ready(ReadyResult("D3", "result-B", "Second backend result.", attribution=b))
        v.talker = SimpleNamespace(response_format=None)
        batch = v._take()
        for played in (False, True):
            with self.subTest(played=played):
                if played:
                    v.spoken.played(v.spoken.ended(first.number), "First spoken result.")
                    recorded = {"role": "assistant", "content": "First spoken result."}
                    v.context.add_message(recorded)
                    v.spoken_messages[id(recorded)] = first
                relay, history = v._prepare_relay(batch)
                self.assertIn(first.items[0].message, v._read())
                self.assertNotIn(first.items[0].message, history)
                rendered = relay.request.messages(v._read())
                wire = json.dumps(rendered)
                self.assertNotIn("First backend result.", wire)
                self.assertEqual(wire.count("First spoken result."), int(played))
                if played:
                    self.assertIn(recorded, rendered)
                    self.assertIn(
                        v.prompts.writer_notes.heard_task_label.format(task="Check the room"),
                        relay.request.background,
                    )
                    self.assertEqual(recorded["content"], "First spoken result.")
                self.assertIn("Result for task: Check the price\nSecond backend result.", rendered[-1]["content"])
                self.assertIn(v.prompts.writer_notes.task_cue, rendered[0]["content"])

    def test_writer_projects_shared_input_when_a_sibling_is_outside_the_reply(self):
        v, ownership = voice()
        v.reader.ownership = ownership
        mixed = {"role": "user", "content": "Move the reservation and check opening hours."}
        correction = {"role": "user", "content": "Actually, I only need the Sunday hours."}
        v.context.set_messages([mixed, correction])
        v.input_delivery[id(mixed)] = {"state": "accepted", "delegation_id": "D3"}
        v.worknote.confirm(v.worknote.reserve(mixed["content"]), "D3")
        ownership.request_sources["A"] = frozenset(("D3",))
        ownership.owners["O3"] = OwnerView(
            2,
            OwnerState(("A", "B"), pending=True),
            tasks=(
                TaskFact("hours", "A", "Check opening hours", "answered"),
                TaskFact("reservation", "A", "Move the reservation", "running"),
            ),
            task_bindings=frozenset((("A", 1),)),
        )
        v.worknote.sync_ownership(ownership)
        hours = Attribution("A", "O3", 1, focused=True, task_ref="hours")
        v.worknote.answered("D3", attribution=hours, item_id="answer-hours")
        v.ready(ReadyResult("D3", "answer-hours", "On Sunday we open at ten.", attribution=hours))
        v.talker = SimpleNamespace(response_format=None)
        batch = v._take()

        relay, history = v._prepare_relay(batch)
        self.assertNotIn(mixed, history)
        self.assertIn(correction, history)
        self.assertIn(mixed, v._read())
        rendered = relay.request.messages(history)
        self.assertTrue(any("Move the reservation — running" in message["content"] for message in rendered))
        update = rendered[-1]["content"]
        self.assertTrue(update.startswith("<current_update>"))
        self.assertIn("Result for task: Check opening hours\nOn Sunday we open at ten.", update)

        reservation = Attribution("A", "O3", 1, focused=True, task_ref="reservation")
        owner = ownership.owners["O3"]
        ownership.owners["O3"] = OwnerView(
            3,
            owner.state,
            tasks=(owner.tasks[0], TaskFact("reservation", "A", "Move the reservation", "answered")),
            task_bindings=owner.task_bindings,
        )
        v.worknote.sync_ownership(ownership)
        _, history = v._prepare_relay(batch)
        self.assertNotIn(mixed, history)
        self.assertIn(correction, history)

        v.worknote.answered("D3", attribution=reservation, item_id="answer-reservation")
        v.talker = None
        v.ready(ReadyResult("D3", "answer-reservation", "The reservation was moved.", attribution=reservation))
        v.talker = SimpleNamespace(response_format=None)
        relay, history = v._prepare_relay((*batch, *v._take()))
        self.assertIn(mixed, history)
        self.assertIn(correction, history)
        messages = relay.request.messages(history)
        update = messages[-1]["content"]
        ready = update.split("<current_update>\n", 1)[1].split("\n</current_update>", 1)[0]
        self.assertEqual(sum(message["content"].count(mixed["content"]) for message in messages), 1)
        self.assertIn("Result for task: Check opening hours\nOn Sunday we open at ten.", ready)
        self.assertIn("Result for task: Move the reservation\nThe reservation was moved.", ready)

    def test_branch_turnover_does_not_wait_for_or_consume_sibling_result(self):
        v, _ = voice()
        fact_line(v, "A", 1)
        sibling = fact_line(v, "B", 2)
        v.ready(ReadyResult("D3", "answer-B", "B result", attribution=Attribution("B", "O3", 1)))
        v.work_ended("A", "D3")
        batch = v._take()
        self.assertEqual([item.said.item_id for item in batch], ["answer-B"])
        self.assertEqual(v.spoken.context_lines((), ("A",)), ())
        self.assertEqual(v.spoken.context_lines((), ("B",)), (sibling,))

    def test_stale_owner_end_does_not_end_current_branch_or_consume_its_context(self):
        v, ownership = voice()
        prior = fact_line(v, "A", 1)
        v.worknote.confirm(v.worknote.reserve("new A input"), "D4")
        ownership.transports["O4"] = "D4"
        ownership.bindings["A"] = Binding("A", "O4", 2)
        v.worknote.sync_ownership(ownership)
        v.work_ended("A", "D3")
        self.assertFalse(v.worknote.branches["A"].ended)
        self.assertEqual(v.spoken.context_lines((), ("A",)), (prior,))
        self.assertEqual(list(v.owed), [])

    def test_notice_uses_exact_origin_not_composite_parent_or_fixed_when_unknown(self):
        for known in (True, False):
            with self.subTest(known=known):
                v, _ = voice(known_origins=known)
                v.work_notice("D3", "The action is uncertain.", Attribution("A", "O3", 1))
                owed = v.owed[0]
                if known:
                    self.assertIsInstance(owed.said, NamedNotice)
                    self.assertIn("request A", owed.said.speak)
                    self.assertNotIn("request A and B together", owed.said.speak)
                else:
                    self.assertIsNone(owed.message)
                    self.assertEqual(owed.said.speak, "The action is uncertain.")

    def test_joint_progress_charges_each_branch_and_keeps_news_after_supersession(self):
        for superseded in (False, True):
            with self.subTest(superseded=superseded):
                v, _ = voice()
                for branch in ("A", "B"):
                    v.worknote.progress("D3", "verified " + branch, attribution=Attribution(branch, "O3", 1))
                v.progress_due = tuple(v.worknote.progress_key(entry) for entry in v.worknote.quiet_candidates(3))
                v.talker = SimpleNamespace(response_format=None)
                call = v._progress()
                v.talker = None
                self.assertEqual({source.branch_ref for source in call.plan.sources}, {"A", "B"})
                for fact in ("verified A", "verified B"):
                    self.assertIn(fact, str(call.request))
                payload = call.request.messages([])[-1]["content"]
                for number, source in enumerate(call.plan.sources, 1):
                    group = payload.split(f"Work item {number}\n", 1)[1].split("\n\n", 1)[0]
                    self.assertIn(f"verified {source.branch_ref}", group)
                self.assertNotIn("work_refs", payload)

                text = ""
                if superseded:
                    v.worknote.progress("D3", "new A fact", attribution=Attribution("A", "O3", 1))
                    text = "old joint line"
                self.assertEqual(call.plan.finished(v, call, TalkerDecision("speak", text, {})), "")
                self.assertEqual([v.worknote.branches[branch].progress_offers for branch in ("A", "B")], [1, 1])
                self.assertEqual(bool(v.worknote.branches["B"].news), superseded)
                if superseded:
                    eligible = {entry.branch_ref: entry.progress for entry in v.worknote.quiet_candidates(3)}
                    self.assertEqual(eligible.get("A"), "new A fact")
                else:
                    self.assertFalse(v.worknote.branches["A"].news)

        v, _ = voice()
        v.config = v.config.model_copy(update={"memory": MemoryConfig(context_tokens=32)})
        for branch in ("A", "B"):
            v.worknote.progress("D3", "verified " + branch, attribution=Attribution(branch, "O3", 1))
        v.progress_due = tuple(v.worknote.progress_key(entry) for entry in v.worknote.quiet_candidates(1))
        v.talker = SimpleNamespace(response_format=None)
        self.assertIsNone(v._progress())
        self.assertEqual([entry.branch_ref for entry in v.worknote.quiet_candidates(1)], ["A", "B"])

    def test_progress_survives_while_earlier_wording_waits_for_a_proposal_reply(self):
        v, _ = voice()
        v.ready(ReadyResult("D3", "earlier", "Your earlier itinerary.", attribution=Attribution("A", "O3", 1)))
        (held,) = v.owed
        v._interrupted_until_caller[held] = Line(LineKind.RESULT, "Would you approve the change?")
        v.worknote.progress("D3", "Checking dinner availability.", attribution=Attribution("B", "O3", 1))
        v.progress_due = tuple(v.worknote.progress_key(entry) for entry in v.worknote.quiet_candidates(3))
        v.talker = SimpleNamespace(response_format=None)
        call = v._progress()
        v.talker = None

        self.assertIsNotNone(call)
        self.assertFalse(call.plan.moved(v))
        del v._interrupted_until_caller[held]
        self.assertTrue(call.plan.moved(v))

    def test_restored_progress_never_creates_news_or_erases_fresh_live_fact(self):
        v, _ = voice()
        attr = Attribution("A", "O3", 1)
        v.worknote.restore_progress("D3", "retained A fact", attribution=attr)
        self.assertEqual(v.worknote.quiet_candidates(3), ())
        v.worknote.progress("D3", "fresh A fact", attribution=attr)
        revision = v.worknote.branches["A"].revision
        v.worknote.restore_progress("D3", "older retained fact", attribution=attr)
        self.assertEqual(v.worknote.branches["A"].progress, "fresh A fact")
        self.assertEqual(v.worknote.branches["A"].revision, revision)
        self.assertTrue(v.worknote.branches["A"].news)

    def test_followup_reads_actual_heard_and_inflight_predecessor_once(self):
        for settled in (False, True):
            with self.subTest(settled=settled):
                v, ownership = voice()
                old = Line(
                    LineKind.RESULT,
                    "Old A was checked.",
                    ("D3",),
                    results=True,
                    tells=("D3",),
                    number=1,
                    work_refs=frozenset(("A",)),
                    work_tells=frozenset(("A",)),
                )
                v.spoken.handed(old)
                v.spoken.started(1)
                if settled:
                    v.spoken.played(v.spoken.ended(1), old.text)
                before = old.heard, old.outcome, old.delegation_ids, old.work_tells
                v.worknote.branches["A"].progress_offers = 2
                v.worknote.confirm(v.worknote.reserve("same pending input"), "D4")
                ownership.transports["O4"] = "D4"
                ownership.bindings["A2"] = Binding("A2", "O4", 0, predecessors=("A",))
                ownership.owners["O4"] = OwnerView(1, OwnerState(("A2",), pending=True))
                v.worknote.sync_ownership(ownership)
                v.work_binding("A2", "D4", predecessors=("A",))
                self.assertEqual(v.worknote.branches["A2"].progress_offers, 2)
                v.worknote.branches["A"].progress_offers += 1
                v.worknote.sync_ownership(ownership)
                self.assertEqual(v.worknote.branches["A2"].progress_offers, 2)
                self.assertEqual(v.spoken.context_lines((), ("A2",)), (old,))
                self.assertEqual(v.spoken.context_lines((), ("A", "A2")), (old,))
                self.assertEqual(old.heard, old.text if settled else "")
                self.assertEqual(v.spoken.awaiting_result_playback((), ("A2",)), not settled)
                self.assertFalse(v.spoken.awaiting_result_playback((), ("B",)))
                self.assertEqual((old.heard, old.outcome, old.delegation_ids, old.work_tells), before)
                if not settled:
                    v.spoken.played(v.spoken.cut(1), "Old A")
                    [prior] = v.spoken.context_lines((), ("A2",))
                    self.assertEqual(prior.heard, "Old A")
                later = fact_line(v, "A", 2)
                v.work_binding("A2", "D4", predecessors=("A",))
                v.worknote.confirm(v.worknote.reserve("continue A2"), "D5")
                ownership.transports["O5"] = "D5"
                ownership.bindings["A3"] = Binding("A3", "O5", 0, predecessors=("A2",))
                v.worknote.sync_ownership(ownership)
                v.work_binding("A3", "D5", predecessors=("A2",))
                self.assertEqual(v.worknote.branches["A3"].progress_offers, 2)
                for branch in ("A2", "A3"):
                    self.assertEqual(v.spoken.context_lines((), (branch,)), (old,))
                self.assertEqual(v.spoken.context_lines((), ("A",)), (old, later))
                v.worknote.progress("D4", "New A evidence.", attribution=Attribution("A2", "O4", 0))
                v.progress_due = (v.worknote.progress_key(v.worknote.branches["A2"]),)
                v.talker = SimpleNamespace(response_format=None)
                call = v._progress()
                v.talker = None
                expected = old.heard if not settled else old.text
                messages = call.request.messages([])
                evidence = messages[-2]["content"]
                self.assertEqual(evidence.count(json.dumps(expected)), 1)
                self.assertIn("Played:" if settled else "Words recorded before speech stopped:", evidence)
                self.assertNotIn("line_id", evidence)
                self.assertNotIn("request B", str(call.request))

    def test_partial_continuation_waits_for_selected_playback_without_inheriting_siblings(self):
        for combined, binding_first in product((False, True), repeat=2):
            with self.subTest(combined=combined, binding_first=binding_first):
                v, ownership = voice()
                v.reader.ownership = ownership
                flight = {"item_id": "flight", "delegation_id": "D3", "branch_ref": "A", "task_ref": "W1.1"}
                table = {**flight, "item_id": "table", "task_ref": "W1.2"}
                selected = Line(
                    LineKind.RESULT,
                    "Flight found. Table found." if combined else "Flight found.",
                    ("D3",),
                    results=True,
                    number=1,
                    work_refs=frozenset(("A",)),
                    publication_items=(flight, table) if combined else (flight,),
                )
                if not combined:
                    other = replace(selected, text="Table found.", number=2, publication_items=(table,))
                    v.spoken.handed(other)
                    v.spoken.started(other.number)
                if not binding_first:
                    v.spoken.handed(selected)
                ownership.transports["O4"] = "D4"
                ownership.bindings["A2"] = Binding("A2", "O4", 0, predecessor_items=("flight",))
                ownership.owners["O4"] = OwnerView(0, OwnerState(("A2",), pending=True))
                v.reader._bind_work(v)
                if binding_first:
                    v.spoken.handed(selected)
                v.spoken.started(selected.number)

                self.assertTrue(v.spoken.awaiting_result_playback((), ("A2",)))
                v.spoken.played(v.spoken.ended(selected.number), selected.text)
                self.assertFalse(v.spoken.awaiting_result_playback((), ("A2",)))
                self.assertEqual(v.spoken.context_lines((), ("A2",)), () if combined else (selected,))
