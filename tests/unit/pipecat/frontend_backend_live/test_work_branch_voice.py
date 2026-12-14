# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107
"""Branch-specific Voice composition/turnover using actual records, without a model or playback worker."""

import json
import unittest
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

from pipecat.processors.aggregators.llm_context import LLMContext

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.config_manager.schema import MemoryConfig
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegations import ReadyResult
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.models.decision import TalkerDecision
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.ownership import OwnerView, WorkOwnership
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.spoken import Line, LineKind, Outcome
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.voice import (
    CALLER,
    RESULT,
    NamedNotice,
    Voice,
    message_tokens,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.work_provenance import (
    Attribution,
    Binding,
    OwnerState,
    TaskFact,
)
from tests.unit.pipecat.frontend_helpers import CONFIG, PROMPTS, Port


def voice(*, known_origins=True):
    result = Voice(
        config=CONFIG,
        prompts=PROMPTS.cascade,
        lines=PROMPTS.lines,
        json_rules="",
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
                    previous = f"assistant: {earlier_answer['content']}"
                    includes_earlier = any(previous in message["content"] for message in messages)
                    self.assertEqual(includes_earlier, result is not question)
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
                        self.assertIn(f"user: {original['content']}", current[1]["content"])
                        self.assertEqual(current[2], later)
                        self.assertNotIn("Earlier booking confirmed.", json.dumps(current))
                        expected = 'Caller request: "request A"\n' + json.dumps({"speech": result.speak})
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
        content, _, note, _, _ = v._update(batch)
        self.assertEqual(content, 'Caller request: "request A"\n{"speech": "A result"}')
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
        v.config = CONFIG.model_copy(update={"memory": MemoryConfig(context_tokens=2_000)})
        overflow = {"role": "user", "content": "request A and B together " * 1_000}
        latest = {"role": "user", "content": "Skip the lookup."}
        v.context.set_messages([overflow, latest])
        v.decided[id(overflow)] = overflow
        v.talker = SimpleNamespace(response_format=None)
        v.spoken.handed(Line(LineKind.STATUS, "Unplayed wording", ("D3",), work_refs=frozenset(("A",))))
        relay, history = v._prepare_relay(batch)
        wire = relay.request.messages(history)
        self.assertEqual(v.context.get_messages(), [latest])
        self.assertEqual([message["role"] for message in wire], ["system", "user", "user", "user"])
        self.assertIn("A result", wire[-1]["content"])
        self.assertIn("An earlier update is queued.", wire[-2]["content"])
        self.assertIn(latest["content"], wire[1]["content"])
        self.assertNotIn("request A and B together", wire[1]["content"])
        self.assertNotIn("Unplayed wording", wire[1]["content"])
        compact = v._relay_call(batch).request.messages(history)
        limit = sum(map(message_tokens, compact))
        v.config = CONFIG.model_copy(update={"memory": MemoryConfig(context_tokens=limit)})
        relay, history = v._prepare_relay(batch)
        self.assertEqual(relay.request.messages(history), compact)

    def test_writer_keeps_each_result_bound_to_its_branch_in_a_shared_response(self):
        v, _ = voice()
        v.ready(
            ReadyResult("D3", "result-A", "7 is available.\n\nShall I book it?", attribution=Attribution("A", "O3", 1))
        )
        v.ready(ReadyResult("D3", "result-B", "The movie was stopped.", attribution=Attribution("B", "O3", 1)))
        batch = v._take()
        content, _, _, _, sections = v._update(batch)
        self.assertEqual(
            content,
            'update_1:\nCaller request: "request A"\n7 is available.\n\nShall I book it?\n\n'
            'update_2:\nCaller request: "request B"\nThe movie was stopped.',
        )
        v.config = CONFIG.model_copy(update={"memory": MemoryConfig(context_tokens=2_000)})
        protected = {"role": "user", "content": "Earlier delivery is uncertain."}
        old = {"role": "user", "content": "old " * 1_450}
        kept = {"role": "user", "content": "Keep any history that fits."}
        latest = {"role": "user", "content": "Look up the reservation."}
        v.context.set_messages([protected, old, kept, latest])
        v.decided.update((id(turn), turn) for turn in v.context.get_messages())
        v.input_delivery[id(protected)] = {"state": "unknown"}
        self.assertTrue(v.bound())
        self.assertIn(old, v.context.get_messages())
        v.talker = SimpleNamespace(response_format=None)
        relay = v.relay(batch)
        self.assertEqual(relay.plan.sections, sections)
        self.assertEqual(relay.spec.sections, 2)
        self.assertEqual(v.context.get_messages(), [protected, kept, latest])
        v.talker = None

        prefix = "Seven is available. Shall I book it?"
        second_section = "The movie was stopped."
        words = f"{prefix} {second_section}"
        for item in batch:
            v.worknote.answered("D3", attribution=item.said.attribution, item_id=item.said.item_id)
        line = v.deliver_sections(batch, sections, (prefix, second_section))
        self.assertEqual(v.hand(line), words)
        v.spoken.started(line.number)
        v.spoken.played(v.spoken.cut(line.number), prefix)
        self.assertEqual(v.worknote.entries["D3"].ready, 1)
        self.assertEqual(v._take(), [batch[1]])

        result_sources = [
            {"item_id": "result-A", "delegation_id": "D3", "branch_ref": "A"},
            {"item_id": "result-B", "delegation_id": "D3", "branch_ref": "B"},
        ]
        [presented] = v.spoken.context_lines((), ("A", "B"))
        presentation = v.spoken.presentation(presented)
        self.assertEqual(presentation["results"], result_sources)
        self.assertEqual(presentation["recorded_sentence_prefix"], prefix)
        self.assertFalse(presentation["complete_conveyance"])
        transcript, _ = v.heard_log.delegation_input()
        spoken = transcript[0]["content"][0]["text"].splitlines()[-1]
        receipt = json.loads(spoken.partition(": ")[2])
        for field in ("results", "recorded_sentence_prefix", "complete_conveyance"):
            self.assertEqual(receipt[field], presentation[field], field)

        suppressed = v.deliver_sections(batch[1:], sections[1:], ("",))
        self.assertIsNone(suppressed)
        self.assertEqual(v.worknote.entries["D3"].ready, 0)

    def test_cut_replay_is_separate_from_an_unplayed_sibling(self):
        v, _ = voice()
        for task, text in (("A", "The train leaves at nine."), ("B", "The hotel opens at three.")):
            attr = Attribution(task, "O3", 1)
            v.worknote.answered("D3", attribution=attr, item_id=task)
            v.ready(ReadyResult("D3", task, text, attribution=attr))
        batch = v._take()
        sections = tuple((item,) for item in batch)
        line = v.deliver_sections(batch, sections, ("I checked the train. It leaves at nine.", batch[1].said.speak))
        v.hand(line)
        v.spoken.started(line.number)
        v.spoken.played(v.spoken.cut(line.number), "")

        v.talker = SimpleNamespace(response_format=None)
        retry = v._relay_call(v._take())
        self.assertEqual(retry.plan.sections, sections[::-1])
        wire = retry.request.messages(())[-1]["content"]
        self.assertIn(
            v.prompts.writer_notes.unfinished.format(
                text='update_2:\nEarlier caller request: "request A"\nThe train leaves at nine.'
            ),
            wire,
        )
        self.assertIn(
            v.prompts.update_label + 'update_1:\nCaller request: "request B"\nThe hotel opens at three.', wire
        )
        self.assertLess(wire.index("</current_update>"), wire.index("<interrupted_answer>"))
        self.assertNotIn("I checked the train.", wire)
        v.talker = None
        combined = retry.plan.delivered(
            v, TalkerDecision("speak", sections=(batch[1].said.speak, "It leaves at nine."))
        )
        self.assertEqual(combined.text, "The hotel opens at three. It leaves at nine.")
        self.assertEqual(tuple(items for _, items in combined.item_ends), sections[::-1])
        self.assertEqual(
            v.hand(retry.plan.delivered(v, TalkerDecision("speak", sections=(batch[1].said.speak, "")))),
            "The hotel opens at three.",
        )

    def test_incomplete_writer_playback_records_only_the_missing_result(self):
        v, _ = voice()
        for branch, words in (("A", "The train leaves at nine."), ("B", "The hotel opens at three.")):
            attribution = Attribution(branch, "O3", 1)
            v.worknote.answered("D3", attribution=attribution, item_id=branch)
            v.ready(ReadyResult("D3", branch, words, attribution=attribution))
        batch = v._take()
        words = tuple(item.said.speak for item in batch)
        line = v.deliver_sections(batch, tuple((item,) for item in batch), words)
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

    def test_interrupted_answer_waits_for_a_newer_delegated_result(self):
        for focused in (False, True):
            with self.subTest(focused=focused):
                v, ownership = voice()
                v.reader.ownership = ownership
                original = Attribution("A", "O3", 1)
                v.worknote.answered("D3", attribution=original, item_id="original")
                v.ready(ReadyResult("D3", "original", "The train leaves at nine.", attribution=original))
                earlier = v._take()[0]
                line = v.deliver_sections([earlier], ((earlier,),), (earlier.said.speak,))
                v.hand(line)
                v.spoken.started(line.number)
                v.spoken.played(v.spoken.cut(line.number), "")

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
                if focused:
                    attribution = Attribution("C", "O4", 1, focused=True, task_ref="hotel")
                    ownership.transports["O4"] = "D4"
                    ownership.bindings.update({ref: Binding(ref, "O4", 1) for ref in ("C", "D")})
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
                self.assertFalse(v._due())
                self.assertEqual(v._take(), [])

                v.worknote.answered("D4", attribution=attribution, item_id="new")
                v.ready(ReadyResult("D4", "new", "The hotel opens at three.", attribution=attribution))
                if focused:
                    self.assertTrue(v._due())
                    self.assertEqual([item.said.item_id for item in v._take()], ["new"])
                    self.assertIn(earlier, v.owed)
                else:
                    v.talker = SimpleNamespace(response_format=None)
                    retry = v._relay_call(v._take(), [caller])
                    new, old = retry.plan.sections
                    self.assertEqual((new[0].said.item_id, old[0].said.item_id), ("new", "original"))
                    wire = retry.request.messages([caller])[-1]["content"]
                    self.assertLess(wire.index("The hotel opens at three."), wire.index("The train leaves at nine."))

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
                    self.assertIn(
                        {
                            "role": "assistant",
                            "content": v.prompts.writer_notes.heard_task_label.format(task="Check the room")
                            + recorded["content"],
                        },
                        rendered,
                    )
                    self.assertEqual(recorded["content"], "First spoken result.")
                self.assertIn(
                    'Result for task: Check the price\n{"speech": "Second backend result."}', rendered[-1]["content"]
                )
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
        self.assertIn('Result for task: Check opening hours\n{"speech": "On Sunday we open at ten."}', update)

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
        update = relay.request.messages(history)[-1]["content"]
        ready = update.split("<current_update>\n", 1)[1].split("\n</current_update>", 1)[0]
        self.assertEqual(ready.count(f"Caller request: {json.dumps(mixed['content'])}"), 1)
        self.assertIn("update_1:\nResult for task: Check opening hours\nOn Sunday we open at ten.", ready)
        self.assertIn("update_2:\nResult for task: Move the reservation\nThe reservation was moved.", ready)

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
