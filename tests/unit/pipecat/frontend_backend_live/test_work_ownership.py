# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107

"""Real reader ownership across partial moves, stale frames and late typed requests."""

import asyncio
import unittest
from copy import deepcopy
from dataclasses import replace

from nemotron_voice_agent.core.delegation.backend.tools.cafe.tools import CafeTools
from nemotron_voice_agent.core.delegation_contract import WORK_PROVENANCE_KEY
from nemotron_voice_agent.core.fbl_ownership import WorkOwnership
from nemotron_voice_agent.core.work_provenance import (
    Attribution,
    Binding,
    BranchSources,
    OwnerSettlement,
    OwnerState,
    Provenance,
    TaskFact,
    decode_provenance,
    encode_provenance,
)
from tests.unit.pipecat.delegation_core.helpers import (
    IMCase,
    ScriptedProvider,
    adapter,
    ask,
    call_round,
    gated,
    text_round,
)
from tests.unit.pipecat.frontend_backend_live.test_delegations import (
    Reading,
    completed,
    created,
    failed,
    function_call,
    in_progress,
    mcp_call,
    mcp_started,
    message,
)


def snapshot(owner="D3", response="resp3", *, revision=1, bindings=None, state=None, attribution=None, settlements=()):
    bindings = (Binding("A", owner, 0), Binding("B", owner, 0)) if bindings is None else tuple(bindings)
    return Provenance(
        "conversation",
        response,
        owner,
        revision,
        bindings,
        state if state is not None else OwnerState(tuple(row.branch_ref for row in bindings), pending=bool(bindings)),
        attribution,
        tuple(settlements),
    )


def tagged(event, provenance):
    return {**deepcopy(event), WORK_PROVENANCE_KEY: encode_provenance(provenance)}


def response_opened(proof):
    """Return the start of a response with its private ownership visible to the reader."""
    return tuple(tagged(event(proof.response_id), proof) for event in (created, in_progress))


def observe_header(registry, proof, transport=None):
    """Apply only a header, as can happen when a listener joins an in-progress response."""
    response = proof.response_id
    registry.apply(transport or proof.owner_ref, tagged(in_progress(response), proof), response)


class CheckoutHandoverTests(IMCase):
    async def test_committed_receipt_is_delivered_without_completing_the_work_that_hands_over(self):
        gate = asyncio.Event()
        worker = ScriptedProvider(
            call_round("manage_cart", {"action": "add", "item_id": "bmf"}, "add"),
            call_round("place_order", {"customer_name": "guest", "confirmed": True, "continue_work": True}, "place"),
            gated(gate, text_round("Normal hours start at eight.")),
            text_round("We open at nine on Saturday."),
        )
        im = self.session(adapter(worker, tools=[CafeTools()]))
        reader, replay = Reading("D1", "D2"), Reading("D1", "D2")

        async def read(delegation_id, stream):
            async for event in stream:
                reader.hand(delegation_id, event)
                item = event.get("item", {})
                provenance = decode_provenance(event)
                attribution = provenance.item_attribution if provenance else None
                if item.get("type") == "message" and attribution is not None and attribution.committed:
                    self.assertEqual(item["phase"], "commentary")
                    self.assertTrue(
                        replay.reader.on_delegation_replay(delegation_id, event, stream_lost=False, has_app_calls=False)
                    )
                    self.assertFalse(replay.reader.worknote.entries[delegation_id].progress)
                else:
                    replay.hand(delegation_id, event)

        first = im.admit(ask("Add a muffin and place this order, then check your hours."), delegation_id="D1")
        first_read = asyncio.create_task(read("D1", first.stream))
        await self.until(lambda: worker.opened == 3, "checkout receipt and the next worker round")
        second = im.admit(ask("For the hours, check Saturday."), delegation_id="D2")
        second_read = asyncio.create_task(read("D2", second.stream))
        await self.until(lambda: bool(im.ledger.steerings), "the active task to receive steering")
        gate.set()
        await asyncio.wait_for(asyncio.gather(first_read, second_read), timeout=4)

        endings = {"D1": "handed_over", "D2": "answered"}
        self.assertEqual({key: im.ledger.delegations[key].state for key in endings}, endings)
        self.assertEqual(reader.endings(), endings)
        self.assertEqual(replay.endings(), endings)
        receipt, answer = reader.results.ready_results
        self.assertEqual((receipt.delegation_id, answer.delegation_id), ("D1", "D2"))
        self.assertTrue(receipt.attribution.committed)
        self.assertIn("B B 42", receipt.speak)
        self.assertEqual(reader.calls("progress"), [])
        self.assertEqual(replay.calls("ready"), [("D2", "We open at nine on Saturday.")])


class OwnershipTests(unittest.TestCase):
    def test_snapshot_predecessors_may_be_external_but_cannot_form_a_cycle(self):
        valid = snapshot(bindings=[Binding("A", "D3", 0, ("B",)), Binding("B", "D3", 0, ("older",))])
        wire = encode_provenance(valid)
        self.assertEqual(decode_provenance({WORK_PROVENANCE_KEY: wire}), valid)
        wire["bindings"][1]["predecessors"] = ["A"]
        with self.assertRaisesRegex(ValueError, "cycle"):
            decode_provenance({WORK_PROVENANCE_KEY: wire})

    def test_a_first_settlement_with_pending_work_is_rejected_atomically(self):
        registry = WorkOwnership()
        invalid = snapshot(settlements=[OwnerSettlement("old", 3, "answered", OwnerState(("A",), pending=True))])
        before = deepcopy(registry.__dict__)
        with self.assertRaisesRegex(ValueError, "pending"):
            observe_header(registry, invalid, "D3")
        self.assertEqual(registry.__dict__, before)

    def test_known_disposition_survives_later_plain_headers_and_old_settlements(self):
        for settlement_first in (True, False):
            with self.subTest(settlement_first=settlement_first):
                registry = WorkOwnership()
                transferred = OwnerState(("A",), transferred=True, successors=("D4",))
                plain = snapshot(revision=4, state=transferred)
                settled = snapshot(
                    "D4",
                    "resp4",
                    bindings=[Binding("A", "D4", 1)],
                    settlements=[OwnerSettlement("D3", 3, "handed_over", transferred)],
                )
                events = [("D3", plain), ("D4", settled)]
                for did, value in reversed(events) if settlement_first else events:
                    observe_header(registry, value, did)
                self.assertEqual(registry.owners["D3"].disposition, "handed_over")
                self.assertEqual(registry.owners["D3"].revision, 4)
                invalid = (
                    replace(settled, owner_settlements=(OwnerSettlement("D3", 5, "failed", transferred),)),
                    snapshot(revision=5, state=OwnerState(("A",), pending=True)),
                )
                for update in invalid:
                    before = deepcopy(registry.__dict__)
                    with self.assertRaises(ValueError):
                        observe_header(registry, update)
                    self.assertEqual(registry.__dict__, before)

    def test_private_core_owner_is_not_a_public_transport_alias(self):
        registry = WorkOwnership()
        value = snapshot("core_new", "fresh", bindings=[Binding("A", "core_new", 0)])
        observe_header(registry, value, "old_transport")
        self.assertEqual(registry.current_transport("A"), "old_transport")
        self.assertNotEqual(value.owner_ref, "old_transport")
        self.assertIsNone(registry.transport("unobserved_owner"))

    def test_contradictory_revision_is_wholly_rejected_without_observing_a_new_frame(self):
        registry = WorkOwnership()
        value = snapshot()
        observe_header(registry, value, "D3")
        before = deepcopy(registry.__dict__)
        invalid = snapshot("D4", "resp4", bindings=[Binding("A", "D4", 0)])
        with self.assertRaisesRegex(ValueError, "Contradictory work binding"):
            observe_header(registry, invalid, "D4")
        self.assertEqual(registry.__dict__, before)

    def test_task_facts_follow_the_newest_snapshot_for_the_current_binding(self):
        registry = WorkOwnership()
        queued = TaskFact("task", "A", "Check availability", "queued")
        running = replace(queued, state="running")
        older = replace(snapshot(revision=2), tasks=(queued,))
        newest = replace(older, owner_revision=3, tasks=(running,))
        observe_header(registry, newest)
        observe_header(registry, older)
        self.assertEqual(registry.tasks_for("A"), (running,))
        both = replace(newest, tasks=(running, replace(running, task_ref="sibling")))
        wire = encode_provenance(both)
        self.assertEqual(decode_provenance({WORK_PROVENANCE_KEY: wire}), both)
        wire["tasks"][0]["branch_ref"] = "other"
        with self.assertRaisesRegex(ValueError, "branches owned by that response"):
            decode_provenance({WORK_PROVENANCE_KEY: wire})
        with self.assertRaisesRegex(ValueError, "Contradictory work owner snapshot"):
            observe_header(registry, replace(newest, tasks=(queued,)))

        # A settlement can announce a revision without its task facts before the owning frame arrives.
        next_revision = replace(newest, owner_revision=4, tasks=None)
        observe_header(registry, next_revision)
        self.assertEqual(registry.tasks_for("A"), ())
        paused = replace(queued, state="paused")
        observe_header(registry, replace(next_revision, tasks=(paused,)))
        self.assertEqual(registry.tasks_for("A"), (paused,))

        moved = snapshot("D4", "resp4", bindings=[Binding("A", "D4", 1)])
        observe_header(registry, moved)
        self.assertEqual(registry.tasks_for("A"), ())
        observe_header(registry, replace(moved, tasks=(running,)))
        self.assertEqual(registry.tasks_for("A"), (running,))

        returned = snapshot("D5", "resp5", bindings=[Binding("A", "D3", 2)])
        observe_header(registry, returned)
        observe_header(registry, newest)
        self.assertEqual(registry.tasks_for("A"), ())

    def test_foreign_scope_wrong_writer_and_item_spoof_do_not_mutate_registry(self):
        registry = WorkOwnership()
        original = snapshot()
        observe_header(registry, original, "D3")
        for invalid in (
            replace(original, conversation_ref="foreign"),
            replace(original, response_id="another_frame"),
            replace(original, item_attribution=Attribution("A", "other_owner", 0)),
            replace(original, item_attribution=Attribution("unknown_branch", "D3", 0)),
            replace(original, request_sources=(BranchSources("unknown_branch", ("D1",)),)),
            replace(original, tasks=(TaskFact("task", "unknown_branch", None, "running"),)),
        ):
            with self.subTest(invalid=invalid):
                before = deepcopy(registry.__dict__)
                with self.assertRaises(ValueError):
                    registry.apply("D3", tagged(message("Fact.", item_id="item"), invalid), "resp3")
                self.assertEqual(registry.__dict__, before)
        business = message('{"_nva_work": "business text"}')
        with self.assertRaisesRegex(ValueError, "lacks its publication scope"):
            registry.apply("D3", business, "resp3")
        self.assertIsNone(WorkOwnership().apply("legacy", business, "legacy-response"))

    def test_closed_owners_use_the_same_window_on_distinct_and_shared_transports(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                registry = WorkOwnership()
                for number in range(100):
                    owner, response, branch = f"D{number}", f"r{number}", f"branch{number}"
                    value = snapshot(
                        owner,
                        response,
                        bindings=[Binding(branch, owner, 0)],
                        state=OwnerState((branch,), answered=True, settled=(branch,)),
                    )
                    transport = "one_transport" if shared else owner
                    value = replace(value, request_sources=(BranchSources(branch, (owner,)),))
                    registry.apply(transport, tagged(completed(response), value), response)
                    retained = {transport} if shared else {f"D{i}" for i in range(max(0, number - 31), number + 1)}
                    registry.prune(retained, max_closed=32)
                retained_sizes = (registry.owners, registry.frames, registry.bindings, registry.request_sources)
                self.assertEqual(tuple(map(len, retained_sizes)), (32, 32, 32, 32))

    def test_duplicate_empty_late_responses_do_not_retain_every_closed_frame(self):
        registry = WorkOwnership()
        for number in range(100):
            response = f"late{number}"
            value = snapshot("ended", response, bindings=[])
            registry.apply("transport", tagged(completed(response), value), response)
            registry.prune({"transport"}, max_closed=32)
        self.assertEqual(len(registry.owners), 1)
        self.assertEqual(len(registry.frames), 32)


def later_shared_owner():
    """Return the next owner after both branches move from D3 to D5."""
    branches = ("A", "B")
    moved = OwnerState(branches, transferred=True, successors=("D5",))
    return snapshot(
        "D5",
        "resp5",
        bindings=[Binding(branch, "D5", 1) for branch in branches],
        settlements=[OwnerSettlement("D3", 3, "handed_over", moved)],
    )


class ReaderOwnershipTests(unittest.IsolatedAsyncioTestCase):
    def test_shared_response_requires_item_scope_even_with_an_owner_snapshot(self):
        reading = Reading("D3")
        original = snapshot()
        reading.hand("D3", *response_opened(original))
        before = deepcopy(reading.reader.ownership.__dict__)

        reading.hand(
            "D3",
            tagged(message("Unknown Work result.", item_id="unscoped"), replace(original, owner_revision=2)),
        )

        self.assertEqual(reading.calls("ready"), [])
        self.assertEqual(reading.reader.ownership.__dict__, before)

        notice = message("Pause requested.", item_id="control")
        wrong_kind = function_call("book_dinner")
        wrong_kind["item"]["id"] = "control"
        reading.hand(
            "D3",
            tagged({**notice, "type": "response.output_item.added"}, replace(original, source_item=True)),
            wrong_kind,
            notice,
        )
        self.assertEqual(reading.calls("ready"), [("D3", "Pause requested.")])
        self.assertEqual(reading.reader.open["D3"].response.calls, 0)

        result = message("Dinner result.", item_id="dinner")
        reading.hand(
            "D3",
            tagged(
                {**result, "type": "response.output_item.added"},
                replace(original, item_attribution=Attribution("A", "D3", 0)),
            ),
            tagged(result, original),
        )
        self.assertEqual(reading.calls("ready"), [("D3", "Pause requested."), ("D3", "Dinner result.")])
        self.assertEqual(reading.reader.worknote.branches["A"].ready, 1)

    def test_shared_request_and_later_correction_follow_exact_core_sources(self):
        reading = Reading("D1", "D2", "D3")
        reader, note = reading.reader, reading.reader.worknote
        shared = replace(
            snapshot(),
            request_sources=(BranchSources("A", ("D1", "D3")), BranchSources("B", ("D2", "D3"))),
        )
        reading.hand("D3", *response_opened(shared))
        correction = "Move the flight to 8 p.m."
        reservation = note.reserve(correction)
        updated = replace(
            snapshot("D4", "resp4", bindings=[Binding("A", "D4", 1)]),
            request_sources=(BranchSources("A", ("D1", "D3", "D4")),),
        )
        reading.hand("D4", *response_opened(updated))
        self.assertEqual(note.branches["A"].request, "request D1 / request D3")
        note.confirm(reservation, "D4")
        # Older replay can report the old binding and a shorter source list after the correction.
        reader.restore_work_provenance("D3", tagged(in_progress("resp3"), shared))

        carrier = replace(
            snapshot("D5", "resp5", bindings=[Binding("A", "D5", 2)]),
            request_sources=updated.request_sources,
        )
        note.confirm(note.reserve("Playback carrier only."), "D5")
        reading.hand("D5", *response_opened(carrier))
        context = {row["branch_ref"]: row for row in note.newer_requests(("D5",), ("A",)) if row["branch_ref"]}
        self.assertEqual(context["A"]["delegation_id"], "D5")
        self.assertEqual(context["A"]["relationship"], "same_branch")
        self.assertEqual(context["A"]["caller_requests"], ["request D1", "request D3", correction])
        self.assertEqual(context["B"]["caller_requests"], ["request D2", "request D3"])

    def test_acceptance_replaces_only_the_branches_exact_early_request_placeholder(self):
        reading = Reading("D2")
        note = reading.reader.worknote
        request = "Check whether a flight leaves after 8 p.m."
        reservation = note.reserve(request)
        first = snapshot("D1", "resp1", bindings=[Binding("A", "D1", 0)])
        other = snapshot("D2", "resp2", bindings=[Binding("B", "D2", 0)])
        reading.hand("D1", *response_opened(first))
        reading.hand("D2", *response_opened(other))
        branch = note.branches["A"]
        self.assertEqual(branch.request, note.prompts.typed_request_label)
        note.progress("D1", "Flight times retrieved.", attribution=Attribution("A", "D1", 0))
        offered, _ = note.prepare_progress((branch.progress_key,), 3)
        note.progress_offered(offered)
        self.assertTrue(note.progress_current(offered))
        other_request = note.branches["B"].request

        note.confirm(reservation, "D1")

        context = {row["branch_ref"]: row["caller_requests"] for row in note.newer_requests(("D1",), ("A",))}
        self.assertEqual(context, {"A": [request], "B": [other_request]})
        self.assertIn(request, note.line())
        self.assertIs(note.branches["A"], branch)
        self.assertFalse(note.progress_current(offered))
        self.assertEqual(branch.progress_offers, 1)
        self.assertEqual(branch.progress, "Flight times retrieved.")

    def test_unheard_original_publication_remains_guarded_after_later_closed_sources(self):
        reading = Reading("D3", "D5")
        original = snapshot()
        old_item = replace(original, item_attribution=Attribution("A", "D3", 0))
        reading.hand(
            "D3",
            *response_opened(original),
            tagged(message("Earlier A.", item_id="oldA"), old_item),
        )
        newer = later_shared_owner()
        reading.hand("D5", *response_opened(newer))
        reading.hand("D3", tagged(completed("resp3"), original))
        for number in range(40):
            did, response = f"X{number}", f"xresp{number}"
            value = snapshot(did, response, bindings=[])
            reading.hand(
                did,
                *response_opened(value),
                tagged(completed(response), value),
            )
        reader, note = reading.reader, reading.reader.worknote
        self.assertNotIn("D3", reader.ended)
        self.assertIn("D3", reader.ownership.owners)
        self.assertIn("resp3", reader.ownership.frames)
        reading.hand(
            "D3",
            *response_opened(original),
            tagged(message("Earlier A.", item_id="oldA"), old_item),
            tagged(completed("resp3"), original),
        )
        self.assertEqual(reading.calls("ready"), [("D3", "Earlier A.")])
        self.assertEqual(note.entries["D3"].ready, 1)
        self.assertEqual(reader.ownership.current_transport("A"), "D5")
        note.said("D3", attribution=Attribution("A", "D3", 0), item_id="oldA")
        self.assertNotIn("D3", reader.ownership.owners)
        self.assertNotIn("resp3", reader.ownership.frames)

    def test_already_published_a_and_b_keep_independent_readiness_across_partial_move(self):
        reading = Reading("D3", "D4")
        reader, note = reading.reader, reading.reader.worknote
        initial = snapshot()
        reading.hand("D3", *response_opened(initial))
        moved = snapshot("D4", "resp4", bindings=[Binding("A", "D4", 1)])
        reading.hand("D4", *response_opened(moved))
        reading.hand(
            "D3",
            tagged(
                message("Earlier A progress.", phase="commentary", item_id="progress-a"),
                replace(initial, item_attribution=Attribution("A", "D3", 0)),
            ),
            tagged(
                message("Current B progress.", phase="commentary", item_id="progress-b"),
                replace(initial, item_attribution=Attribution("B", "D3", 0)),
            ),
        )
        reading.hand(
            "D3",
            tagged(
                message("Earlier A result.", item_id="a"), replace(initial, item_attribution=Attribution("A", "D3", 0))
            ),
        )
        reading.hand(
            "D3",
            tagged(message("B result.", item_id="b"), replace(initial, item_attribution=Attribution("B", "D3", 0))),
        )
        self.assertEqual(note.entries["D3"].ready, 2)
        note.said("D3", attribution=Attribution("A", "D3", 0), item_id="a")
        self.assertEqual(note.entries["D3"].ready, 1)
        self.assertEqual(note.branches["B"].ready, 1)
        self.assertEqual(reader.ownership.current_transport("A"), "D4")
        self.assertEqual(reader.ownership.current_transport("B"), "D3")
        self.assertEqual(reader.ownership.attribution("resp3", "a"), Attribution("A", "D3", 0))
        self.assertEqual(reading.calls("ready"), [("D3", "Earlier A result."), ("D3", "B result.")])
        self.assertEqual(reading.calls("progress"), [("D3", "Current B progress.")])

    def test_old_closing_app_frame_does_not_close_its_newer_response(self):
        for restored in (False, True):
            with self.subTest(restored=restored):
                reading = Reading("D3")
                original = snapshot()
                reading.hand("D3", *response_opened(original))
                if not restored:
                    app = replace(original, item_attribution=Attribution("A", "D3", 0))
                    backend = replace(original, item_attribution=Attribution("B", "D3", 0))
                    reading.hand(
                        "D3",
                        tagged(function_call("read", "call-a"), app),
                        tagged(mcp_started("lookup", "read", "old-backend"), backend),
                    )
                reading.hand("D3", *response_opened(replace(original, response_id="resp4")))
                terminal = tagged(completed("resp3"), original)
                if restored:
                    reading.reader.restore_terminal("D3", terminal)
                else:
                    result = tagged(mcp_call("lookup", "read", "old-backend"), backend)
                    reading.hand("D3", result, terminal)
                self.assertEqual(reading.reader.open["D3"].response.id, "resp4")
                self.assertFalse(reading.reader.open["D3"].waits)
                self.assertTrue(reading.reader.responses["resp3"].ended)
                self.assertFalse(reading.reader.responses["resp4"].ended)
                self.assertEqual(reading.notices(), [])

    def test_single_branch_completion_distinguishes_transferred_work_from_a_missing_answer(self):
        cases = {
            "empty": OwnerState(),
            "still active": OwnerState(("A",), pending=True),
            "failed": OwnerState(("A",), settled=("A",), failed=("A",)),
            "cancelled": OwnerState(("A",), settled=("A",)),
            "transfer pending": OwnerState(("A",), pending=True, successors=("D2",)),
            "transferred": OwnerState(("A",), transferred=True, successors=("D2",)),
        }
        opening = snapshot("D1", "r1", bindings=[Binding("A", "D1", 0)])
        for case, state in cases.items():
            for replay in (False, True):
                with self.subTest(case=case, replay=replay):
                    reading = Reading("D1")
                    self.addCleanup(reading.reader.close)
                    bindings = (Binding("A", "D2", 1),) if case.startswith("transfer") else opening.bindings
                    value = replace(opening, owner_revision=2, bindings=bindings, state=state)
                    terminal = tagged(completed("r1"), value)
                    reading.hand("D1", *response_opened(opening))
                    if replay:
                        reading.reader.restore_work_provenance("D1", terminal)
                        reading.reader.restore_terminal("D1", terminal)
                    else:
                        reading.hand("D1", terminal)
                    self.assertEqual(reading.endings(), {"D1": "handed_over" if case == "transferred" else "late"})
                    self.assertEqual(len(reading.notices()), int(not replay and case != "transferred"))
                    self.assertEqual(reading.calls("ready"), [])
                    self.assertEqual(reading.calls("handed_over"), [])

    def test_a_failed_control_does_not_report_a_failure_on_transferred_work(self):
        first = snapshot("D1", "r1", bindings=[Binding("A", "D1", 0)])
        transfer = replace(
            first,
            owner_revision=2,
            bindings=(Binding("A", "D2", 1),),
            state=OwnerState(("A",), transferred=True, successors=("D2",)),
        )
        second = snapshot("D2", "r2", bindings=[Binding("A", "D2", 1), Binding("B", "D2", 0)])
        finished = replace(
            second,
            owner_revision=2,
            state=OwnerState(("A", "B"), settled=("A", "B"), failed=("A",)),
        )
        for reported in (False, True):
            with self.subTest(reported=reported):
                reading = Reading("D1", "D2")
                self.addCleanup(reading.reader.close)
                reading.hand("D1", *response_opened(first))
                if reported:
                    reading.hand("D1", tagged(message("Stop unconfirmed."), replace(first, source_item=True)))
                reading.hand("D1", tagged(failed("r1"), transfer))
                reading.hand("D2", *response_opened(second), tagged(failed("r2"), finished))

                self.assertEqual(reading.endings(), {"D1": "failed", "D2": "failed"})
                expected = ["D2"] if reported else ["D1", "D2"]
                self.assertEqual([source for source, _ in reading.calls("notice")], expected)

    def test_an_old_or_duplicate_created_event_cannot_reopen_a_finished_source(self):
        reading = Reading("D3")
        settled = snapshot(state=OwnerState(("A", "B"), answered=True, settled=("A", "B")))
        reading.hand(
            "D3",
            *response_opened(settled),
            tagged(completed("resp3"), settled),
        )
        reading.hand("D3", tagged(created("resp3"), settled))
        self.assertNotIn("D3", reading.reader.open)
        self.assertIn("D3", reading.reader.ended)
