# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D107

"""Private host ownership survives replay without entering the public Live wire."""

import json
import unittest
from copy import deepcopy
from unittest import mock

from nemotron_voice_agent.core.delegation_contract import WORK_STATUS_EVENT, WORK_STATUS_REVISION
from nemotron_voice_agent.core.live.protocol import ProtocolError
from nemotron_voice_agent.core.live.server_delegation.passthrough import (
    BackendEventRelay,
    ClientRoutes,
    ServerDelegation,
    sanitize_response_event,
)
from nemotron_voice_agent.core.live.server_delegation.retention import DUPLICATE, DeliveryMailbox
from nemotron_voice_agent.core.live.server_delegation.sender import Request
from nemotron_voice_agent.core.work_provenance import Attribution, Binding, OwnerState, Provenance, encode_provenance
from tests.unit.pipecat.live_helpers import Stream, response

PRIVATE = "_nva_work"
ANSWER = {
    "id": "answer-b",
    "type": "message",
    "status": "completed",
    "role": "assistant",
    "phase": "final_answer",
    "content": [{"type": "output_text", "text": "The second result is ready."}],
}
CALL = {
    "id": "item-a",
    "type": "function_call",
    "call_id": "original-call-a",
    "name": "read_options",
    "arguments": "{}",
}


def provenance(response_id="response-1"):
    """Use separate canonical-owner and outer transport identities, as legacy late frames do."""
    return {
        "extension": "opaque to the gateway",
        "response_id": response_id,
        "owner_ref": "canonical-owner",
        "owner_revision": 0,
    }


def tagged(events):
    """Copy actual response-shaped events, retaining private facts outside their output items."""
    return [{**deepcopy(event), PRIVATE: provenance()} for event in events]


def status(revision, state):
    """Report revisions independently of the producer's private task state."""
    return {
        "type": WORK_STATUS_EVENT,
        "response_id": "response-1",
        WORK_STATUS_REVISION: revision,
        PRIVATE: {**provenance(), "state": state},
    }


class View:
    def __init__(self):
        self.events = []

    async def emit_paced(self, kind, *, before_publish=None, **fields):
        if before_publish is not None and not before_publish():
            return False
        self.events.append({"type": kind, **deepcopy(fields)})
        return True


class Core:
    def __init__(self):
        self.pending = []

    async def set_attachment(self, conversation_id, attached):
        return {"attached": attached, "pending_calls": list(self.pending)}


class BasicListener:
    def __init__(self):
        self.seen = []

    def on_delegation_event(self, delegation_id, event):
        self.seen.append(("event", delegation_id, deepcopy(event)))

    def on_delegation_lost(self, delegation_id):
        self.seen.append(("lost", delegation_id))


class Listener(BasicListener):
    def __init__(self):
        super().__init__()
        self.restored = []

    def on_delegation_replay(self, delegation_id, event, *, stream_lost, has_app_calls):
        self.restored.append((delegation_id, deepcopy(event), stream_lost, has_app_calls))
        # A consumer cannot corrupt the canonical journal while taking a private snapshot.
        event[PRIVATE]["owner_ref"] = "consumer-local-copy"
        return event["type"] == "response.completed" or (event.get("item") or {}).get("type") == "message"


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.core, self.view, self.listener = Core(), View(), Listener()
        self.delegation = ServerDelegation(self.core)
        self.delegation.conversation = "conversation"
        self.delegation.view = self.view
        self.delegation.routes = ClientRoutes(lambda *args, **kwargs: None)
        self.delegation.relay = BackendEventRelay(self.view, self.delegation.routes)
        self.delegation.retain_attachments()
        self.delegation.listen(self.listener)

    async def test_live_read_shares_private_facts_and_only_relays_each_public_event_once(self):
        request = Request([], "transport-different-from-core", 0, False)
        request.returned.set()
        business = json.dumps({PRIVATE: {"owner_ref": "business-not-host"}, "value": 3})
        result = {**ANSWER, "content": [{"type": "output_text", "text": business}]}
        ordinary = response("response-1", result)
        created, answer, terminal = tagged(ordinary)
        queued, running = status(1, "queued"), status(2, "running")
        repeated = {**deepcopy(answer), "sequence_number": 3}
        await self.delegation._read(request, Stream([created, queued, running, answer, repeated, terminal]), None)
        self.assertEqual([row[2] for row in self.listener.seen], [created, queued, running, answer, terminal])
        entries = [entry.event for entry in self.delegation.mailbox.entries]
        retained = (created, running, answer, terminal)
        self.assertEqual([row["type"] for row in entries], [row["type"] for row in retained])
        self.assertEqual([row[PRIVATE] for row in entries], [row[PRIVATE] for row in retained])
        self.assertEqual([row["event"] for row in self.view.events], [sanitize_response_event(row) for row in ordinary])
        self.assertEqual(sum(row["event"].get("item") == result for row in self.view.events), 1)
        self.assertTrue(all(PRIVATE not in row["event"] for row in self.view.events))
        self.assertTrue(all(row["delegation_id"] == request.delegation_id for row in self.view.events))

        before = deepcopy(entries)
        self.listener.seen.clear()
        self.view.events.clear()
        await self.delegation.resume_attachment()
        self.assertEqual(self.listener.restored, [(request.delegation_id, event, False, False) for event in before])
        self.assertEqual(self.listener.seen, [("event", request.delegation_id, event) for event in before[:2]])
        self.assertEqual([entry.event for entry in self.delegation.mailbox.entries], before)
        self.assertEqual(self.view.events, [])

    async def test_no_private_restore_callback_is_required_of_a_legacy_listener(self):
        listener = BasicListener()
        self.delegation.listen(listener)
        events = tagged(response("response-1", ANSWER))
        for event in events:
            self.delegation.mailbox.record("transport", event).forwarded = True
        await self.delegation.resume_attachment()
        entries = self.delegation.mailbox.entries
        self.assertEqual(listener.seen, [("event", "transport", entry.event) for entry in (entries[0], entries[-1])])

    async def test_never_forwarded_events_keep_their_first_normal_metadata_processing(self):
        events = tagged(response("response-1", ANSWER))
        for event in events:
            self.delegation.mailbox.record("transport", event)
        retained = deepcopy([entry.event for entry in self.delegation.mailbox.entries])
        await self.delegation.resume_attachment()
        self.assertEqual(self.listener.restored, [], "new events must not first be classified as quiet old replay")
        self.assertEqual([row[2] for row in self.listener.seen if row[0] == "event"], retained)

    async def test_a_revalidated_never_emitted_call_strips_only_its_public_copy(self):
        raw = tagged(response("response-1", CALL))[1]
        self.delegation.mailbox.record("transport", raw)
        self.delegation.relay.remember("transport", raw)
        self.core.pending = [CALL["call_id"]]
        before = deepcopy(self.delegation.mailbox.entries[0].event)
        await self.delegation.relay_pending_calls({})
        await self.delegation.relay_pending_calls({})
        self.assertEqual(len(self.view.events), 1)
        self.assertNotIn(PRIVATE, self.view.events[0]["event"])
        self.assertEqual(self.view.events[0]["event"]["item"], CALL)
        self.assertEqual(self.delegation.mailbox.entries[0].event, before)
        self.assertEqual(self.delegation.mailbox.emitted, {CALL["call_id"]})


class JournalTests(unittest.TestCase):
    def test_snapshot_retains_a_committed_receipt_alongside_the_final_answer(self):
        mailbox = DeliveryMailbox()
        receipt = {
            **ANSWER,
            "id": "receipt",
            "phase": "commentary",
            "content": [{"type": "output_text", "text": "Order B B 42 was placed."}],
        }
        progress = {**receipt, "id": "progress"}
        malformed = {**receipt, "id": "unknown"}
        _, progress_event, malformed_event, receipt_event, answer_event = response(
            "response-1", progress, malformed, receipt, ANSWER, end=None
        )
        receipt_event[PRIVATE] = encode_provenance(
            Provenance(
                "conversation",
                "response-1",
                "canonical-owner",
                0,
                (Binding("branch", "canonical-owner", 0),),
                OwnerState(("branch",), pending=True),
                Attribution("branch", "canonical-owner", 0, committed=True),
            )
        )
        malformed_event[PRIVATE] = {"item_attribution": {"committed": True}}
        mailbox.record("transport", progress_event, response_id="response-1")
        mailbox.record("transport", malformed_event, response_id="response-1")
        mailbox.record("transport", receipt_event, response_id="response-1").forwarded = True
        mailbox.record("transport", answer_event, response_id="response-1")
        self.assertEqual(
            mailbox.snapshot(),
            {
                "results": [
                    {"id": "receipt", "text": "Order B B 42 was placed.", "presentation": "uncertain"},
                    {"id": "answer-b", "text": "The second result is ready.", "presentation": "never_forwarded"},
                ],
                "unclear_calls": [],
            },
        )

    def test_status_eviction_compacts_only_an_adjacent_matching_submission(self):
        retention = "nemotron_voice_agent.core.live.server_delegation.retention"
        for separated in (False, True):
            with self.subTest(separated=separated), mock.patch(f"{retention}.MAX_ITEMS", 2 + separated):
                mailbox = DeliveryMailbox()
                submitted = mailbox.record_request("request", "submitted", "first")
                header = mailbox.record("first", response("response-1", ANSWER)[0]) if separated else None
                mailbox.record("second", status(1, "running"))
                accepted = mailbox.record_request("request", "accepted", "first")
                self.assertEqual(mailbox.entries, [submitted, header, accepted] if separated else [accepted])
                self.assertEqual(mailbox.bytes, sum(mailbox._size(entry) for entry in mailbox.entries))

    def test_new_task_state_and_then_an_ordinary_event_replace_the_private_snapshot(self):
        mailbox = DeliveryMailbox()
        queued, running = status(1, "queued"), status(2, "running")
        completed = tagged(response("response-1", ANSWER))[-1]
        completed[WORK_STATUS_REVISION] = 3
        self.assertNotIn(WORK_STATUS_REVISION, sanitize_response_event(completed))
        retention = "nemotron_voice_agent.core.live.server_delegation.retention"
        with mock.patch(f"{retention}.MAX_ITEMS", 1):
            mailbox.record("transport", queued)
            prior_bytes = mailbox.bytes
            with mock.patch(f"{retention}.MAX_BYTES", prior_bytes + 20):
                self.assertIsNone(mailbox.record("transport", status(2, "x" * 100)))
                self.assertEqual([entry.event for entry in mailbox.replay()], [queued])
                self.assertEqual(mailbox.bytes, prior_bytes)
                self.assertEqual(mailbox.record("transport", queued), DUPLICATE)
                self.assertIsNotNone(mailbox.record("transport", running))
            self.assertEqual([entry.event for entry in mailbox.replay()], [running])
            mailbox.record("transport", queued)
            self.assertEqual([entry.event for entry in mailbox.replay()], [running])
            mailbox.record("transport", completed)
            self.assertIsNone(mailbox.record("other", running))
        self.assertEqual(
            [(entry.event["type"], entry.event[WORK_STATUS_REVISION]) for entry in mailbox.replay()],
            [(completed["type"], completed[WORK_STATUS_REVISION])],
        )
        self.assertFalse(mailbox.exhausted)

        mailbox = DeliveryMailbox()
        with mock.patch(f"{retention}.MAX_ITEMS", 1):
            mailbox.record("old", running)
            self.assertIsNotNone(mailbox.record("transport", completed))
        self.assertEqual([entry.event["type"] for entry in mailbox.replay()], [completed["type"]])

    def test_private_metadata_consumes_the_existing_journal_byte_budget(self):
        raw = tagged(response("response-1", ANSWER))[1]
        size = len(json.dumps(raw, ensure_ascii=False).encode())
        mailbox = DeliveryMailbox()
        with (
            mock.patch("nemotron_voice_agent.core.live.server_delegation.retention.MAX_BYTES", size - 1),
            self.assertRaises(ProtocolError),
        ):
            mailbox.record("transport", raw)
        self.assertEqual((mailbox.entries, mailbox.bytes), ([], 0))
        self.assertTrue(mailbox.exhausted)
        mailbox.mark_emitted("after-overflow")
        self.assertNotIn("after-overflow", mailbox.emitted)
        with self.assertRaises(ProtocolError):
            mailbox.record("transport", raw)
        mailbox = DeliveryMailbox()
        entry = mailbox.record("transport", raw)
        self.assertEqual(mailbox.bytes, size)
        self.assertEqual(entry.event[PRIVATE], raw[PRIVATE])
        self.assertNotIn(PRIVATE, json.dumps(mailbox.snapshot()))
        self.assertEqual(mailbox.record("transport", deepcopy(raw)), DUPLICATE)
        self.assertEqual(len(mailbox.entries), 1)

        revised = deepcopy(raw)
        revised[PRIVATE]["owner_revision"] += 1
        self.assertEqual(mailbox.record("transport", revised), DUPLICATE)

        header = tagged(response("response-1", ANSWER))[0]
        mailbox.record("transport", header)
        revised_header = deepcopy(header)
        revised_header[PRIVATE]["owner_revision"] += 1
        updated = mailbox.record("transport", revised_header)
        self.assertEqual(updated.event[PRIVATE], revised_header[PRIVATE])

        legacy = response("response-1", ANSWER)[1]
        self.assertNotEqual(mailbox.record("legacy", legacy, response_id="one"), DUPLICATE)
        self.assertNotEqual(mailbox.record("legacy", legacy, response_id="two"), DUPLICATE)
        self.assertEqual(mailbox.record("legacy", legacy, response_id="two"), DUPLICATE)
