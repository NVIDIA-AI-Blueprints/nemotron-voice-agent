# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

"""Private host provenance survives JSON while business data and historical attribution stay distinct."""

import json
import unittest
from copy import deepcopy
from dataclasses import FrozenInstanceError

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.work_provenance import (
    Attribution,
    Binding,
    OwnerSettlement,
    OwnerState,
    Provenance,
    decode_provenance,
    encode_provenance,
)
from nemotron_voice_agent.pipecat.shared.delegation_contract import WORK_PROVENANCE_KEY, strip_provenance


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.value = Provenance(
            "conversation",
            "response_3",
            "D3",
            3,
            (Binding("branch_A", "D4", 1), Binding("branch_B", "D3", 0, predecessors=("branch_A",))),
            OwnerState(("branch_A", "branch_B"), pending=True, successors=("D4",)),
            Attribution("branch_A", "D3", 0),
            (OwnerSettlement("D1", 1, "handed_over", OwnerState()),),
        )

    def test_json_roundtrip_preserves_old_item_owner_separate_from_new_binding(self):
        event = {"type": "response.output_item.done", WORK_PROVENANCE_KEY: encode_provenance(self.value)}
        decoded = decode_provenance(json.loads(json.dumps(event)))
        self.assertEqual(decoded, self.value)
        self.assertEqual((decoded.item_attribution.owner_ref, decoded.bindings[0].owner_ref), ("D3", "D4"))
        with self.assertRaises(FrozenInstanceError):
            decoded.owner_ref = "D5"

    def test_public_strip_is_top_level_only_and_never_mutates_the_journal(self):
        business = {WORK_PROVENANCE_KEY: {"version": 1, "claim": "not host authority"}}
        event = {"type": "response.output_item.done", "item": {"output": json.dumps(business)}}
        original = deepcopy(event)
        self.assertIsNone(decode_provenance(event))
        event[WORK_PROVENANCE_KEY] = encode_provenance(self.value)
        self.assertEqual(strip_provenance(event), original)
        self.assertIn(WORK_PROVENANCE_KEY, event)
        self.assertEqual(json.loads(event["item"]["output"]), business)

    def test_strict_primitives_and_unknown_fields_cannot_be_ownership_facts(self):
        raw = encode_provenance(self.value)
        mutations = [
            ("version", True),
            ("version", 2.0),
            ("version", 1),
            ("owner_revision", True),
            ("owner_revision", 1.0),
            ("owner_revision", -1),
            ("owner_ref", ""),
            ("response_id", None),
            ("bindings", {}),
            ("unknown", "foreign"),
        ]
        for key, value in mutations:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                decode_provenance({WORK_PROVENANCE_KEY: {**raw, key: value}})
        for value in (0, 1, "false", None):
            altered = deepcopy(raw)
            altered["state"]["pending"] = value
            with self.subTest(pending=value), self.assertRaises(ValueError):
                decode_provenance({WORK_PROVENANCE_KEY: altered})

    def test_duplicate_identities_and_conflicting_outcomes_are_rejected(self):
        raw = encode_provenance(self.value)
        for path in (("bindings",), ("owner_settlements",), ("state", "branches")):
            altered = deepcopy(raw)
            values = altered[path[0]] if len(path) == 1 else altered[path[0]][path[1]]
            values.append(deepcopy(values[0]))
            with self.subTest(path=path), self.assertRaises(ValueError):
                decode_provenance({WORK_PROVENANCE_KEY: altered})
        for changes in (
            {"answered": True},
            {"pending": False, "transferred": True, "successors": []},
            {"failed": ["unknown_branch"]},
        ):
            altered = {**raw, "state": {**raw["state"], **changes}}
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                decode_provenance({WORK_PROVENANCE_KEY: altered})
