# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

"""The cafe demo tools that the delegation core runs as server tools."""

import asyncio
import json
import unittest

from nemotron_voice_agent.core.delegation.backend.tools.cafe.tools import (
    CafeTools,
)
from nemotron_voice_agent.core.delegation.items import message_text
from nemotron_voice_agent.core.work_provenance import decode_provenance
from tests.unit.pipecat.delegation_core.helpers import (
    IMCase,
    ScriptedProvider,
    a_round,
    adapter,
    ask,
    call_events,
    call_round,
    items_of,
    read_all,
    text_round,
)


class CafeToolTests(unittest.IsolatedAsyncioTestCase):
    async def run_tool(self, tools, call_id, name, **arguments):
        return json.loads(await tools.execute(call_id, name, json.dumps(arguments)))

    async def test_a_bad_call_is_an_error_and_cannot_poison_the_cart(self):
        tools = CafeTools()
        for call_id, name, arguments in (
            ("b0", "manage_cart", {"action": "add", "item_id": "nope"}),
            ("b1", "manage_cart", {"action": "add", "item_id": None}),
            ("b2", "manage_cart", {"action": "remove", "line_id": "line_99"}),
            ("b3", "manage_cart", {"action": "update_quantity"}),
            ("b4", "nope", {}),
        ):
            with self.subTest(name=name, arguments=arguments):
                self.assertEqual((await self.run_tool(tools, call_id, name, **arguments))["status"], "error")
        self.assertEqual(json.loads(await tools.execute("b5", "manage_cart", "not json"))["status"], "error")
        added = await self.run_tool(tools, "a", "manage_cart", action="add", item_id="lat", size="huge", quantity="x")
        line = added["cart"]["lines"][0]
        self.assertEqual((line["size"], line["quantity"]), ("medium", 1))
        cart = await self.run_tool(tools, "v", "manage_cart", action="view")
        self.assertEqual(cart["cart"]["item_count"], 1)
        self.assertEqual(cart["cart"], added["cart"])
        for call_id, options in (
            ("u1", {"size": "large", "modifiers": ["unknown"]}),
            ("u2", {"size": "unknown", "modifiers": ["oat_milk"]}),
            ("u3", {}),
        ):
            with self.subTest(options=options):
                failed = await self.run_tool(
                    tools, call_id, "manage_cart", action="update_options", line_id=line["line_id"], **options
                )
                self.assertEqual(failed["status"], "error")
                self.assertEqual(tools.snapshot(), added["cart"])

    async def test_the_menu_filters_and_the_total_adds_size_and_tax(self):
        tools = CafeTools()
        menu = await self.run_tool(tools, "m", "get_menu", query=None, category=None)
        espresso = menu["items"][0]
        self.assertEqual((menu["currency"], espresso["id"]), ("USD", "esp"))
        self.assertEqual(espresso["prices_by_size"], {"small": "$3.00", "medium": "$3.50", "large": "$4.00"})
        tea = await self.run_tool(tools, "t", "get_menu", category="tea")
        self.assertEqual([item["name"] for item in tea["items"]], ["Matcha Latte", "Earl Grey"])
        snacks = await self.run_tool(tools, "s", "get_menu", category="snack")
        self.assertEqual(([item["id"] for item in snacks["items"]], snacks["item_count"]), (["crs", "bmf", "avt"], 3))
        added = await self.run_tool(
            tools, "1", "manage_cart", action="add", item_id="lat", quantity=2, size="large", modifiers=["oat_milk"]
        )
        cart = added["cart"]
        self.assertEqual((cart["subtotal"], cart["tax"], cart["total"]), (12.5, 1.06, 13.56))
        original = cart["lines"][0]
        self.assertEqual(added["added_line"], original)
        line_id = original["line_id"]
        for call_id, options, expected in (
            ("2", {"size": "small"}, ("small", ["oat_milk"], 11.39)),
            ("3", {"modifiers": ["extra_shot"]}, ("small", ["extra_shot"], 11.94)),
            ("4", {"size": "medium", "modifiers": []}, ("medium", [], 10.85)),
        ):
            with self.subTest(options=options):
                updated = await self.run_tool(
                    tools, call_id, "manage_cart", action="update_options", line_id=line_id, **options
                )
                self.assertEqual(updated["status"], "updated")
                [line] = updated["cart"]["lines"]
                self.assertEqual((line["line_id"], line["item_id"], line["quantity"]), (line_id, "lat", 2))
                self.assertEqual((line["size"], line["modifiers"], updated["cart"]["total"]), expected)
        another = await self.run_tool(tools, "5", "manage_cart", action="add", item_id="lat")
        line = another["added_line"]
        self.assertEqual(line, another["cart"]["lines"][1])
        self.assertEqual((line["size"], line["quantity"], line["line_total"]), ("medium", 1, 5.0))
        self.assertEqual((another["cart"]["item_count"], another["cart"]), (3, tools.snapshot()))

    async def test_an_order_requires_explicit_approval_and_runs_once(self):
        tools = CafeTools()
        added = await self.run_tool(tools, "add", "manage_cart", action="add", item_id="esp", quantity=2)
        repeated_add = await self.run_tool(tools, "add", "manage_cart", action="add", item_id="esp", quantity=2)
        self.assertEqual((repeated_add, tools.snapshot()), (added, added["cart"]))
        status = await self.run_tool(tools, "before", "manage_cart", action="order_status")
        self.assertEqual(status, {"action": "order_status", "order": None})
        self.assertEqual((tools.last_order, tools.snapshot()), (None, added["cart"]))

        for call_id, options in (
            ("unconfirmed", {"confirmed": False}),
            ("missing", {}),
            ("string", {"confirmed": "true"}),
        ):
            refused = await self.run_tool(tools, call_id, "place_order", customer_name="Sam", **options)
            self.assertEqual(refused["status"], "error")
            self.assertEqual((tools.last_order, tools.snapshot()), (None, added["cart"]))

        placed = await self.run_tool(tools, "place", "place_order", customer_name="Sam", confirmed=True)
        self.assertEqual((placed["status"], placed["cart"]["item_count"]), ("confirmed", 0))
        order = placed["order"]
        self.assertEqual((order["order_id"], order["customer_name"], order["total"]), ("BB-42", "Sam", 7.6))
        self.assertEqual(order["lines"], added["cart"]["lines"])

        empty = await self.run_tool(tools, "empty", "place_order", customer_name="Sam", confirmed=True)
        self.assertEqual(empty["status"], "error")

        next_cart = await self.run_tool(tools, "another", "manage_cart", action="add", item_id="bmf")
        replayed = await self.run_tool(tools, "place", "place_order", customer_name="Sam", confirmed=True)
        status = await self.run_tool(tools, "after", "manage_cart", action="order_status")
        self.assertEqual(replayed, placed)
        self.assertEqual(status, {"action": "order_status", "order": order})
        self.assertEqual((tools.last_order, tools.snapshot()), (order, next_cart["cart"]))


class CafeOrderTests(IMCase):
    async def test_checkout_preserves_an_explicit_structured_reply_format(self):
        tools = CafeTools()
        expected = '{"order_id":"BB-42","total":3.8}'
        worker = ScriptedProvider(
            call_round("manage_cart", {"action": "add", "item_id": "bmf"}, "add"),
            call_round("place_order", {"customer_name": "guest", "confirmed": True}, "place"),
            text_round(expected),
        )
        im = self.session(adapter(worker, tools=[tools]))
        events = await self.request(
            im,
            "Add a blueberry muffin and place my order.",
            "D1",
            settings={"text": {"format": {"type": "json_object"}}},
        )
        [answer] = items_of(events, "message")
        self.assertEqual(message_text(answer), expected)
        self.assertEqual(json.loads(tools.by_call["place"])["order"]["order_id"], "BB-42")

    async def test_checkout_publishes_the_tools_receipt_as_the_authoritative_answer(self):
        tools = CafeTools()
        worker = ScriptedProvider(
            call_round("manage_cart", {"action": "add", "item_id": "bmf"}, "add"),
            a_round(
                call_events("manage_cart", {"action": "order_status"}, call_id="status"),
                call_events("place_order", {"customer_name": "guest", "confirmed": True}, call_id="place", index=1),
            ),
            text_round("Your order BB-999 hasn't been placed and the total is $30.00."),
        )
        im = self.session(adapter(worker, tools=[tools]))
        confirmed = await self.request(
            im, "I want a blueberry muffin. If you haven't placed the order yet, please place it now.", "D1"
        )
        [answer] = items_of(confirmed, "message")
        [publication] = [
            event for event in confirmed if event["type"] == "response.output_item.done" and event["item"] == answer
        ]
        attribution = decode_provenance(publication).item_attribution
        self.assertTrue(attribution.verbatim)
        self.assertTrue(attribution.committed)
        self.assertEqual(json.loads(tools.by_call["status"]), {"action": "order_status", "order": None})
        receipt = json.loads(tools.by_call["place"])
        self.assertEqual((receipt["status"], receipt["order"]), ("confirmed", tools.last_order))
        self.assertEqual(worker.opened, 2)
        self.assertEqual(receipt["order"]["order_id"], "BB-42")
        self.assertIn("B B 42", message_text(answer))
        self.assertIn(f"${receipt['order']['total']:.2f}", message_text(answer))
        self.assertNotIn("BB-999", message_text(answer))
        self.assertNotIn("$30.00", message_text(answer))

    async def test_checkout_receipt_does_not_end_work_requested_after_checkout(self):
        tools = CafeTools()
        worker = ScriptedProvider(
            call_round("manage_cart", {"action": "add", "item_id": "bmf"}, "add"),
            call_round("place_order", {"customer_name": "guest", "confirmed": True, "continue_work": True}, "place"),
            call_round("manage_cart", {"action": "add", "item_id": "lat"}, "next-cart"),
            text_round("I added a latte to the new cart."),
        )
        im = self.session(adapter(worker, tools=[tools]))
        events = await self.request(im, "Add a muffin, place that order, then add a latte to a new cart.", "D1")
        published = [
            event
            for event in events
            if event["type"] == "response.output_item.done" and event["item"]["type"] == "message"
        ]
        receipt, answer = published
        self.assertTrue(decode_provenance(receipt).item_attribution.committed)
        self.assertFalse(decode_provenance(answer).item_attribution.committed)
        [task] = im.ledger.tasks.values()
        self.assertEqual(task.committed_receipt_item_ids, [receipt["item"]["id"]])
        self.assertEqual(task.published_answer_item_id, answer["item"]["id"])
        self.assertIn("B B 42", message_text(receipt["item"]))
        self.assertEqual(message_text(answer["item"]), "I added a latte to the new cart.")
        self.assertEqual(tools.last_order["order_id"], "BB-42")
        self.assertEqual(tools.last_order["lines"][0]["item_id"], "bmf")
        self.assertEqual(tools.snapshot()["lines"][0]["item_id"], "lat")

    async def test_checkout_receipt_survives_new_caller_input_before_the_worker_finishes(self):
        class ObservedCheckout(CafeTools):
            def __init__(self):
                super().__init__()
                self.checkout_completed = asyncio.Event()

            def place_order(self, args):
                outcome = super().place_order(args)
                self.checkout_completed.set()
                return outcome

        for confirmed in (True, False):
            with self.subTest(confirmed=confirmed):
                tools = ObservedCheckout()
                followup_answer = "We open at eight."
                worker = ScriptedProvider(
                    call_round("manage_cart", {"action": "add", "item_id": "bmf"}, "add"),
                    call_round("place_order", {"customer_name": "guest", "confirmed": confirmed}, "place"),
                    text_round(json.dumps({"speak": followup_answer, "display": None})),
                )
                im = self.session(adapter(worker, tools=[tools]))
                first = im.admit(ask("Add a muffin and place my order."), delegation_id="D1")
                await asyncio.wait_for(tools.checkout_completed.wait(), 2)
                second = im.admit(ask("What time do you open?"), delegation_id="D2")
                await self.until(lambda im=im: bool(im.ledger.steerings), "follow-up steering", timeout=2)
                first_events, second_events = await asyncio.gather(read_all(first.stream), read_all(second.stream))
                messages = [
                    event
                    for event in [*first_events, *second_events]
                    if event.get("type") == "response.output_item.done" and event["item"]["type"] == "message"
                ]
                receipts = [event for event in messages if decode_provenance(event).item_attribution.verbatim]
                self.assertEqual(len(receipts), int(confirmed))
                if confirmed:
                    self.assertEqual(tools.last_order["order_id"], "BB-42")
                    self.assertIn("B B 42", message_text(receipts[0]["item"]))
                    self.assertEqual(json.loads(tools.by_call["place"])["status"], "confirmed")
                else:
                    self.assertIsNone(tools.last_order)
                    self.assertEqual(json.loads(tools.by_call["place"])["status"], "error")
                [followup] = items_of(second_events, "message")
                self.assertEqual(json.loads(message_text(followup))["speak"], followup_answer)
