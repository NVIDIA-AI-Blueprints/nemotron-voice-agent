# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

"""The cafe demo tools that the delegation core runs as server tools."""

import json
import unittest

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.port import (
    PlayedResult,
    ToolCallContext,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.tools.cafe.tools import (
    CafeTools,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.work_provenance import decode_provenance
from tests.unit.pipecat.delegation_core.helpers import (
    IMCase,
    ScriptedProvider,
    adapter,
    call_round,
    items_of,
    text_round,
)


class CafeToolTests(unittest.IsolatedAsyncioTestCase):
    async def run_tool(self, tools, call_id, name, *, context=None, **arguments):
        return json.loads(await tools.execute_with_context(call_id, name, json.dumps(arguments), context))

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

    async def test_an_order_needs_confirmation_and_runs_once(self):
        tools = CafeTools()
        await self.run_tool(tools, "a", "manage_cart", context=ToolCallContext("add", 1), action="add", item_id="esp")
        await self.run_tool(tools, "a", "manage_cart", action="add", item_id="esp")
        self.assertEqual(tools.snapshot()["item_count"], 1)
        summary = "One medium espresso comes to $3.80. Ready to order?"
        await self.run_tool(tools, "v", "manage_cart", context=ToolCallContext("preview", 1), action="view")
        old_view = PlayedResult("preview", "older", 2, summary)
        preview = ToolCallContext("preview", 3, (old_view,), frozenset({"older"}))
        pending = await self.run_tool(tools, "b", "place_order", context=preview, customer_name="Sam", confirmed=False)
        self.assertEqual((pending["status"], tools.last_order), ("needs_confirmation", None))

        await self.run_tool(tools, "v2", "manage_cart", context=ToolCallContext("view", 3), action="view")
        repeated = ToolCallContext("preview", 3, prior_publications=frozenset({"older", "proposal"}))
        await self.run_tool(tools, "b2", "place_order", context=repeated, customer_name="Sam", confirmed=False)
        await self.run_tool(tools, "b3", "place_order", customer_name="Sam", confirmed=False)
        for index, context in enumerate(
            (
                None,
                preview,
                ToolCallContext("checkout", 5),
                ToolCallContext("checkout", 5, (old_view,)),
                ToolCallContext("checkout", 5, (PlayedResult("add", "add_confirmation", 4, summary),)),
                ToolCallContext("checkout", 5, (PlayedResult("preview", "proposal", 6, summary),)),
                ToolCallContext("checkout", 5, (PlayedResult("another_task", "proposal", 4, summary),)),
                ToolCallContext("checkout", 5, (PlayedResult("preview", "older", 4, summary),)),
                ToolCallContext("checkout", 5, (PlayedResult("view", "another_view", 4, summary),)),
                ToolCallContext(
                    "checkout", 5, (PlayedResult("preview", "proposal", 4, "Can I place the order for $3.80?"),)
                ),
                ToolCallContext(
                    "checkout", 5, (PlayedResult("preview", "proposal", 4, "One medium espresso costs $3.801."),)
                ),
            )
        ):
            with self.subTest(context=context):
                refused = await self.run_tool(
                    tools, f"early-{index}", "place_order", context=context, customer_name="Sam", confirmed=True
                )
                self.assertEqual((refused["status"], tools.last_order), ("needs_confirmation", None))

        later = ToolCallContext("checkout", 5, (PlayedResult("preview", "proposal", 4, summary),))
        first = await self.run_tool(tools, "p", "place_order", context=later, customer_name="Sam", confirmed=True)
        again = await self.run_tool(tools, "p", "place_order", customer_name="Sam", confirmed=True)
        self.assertEqual((first["status"], first["order"]["order_id"]), ("confirmed", again["order"]["order_id"]))
        empty = await self.run_tool(tools, "c", "place_order", customer_name="Sam", confirmed=True)
        self.assertEqual(empty["status"], "error")

    async def test_checkout_accepts_a_current_cart_view_and_rejects_a_stale_one(self):
        tools = CafeTools()
        await self.run_tool(tools, "add", "manage_cart", action="add", item_id="esp")
        await self.run_tool(tools, "old-view", "manage_cart", context=ToolCallContext("old-view", 1), action="view")
        old_view = PlayedResult("old-view", "old-cart", 2, "A medium espresso. The total is $3.80.")
        await self.run_tool(tools, "change", "manage_cart", action="add", item_id="bmf")
        stale = await self.run_tool(
            tools,
            "stale",
            "place_order",
            context=ToolCallContext("stale", 3, (old_view,)),
            customer_name="Sam",
            confirmed=True,
        )
        self.assertEqual((stale["status"], tools.snapshot()["item_count"]), ("needs_confirmation", 2))
        await self.run_tool(tools, "view", "manage_cart", context=ToolCallContext("view", 4), action="view")
        current_view = PlayedResult("view", "current-cart", 5, "A blueberry muffin and one medium espresso are $7.60.")
        result = await self.run_tool(
            tools,
            "valid",
            "place_order",
            context=ToolCallContext("valid", 6, (old_view, current_view)),
            customer_name="Sam",
            confirmed=True,
        )
        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(len(result["order"]["lines"]), 2)

    async def test_checkout_requires_distinct_menu_names_and_accepts_grouped_totals(self):
        for items, quantity, words, expected in (
            (("lat", "mch"), 1, "One matcha latte.", "needs_confirmation"),
            (("lat",), 1, "One matcha latte.", "needs_confirmation"),
            (("lat", "mch"), 2, "Two lattes and two matcha lattes.", "confirmed"),
            (("avt",) * 6, 20, "One hundred and twenty avocado toasts.", "confirmed"),
        ):
            with self.subTest(items=items, words=words):
                tools = CafeTools()
                for index, item_id in enumerate(items):
                    await self.run_tool(
                        tools, f"add-{index}", "manage_cart", action="add", item_id=item_id, quantity=quantity
                    )
                preview = await self.run_tool(
                    tools, "preview", "place_order", context=ToolCallContext("preview", 1), confirmed=False
                )
                summary = f"{words} The total is ${preview['total']:,.2f}. Shall I place the order?"
                result = await self.run_tool(
                    tools,
                    "confirm",
                    "place_order",
                    context=ToolCallContext("checkout", 3, (PlayedResult("preview", "order-summary", 2, summary),)),
                    confirmed=True,
                )
                self.assertEqual(result["status"], expected)
                self.assertEqual(tools.last_order is not None, expected == "confirmed")


class CafeApprovalTests(IMCase):
    async def test_checkout_uses_recorded_playback_and_subsequent_applied_caller_input(self):
        preview = {"customer_name": "guest", "confirmed": False}
        submit = {"customer_name": "guest", "confirmed": True}
        tools = CafeTools()
        worker = ScriptedProvider(
            call_round("manage_cart", {"action": "add", "item_id": "bmf"}, "add"),
            call_round("place_order", preview, "preview"),
            call_round("place_order", submit, "same_turn_submit"),
            text_round("One blueberry muffin. The total is $3.80. Shall I place the order?"),
            call_round("place_order", submit, "partial_submit"),
            text_round("Please hear the whole order first."),
            call_round("place_order", submit, "question_only_submit"),
            text_round("Please hear the whole order first."),
            call_round("place_order", submit, "submit"),
            text_round("The order went through."),
        )
        im = self.session(adapter(worker, tools=[tools]))
        first = await self.request(
            im,
            "Order a blueberry muffin.",
            "D1",
            caller_context={"caller_turns": [(1, "Order a blueberry muffin.")], "playback": [], "notes": []},
        )
        [proposal] = items_of(first, "message")
        for event in first:
            if (event.get("item") or {}).get("id") == proposal["id"]:
                self.assertTrue(decode_provenance(event).item_attribution.individual_playback)
        self.assertIsNone(tools.last_order)
        receipt = {
            "kind": "result",
            "sequence": 2,
            "complete_conveyance": False,
            "recorded_sentence_prefix": "You have one blueberry muffin.",
            "results": [{"task_ref": "W1.1", "item_id": proposal["id"]}],
        }
        await self.request(
            im,
            "Yes.",
            "D2",
            caller_context={
                "caller_turns": [(3, "Yes.")],
                "notes": [],
                "playback": [
                    receipt,
                    {
                        **receipt,
                        "complete_conveyance": True,
                        "results": [{"task_ref": "W1.1", "item_id": "unrelated"}],
                    },
                ],
            },
        )
        self.assertIsNone(tools.last_order)
        await self.request(
            im,
            "Yes, place the order.",
            "D3",
            caller_context={
                "caller_turns": [(5, "Yes, place the order.")],
                "notes": [],
                "playback": [
                    {
                        **receipt,
                        "sequence": 4,
                        "complete_conveyance": True,
                        "recorded_sentence_prefix": "Would you like me to place this order for pickup?",
                    }
                ],
            },
        )
        self.assertIsNone(tools.last_order)
        confirmed = await self.request(
            im,
            "Yes, place the order.",
            "D4",
            caller_context={
                "caller_turns": [(7, "Yes, place the order.")],
                "notes": [],
                "playback": [
                    {
                        **receipt,
                        "sequence": 6,
                        "complete_conveyance": True,
                        "recorded_sentence_prefix": "Your blueberry muffin comes to $3.80. Ready to order?",
                    }
                ],
            },
        )
        [answer] = items_of(confirmed, "message")
        for event in confirmed:
            if (event.get("item") or {}).get("id") == answer["id"]:
                self.assertFalse(decode_provenance(event).item_attribution.individual_playback)
        self.assertEqual((tools.last_order["order_id"], tools.last_order["total"]), ("BB-42", 3.8))
