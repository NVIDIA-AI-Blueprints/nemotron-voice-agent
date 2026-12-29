# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

"""The Demo Air tools, run as the delegation core runs them: one JSON call at a time on one session."""

import json
import unittest
from datetime import UTC, date, datetime, timedelta

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.port import (
    PlayedResult,
    ToolCallContext,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.tools.airline.tools import (
    AirlineTools,
)

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)  # 07:00 in New York
TODAY = date(2026, 12, 1)


def day(offset: int) -> str:
    """Return the ISO date ``offset`` days after the fixed today."""
    return (TODAY + timedelta(days=offset)).isoformat()


def reply(result: dict) -> str:
    """Return what the reply to ``result`` said aloud: each amount of its change, as the writer writes it."""
    change = result.get("change", {})
    return " ".join(f"${change[key]:.2f}" for key in ("total", "fare_difference", "refund") if key in change)


class AirlineToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tools = AirlineTools(now=lambda: NOW)
        self.replies = []

    async def run_tool(self, name, call_id=None, **arguments):
        """Run a call in a new caller turn, after every earlier reply has played."""
        played = tuple(PlayedResult("task", f"r{n}", 2 * n + 1, text) for n, text in enumerate(self.replies, 1))
        context = ToolCallContext("task", 2 * len(self.replies) + 2, played)
        call_id = call_id or f"c{len(self.replies)}"
        result = json.loads(await self.tools.execute_with_context(call_id, name, json.dumps(arguments), context))
        self.replies.append(reply(result))
        return result

    async def fails(self, name, **arguments):
        return (await self.run_tool(name, **arguments))["status"] == "error"

    async def flights(self, origin, destination, when, **more):
        found = await self.run_tool("flights_search", origin=origin, destination=destination, date=day(when), **more)
        return [f["flight_number"] for f in found.get("flights", [])]

    async def test_search_skips_cancelled_flights_filters_and_says_why_nothing_flies(self):
        self.assertEqual(await self.flights("jfk", "ord", 0), ["DA305"])  # DA301 is cancelled today
        self.assertEqual(await self.flights("JFK", "ORD", 1), ["DA301", "DA305"])
        self.assertEqual(await self.flights("JFK", "ORD", 1, depart_after="09:00"), ["DA305"])
        late = await self.run_tool("flights_search", origin="JFK", destination="ORD", date=day(1), depart_after="20:00")
        self.assertEqual((late["flights"], "served_airports" in late), ([], False))
        self.assertIn("after 20:00", late["note"])
        none = await self.run_tool("flights_search", origin="BOS", destination="SFO", date=day(1))
        self.assertEqual((none["flights"], len(none["served_airports"])), ([], 6))
        bad = {"origin": "JFK", "destination": "ORD", "date": day(1), "depart_after": "9am"}
        self.assertTrue(await self.fails("flights_search", **bad))
        for when in (day(-1), day(61), "2026-02-30"):  # outside the window, or no such day
            self.assertTrue(await self.fails("flights_search", origin="BOS", destination="DEN", date=when), when)

    async def test_today_is_demo_airs_date_and_a_departed_flight_cannot_be_booked(self):
        evening = AirlineTools(now=lambda: datetime(2026, 12, 2, 3, 0, tzinfo=UTC))  # 22:00 on 1 December in New York
        dates = [
            t["parameters"]["properties"]["date"]["description"] for t in evening.tools() if t["name"] == "new_booking"
        ]
        self.assertIn(f"Today is {day(0)}.", dates[0])
        self.tools = AirlineTools(now=lambda: datetime(2026, 12, 1, 15, 0, tzinfo=UTC))  # 10:00 in Boston
        self.assertEqual(await self.flights("BOS", "ORD", 0), [])  # DA103 left at 09:00
        self.assertEqual(await self.flights("BOS", "ORD", 1), ["DA103"])
        await self.run_tool("sign_in", user_id="jane_doe_001")
        trip = {"flight_number": "DA103", "date": day(0), "cabin": "economy", "passengers": ["Jane Doe"]}
        self.assertTrue(await self.fails("new_booking", confirmed=False, **trip))

    async def test_status_comes_from_the_data(self):
        delayed = await self.run_tool("get_flight_status", flight_number="DA101", date=day(1))
        self.assertEqual((delayed["status"]["state"], delayed["status"]["delay_min"]), ("delayed", 45))

    async def test_booking_tools_need_a_sign_in_and_only_see_the_callers_own_bookings(self):
        self.assertTrue(await self.fails("get_existing_bookings"))
        self.assertTrue(await self.fails("sign_in", user_id="nobody"))
        await self.run_tool("sign_in", user_id=" Jane_Doe_001 ")
        listed = await self.run_tool("get_existing_bookings")
        self.assertEqual({b["booking_id"] for b in listed["bookings"]}, {"K7Q2ZP", "M4X8RT"})
        self.assertTrue(await self.fails("cancel_booking", booking_id="R5D8LC", confirmed=True))

    def test_each_session_gets_its_own_copy_of_the_sample_bookings(self):
        self.tools.bookings["K7Q2ZP"]["passengers"].append("Tom Doe")
        self.assertEqual(AirlineTools(now=lambda: NOW).bookings["K7Q2ZP"]["passengers"], ["Jane Doe"])

    async def test_a_change_previews_until_confirmed_and_a_repeated_call_changes_nothing_twice(self):
        await self.run_tool("sign_in", user_id="jane_doe_001")
        args = {"flight_number": "DA103", "date": day(3), "cabin": "economy", "passengers": ["Jane Doe"]}
        preview = await self.run_tool("new_booking", confirmed=False, **args)
        self.assertEqual((preview["status"], preview["change"]["total"]), ("needs_confirmation", 119))
        first = await self.run_tool("new_booking", call_id="same", confirmed=True, **args)
        self.assertEqual(await self.run_tool("new_booking", call_id="same", confirmed=True, **args), first)
        self.assertEqual(len((await self.run_tool("get_existing_bookings"))["bookings"]), 3)

    async def test_a_cancelled_flight_is_rebooked_at_no_charge_and_keeps_what_was_paid(self):
        await self.run_tool("sign_in", user_id="sam_lee_002")
        listed = await self.run_tool("get_existing_bookings")
        self.assertEqual(listed["bookings"][0]["status"]["state"], "cancelled")
        move = {"booking_id": "R5D8LC", "flight_number": "DA305", "date": day(0)}
        preview = await self.run_tool("modify_existing_booking", confirmed=False, **move)
        self.assertEqual(preview["change"]["fare_difference"], 0)
        self.assertTrue(preview["change"]["no_charge_because_cancelled"])
        done = await self.run_tool("modify_existing_booking", confirmed=True, **move)
        self.assertEqual((done["status"], done["booking"]["flight_number"]), ("confirmed", "DA305"))
        self.assertEqual(done["booking"]["total"], listed["bookings"][0]["total"])
        self.assertTrue(await self.fails("modify_existing_booking", confirmed=True, **move))  # already on it
        self.assertTrue(
            await self.fails("modify_existing_booking", confirmed=True, **(move | {"flight_number": "DA301"}))
        )

    async def test_a_move_to_a_cheaper_flight_is_confirmed_on_the_amount_back(self):
        await self.run_tool("sign_in", user_id="jane_doe_001")
        trip = {"flight_number": "DA305", "date": day(2), "cabin": "economy", "passengers": ["Jane Doe"]}
        await self.run_tool("new_booking", confirmed=False, **trip)
        code = (await self.run_tool("new_booking", confirmed=True, **trip))["booking"]["booking_id"]
        move = {"booking_id": code, "flight_number": "DA301", "date": day(2)}
        self.assertEqual(
            (await self.run_tool("modify_existing_booking", confirmed=False, **move))["change"]["fare_difference"], -6
        )
        self.assertEqual(self.replies[-1], "$-6.00")
        self.replies[-1] = "You get $6.00 back."
        done = await self.run_tool("modify_existing_booking", confirmed=True, **move)
        self.assertEqual((done["status"], done["booking"]["total"]), ("confirmed", 99))

    async def test_a_change_applies_only_after_a_new_reply_said_its_amount_and_the_caller_answered(self):
        alone = []

        async def cancel(turn, confirmed, *played, prior=frozenset(), said="$95.00"):
            heard = tuple(PlayedResult("task", f"r{sequence}", sequence, said) for sequence in played)
            context = ToolCallContext(
                "task", turn, heard, prior, require_individual_playback=lambda: alone.append(turn)
            )
            arguments = json.dumps({"booking_id": "K7Q2ZP", "confirmed": confirmed})
            result = await self.tools.execute_with_context(f"{turn}{confirmed}", "cancel_booking", arguments, context)
            return json.loads(result)["status"]

        await self.run_tool("sign_in", user_id="jane_doe_001")
        bare = await self.tools.execute("bare", "cancel_booking", '{"booking_id": "K7Q2ZP", "confirmed": true}')
        self.assertEqual(json.loads(bare)["status"], "needs_confirmation")  # no host evidence, no change
        self.assertEqual(await cancel(10, False), "needs_confirmation")
        self.assertEqual(await cancel(10, True, 5), "needs_confirmation")  # the caller has not answered yet
        self.assertEqual(await cancel(20, True, prior={"r25"}), "needs_confirmation")  # the preview never played
        self.assertEqual(await cancel(30, True, 25), "needs_confirmation")  # r25 was published before the preview
        self.assertEqual(await cancel(40, True, 35, said="$90.00"), "needs_confirmation")  # not the refund
        self.assertEqual((await cancel(50, True, 45), alone), ("confirmed", [10, 10, 20, 30, 40]))

    async def test_a_change_drops_every_other_preview(self):
        await self.run_tool("sign_in", user_id="jane_doe_001")
        trip = {"flight_number": "DA103", "date": day(3), "cabin": "economy", "passengers": ["Jane Doe"]}
        await self.run_tool("new_booking", confirmed=False, **trip)
        await self.run_tool("cancel_booking", booking_id="M4X8RT", confirmed=False)
        self.assertEqual(
            (await self.run_tool("cancel_booking", booking_id="M4X8RT", confirmed=True))["status"], "confirmed"
        )
        self.assertEqual((await self.run_tool("new_booking", confirmed=True, **trip))["status"], "needs_confirmation")

    async def test_cancel_refunds_in_full_when_early_and_half_when_late(self):
        await self.run_tool("sign_in", user_id="jane_doe_001")
        early = await self.run_tool("cancel_booking", booking_id="M4X8RT", confirmed=False)
        late = await self.run_tool("cancel_booking", booking_id="K7Q2ZP", confirmed=False)
        self.assertEqual((early["change"]["refund_pct"], late["change"]["refund"]), (100, 95))  # half of 189


if __name__ == "__main__":
    unittest.main()
