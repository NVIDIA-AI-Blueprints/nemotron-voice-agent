# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

"""The Demo Air tools, run as the delegation core runs them: one JSON call at a time on one session."""

import json
import unittest
from datetime import date, timedelta

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.port import (
    PlayedResult,
    ToolCallContext,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.tools.airline.tools import (
    AirlineTools,
)

TODAY = date(2026, 12, 1)


def day(offset: int) -> str:
    """Return the ISO date ``offset`` days after the fixed today."""
    return (TODAY + timedelta(days=offset)).isoformat()


class AirlineToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tools = AirlineTools(today=lambda: TODAY)
        self.calls = 0

    async def run_tool(self, name, call_id=None, **arguments):
        """Run a call in a new caller turn, after every earlier reply has played."""
        self.calls += 1
        played = tuple(PlayedResult("task", f"r{n}", 2 * n + 1, "") for n in range(1, self.calls))
        context = ToolCallContext("task", 2 * self.calls, played)
        call_id = call_id or f"c{self.calls}"
        return json.loads(await self.tools.execute_with_context(call_id, name, json.dumps(arguments), context))

    async def fails(self, name, **arguments):
        return (await self.run_tool(name, **arguments))["status"] == "error"

    async def flights(self, origin, destination, when, **more):
        found = await self.run_tool("flights_search", origin=origin, destination=destination, date=day(when), **more)
        return [f["flight_number"] for f in found.get("flights", [])]

    async def test_search_skips_cancelled_flights_filters_and_says_when_nothing_flies(self):
        self.assertEqual(await self.flights("jfk", "ord", 0), ["DA305"])  # DA301 is cancelled today
        self.assertEqual(await self.flights("JFK", "ORD", 1), ["DA301", "DA305"])
        self.assertEqual(await self.flights("JFK", "ORD", 1, depart_after="9:00"), ["DA305"])
        late = {"origin": "JFK", "destination": "ORD", "date": day(1), "depart_after": "9am"}
        self.assertTrue(await self.fails("flights_search", **late))
        none = await self.run_tool("flights_search", origin="BOS", destination="SFO", date=day(1))
        self.assertEqual((none["flights"], len(none["served_airports"])), ([], 6))
        for when in (day(-1), day(61), "2026-02-30"):  # outside the window, or no such day
            self.assertTrue(await self.fails("flights_search", origin="BOS", destination="DEN", date=when), when)

    async def test_status_and_trend_come_from_the_data(self):
        delayed = await self.run_tool("get_flight_status", flight_number="DA101", date=day(1))
        self.assertEqual((delayed["status"]["state"], delayed["status"]["delay_min"]), ("delayed", 45))
        self.assertEqual((await self.run_tool("get_ontime_trend", flight_number="DA101"))["ontime_pct"], 84)

    async def test_booking_tools_need_a_sign_in_and_only_see_the_callers_own_bookings(self):
        self.assertTrue(await self.fails("get_existing_bookings"))
        self.assertTrue(await self.fails("sign_in", user_id="nobody"))
        await self.run_tool("sign_in", user_id=" Jane_Doe_001 ")
        listed = await self.run_tool("get_existing_bookings")
        self.assertEqual({b["booking_id"] for b in listed["bookings"]}, {"K7Q2ZP", "M4X8RT"})
        self.assertTrue(await self.fails("cancel_booking", booking_id="R5D8LC", confirmed=True))

    async def test_a_change_previews_until_confirmed_and_a_repeated_call_changes_nothing_twice(self):
        await self.run_tool("sign_in", user_id="jane_doe_001")
        args = {"flight_number": "DA103", "date": day(3), "cabin": "economy", "passengers": ["Jane Doe"]}
        preview = await self.run_tool("new_booking", confirmed=False, **args)
        self.assertEqual((preview["status"], preview["change"]["total"]), ("needs_confirmation", 119))
        first = await self.run_tool("new_booking", call_id="same", confirmed=True, **args)
        self.assertEqual(await self.run_tool("new_booking", call_id="same", confirmed=True, **args), first)
        self.assertEqual(len((await self.run_tool("get_existing_bookings"))["bookings"]), 3)

    async def test_a_cancelled_flight_is_rebooked_at_no_charge(self):
        await self.run_tool("sign_in", user_id="sam_lee_002")
        listed = await self.run_tool("get_existing_bookings")
        self.assertEqual(listed["bookings"][0]["status"]["state"], "cancelled")
        self.assertTrue(await self.fails("upgrade_class", booking_id="R5D8LC", cabin="business", confirmed=True))
        move = {"booking_id": "R5D8LC", "flight_number": "DA305", "date": day(0)}
        preview = await self.run_tool("modify_existing_booking", confirmed=False, **move)
        self.assertEqual(preview["change"]["fare_difference"], 0)
        self.assertTrue(preview["change"]["no_charge_because_cancelled"])
        done = await self.run_tool("modify_existing_booking", confirmed=True, **move)
        self.assertEqual((done["status"], done["booking"]["flight_number"]), ("confirmed", "DA305"))
        self.assertEqual(done["booking"]["total"], listed["bookings"][0]["total"])  # still what was paid
        self.assertTrue(
            await self.fails("modify_existing_booking", confirmed=True, **(move | {"flight_number": "DA301"}))
        )

    async def test_a_change_applies_only_after_its_preview_played_alone_and_the_caller_answered(self):
        alone = []

        async def cancel(turn, confirmed, *played, prior=frozenset()):
            heard = tuple(PlayedResult("task", f"r{sequence}", sequence, "") for sequence in played)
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
        self.assertEqual((await cancel(40, True, 35), alone), ("confirmed", [10, 10, 20, 30]))
        dated = {
            tool["name"]: tool["parameters"]["properties"]["date"]
            for tool in self.tools.tools()
            if "date" in tool["parameters"]["properties"]
        }
        self.assertEqual(len(dated), 4)
        self.assertTrue(all(prop["description"].count(f"Today is {day(0)}.") == 1 for prop in dated.values()))

    async def test_cancel_refunds_in_full_when_early_and_half_when_late(self):
        await self.run_tool("sign_in", user_id="jane_doe_001")
        early = await self.run_tool("cancel_booking", booking_id="M4X8RT", confirmed=False)
        late = await self.run_tool("cancel_booking", booking_id="K7Q2ZP", confirmed=False)
        self.assertEqual((early["change"]["refund_pct"], late["change"]["refund"]), (100, 95))  # half of 189

    async def test_seats_meals_and_upgrades(self):
        await self.run_tool("sign_in", user_id="jane_doe_001")
        both = {"booking_id": "K7Q2ZP", "confirmed": True}
        self.assertTrue(await self.fails("select_seat_and_meal", **both))
        self.assertTrue(await self.fails("select_seat_and_meal", meal="pizza", **both))
        self.assertTrue(await self.fails("select_seat_and_meal", seat="window", **both))
        await self.run_tool("select_seat_and_meal", seat="12C", meal="vegan", booking_id="K7Q2ZP", confirmed=False)
        seat = await self.run_tool("select_seat_and_meal", seat=" 12c ", meal="vegan", **both)
        self.assertEqual((seat["booking"]["seat"], seat["booking"]["meal"]), ("12C", "vegan"))
        up = await self.run_tool("upgrade_class", booking_id="K7Q2ZP", cabin="premium", confirmed=False)
        self.assertEqual(up["change"]["fare_difference"], round(189 * 1.6) - 189)
        self.assertTrue(await self.fails("upgrade_class", booking_id="M4X8RT", cabin="economy", confirmed=True))


if __name__ == "__main__":
    unittest.main()
