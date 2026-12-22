# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-memory Demo Air tools: search, status, bookings and changes, as a server tool source. Nothing real is booked.

Results are plain data for the model to word. A change returns ``needs_confirmation`` and applies only when its
preview has played and a later caller turn repeats it with ``confirmed: true``. Dates in ``data.json`` are offsets
from today.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import date, datetime, timedelta
from typing import Any, ClassVar

from .schemas import AIRLINE_TOOLS, DATA, SEAT

TOOL_NAMES = frozenset(tool["name"] for tool in AIRLINE_TOOLS)
FLIGHTS = {flight["number"]: flight for flight in DATA["flights"]}
AIRPORTS = DATA["airports"]
CABINS = DATA["cabins"]
HORIZON = DATA["airline"]["horizon_days"]
MAX_RESULTS = 5
MAX_PASSENGERS = 6


def _fare(flight: Mapping[str, Any], cabin: str) -> int:
    return round(flight["base"] * CABINS[cabin])


class AirlineTools:
    """One session's sign-in and bookings, in memory: a server tool source made fresh for each session."""

    label: ClassVar[str] = "airline"
    read_only_tools: ClassVar[frozenset[str]] = frozenset(
        {"flights_search", "get_flight_status", "get_ontime_trend", "get_existing_bookings"}
    )

    def __init__(self, *, today: Callable[[], date] = date.today):
        """Start signed out with the sample accounts' bookings; ``today`` gives the server's date."""
        self._today = today
        self.user: dict[str, Any] | None = None
        self.by_call: dict[str, str] = {}
        self.bookings: dict[str, dict[str, Any]] = {}
        for account in DATA["accounts"]:
            for booking in account["bookings"]:
                start = {**booking, "user_id": account["user_id"], "cancelled": False}
                start["date"] = (today() + timedelta(days=start.pop("day_offset"))).isoformat()
                self.bookings[booking["booking_id"]] = start
        self.next_code, self.context = 1001, None
        self.previewed: dict[str, tuple[int, str, frozenset[str]]] = {}  # turn, task, what was already published

    @classmethod
    def from_settings(cls, block: Mapping[str, Any]) -> AirlineTools:
        """Return a fresh desk from its ``backend.tools.airline`` block, which must be empty."""
        if not isinstance(block, Mapping) or block:
            raise ValueError(f"backend.tools.{cls.label} takes no settings; got {block!r}")
        return cls()

    def tools(self) -> list[dict]:
        """Return a copy of the function tools in the Responses shape; each date argument says today's date."""
        tools = deepcopy(AIRLINE_TOOLS)
        for tool in tools:
            props = tool["parameters"]["properties"]
            if "date" in props:
                props["date"] = {
                    **props["date"],
                    "description": f"{props['date']['description']} Today is {self._today().isoformat()}.",
                }
        return tools

    async def execute(self, call_id: str, name: str, arguments: str) -> str:
        """Run one call without caller-turn evidence."""
        return await self.execute_with_context(call_id, name, arguments, None)

    async def execute_with_context(self, call_id: str, name: str, arguments: str, context: Any) -> str:
        """Run one call with the host's caller-turn evidence; a repeated ``call_id`` returns its first result."""
        self.context = context
        if call_id in self.by_call:
            return self.by_call[call_id]
        if name not in TOOL_NAMES:
            result = {"status": "error", "error": f"Unknown tool: {name}"}
        else:
            try:
                result = getattr(self, name)(json.loads(arguments))
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                result = {"status": "error", "error": str(exc)}
        self.by_call[call_id] = json.dumps(result)
        return self.by_call[call_id]

    # Lookups

    def _day(self, value: Any) -> date:
        """Return a date inside the bookable window, or raise."""
        day, today = date.fromisoformat(str(value)), self._today()
        if not 0 <= (day - today).days <= HORIZON:
            raise ValueError(
                f"Choose a date from {today.isoformat()} to {(today + timedelta(days=HORIZON)).isoformat()}."
            )
        return day

    def _flight(self, number: Any) -> dict[str, Any]:
        number = str(number).strip().upper()
        if number not in FLIGHTS:
            raise ValueError(f"No Demo Air flight {number}.")
        return FLIGHTS[number]

    def _status(self, number: str, day: date) -> dict[str, Any]:
        offset = (day - self._today()).days
        for item in DATA["disruptions"]:
            if item["flight"] == number and item["day_offset"] == offset:
                return {k: item[k] for k in ("state", "delay_min", "reason") if k in item}
        return {"state": "on_time"}

    def _view(self, flight: Mapping[str, Any], day: date, cabin: str | None = None) -> dict[str, Any]:
        view = {
            "flight_number": flight["number"],
            "from": flight["from"],
            "to": flight["to"],
            "date": day.isoformat(),
            "depart": flight["depart"],
            "minutes": flight["minutes"],
            "status": self._status(flight["number"], day),
        }
        return {**view, "cabin": cabin, "fare": _fare(flight, cabin)} if cabin else view

    def _check_flying(self, flight: Mapping[str, Any], day: date) -> None:
        if self._status(flight["number"], day)["state"] == "cancelled":
            raise ValueError(f"Flight {flight['number']} is cancelled on {day.isoformat()}.")

    def flights_search(self, args):
        """Return up to five nonstop flights on a date, cheapest or earliest first, never a cancelled one."""
        origin, destination = (str(args[key]).strip().upper() for key in ("origin", "destination"))
        day, cabin = self._day(args["date"]), args.get("cabin") or "economy"
        after = datetime.strptime(args.get("depart_after") or "00:00", "%H:%M").strftime("%H:%M")
        if origin == destination or cabin not in CABINS:
            raise ValueError("Choose two different airports and a listed cabin.")
        found = [
            self._view(f, day, cabin)
            for f in DATA["flights"]
            if (f["from"], f["to"]) == (origin, destination)
            and f["depart"] >= after
            and self._status(f["number"], day)["state"] != "cancelled"
        ]
        found.sort(
            key={"price": lambda v: v["fare"], "duration": lambda v: v["minutes"]}.get(
                args.get("sort"), lambda v: v["depart"]
            )
        )
        result = {"flights": found[:MAX_RESULTS]}
        return result if found else {**result, "note": "No nonstop flights.", "served_airports": AIRPORTS}

    def get_flight_status(self, args):
        """Return a flight's status on a date."""
        return self._view(self._flight(args["flight_number"]), self._day(args["date"]))

    def get_ontime_trend(self, args):
        """Return how often a flight is on time and its average delay."""
        flight = self._flight(args["flight_number"])
        return {"flight_number": flight["number"], **{k: flight[k] for k in ("ontime_pct", "avg_delay_min")}}

    # Account

    def sign_in(self, args):
        """Sign in with a user ID from the sample accounts."""
        user_id = str(args["user_id"]).strip().lower()
        account = next((a for a in DATA["accounts"] if a["user_id"] == user_id), None)
        if account is None:
            raise ValueError("No account with that user ID.")
        self.user = account
        return {"status": "signed_in", "name": account["name"], "tier": account["tier"]}

    def _signed_in(self) -> dict[str, Any]:
        if self.user is None:
            raise ValueError("Sign in first: ask the caller for their user ID.")
        return self.user

    def _booking(self, code: Any) -> dict[str, Any]:
        booking = self.bookings.get(str(code).strip().upper())
        if booking is None or booking["user_id"] != self._signed_in()["user_id"]:
            raise ValueError(f"No booking {code} on this account.")
        if booking["cancelled"]:
            raise ValueError(f"Booking {booking['booking_id']} is cancelled.")
        return booking

    def _flying(self, booking: Mapping[str, Any]) -> None:
        self._check_flying(FLIGHTS[booking["flight"]], date.fromisoformat(booking["date"]))

    def _brief(self, booking: Mapping[str, Any]) -> dict[str, Any]:
        view = self._view(FLIGHTS[booking["flight"]], date.fromisoformat(booking["date"]), booking["cabin"])
        keys = ("booking_id", "cabin", "passengers", "seat", "meal", "cancelled")
        total = booking.get("paid", view["fare"] * len(booking["passengers"]))  # what was paid, after any changes
        return {**view, **{k: booking[k] for k in keys}, "total": total}

    def get_existing_bookings(self, args):
        """Return the signed-in caller's bookings with their flights' status."""
        user_id = self._signed_in()["user_id"]
        return {"bookings": [self._brief(b) for b in self.bookings.values() if b["user_id"] == user_id]}

    # Changes: a preview, then the same change with ``confirmed`` true once the preview has played and the caller
    # has spoken again. Without that host evidence a change only previews, as the cafe checkout does.

    def _commit(self, args, change: dict[str, Any], apply: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        key = json.dumps({**change, "user": self.user["user_id"]}, sort_keys=True)
        context, shown = self.context, self.previewed.get(key)
        turn = getattr(context, "caller_sequence", None)
        if (
            args.get("confirmed") is True
            and shown
            and turn is not None
            and any(
                r.task_id == shown[1] and r.item_id not in shown[2] and shown[0] < r.sequence < turn
                for r in context.played_results
            )
        ):
            del self.previewed[key]
            return {"status": "confirmed", **apply()}
        if turn is not None:
            self.previewed[key] = (turn, context.task_id, context.prior_publications)
        if getattr(context, "require_individual_playback", None):
            context.require_individual_playback()  # play the preview on its own and wait for the reply
        return {"status": "needs_confirmation", "change": change}

    def new_booking(self, args):
        """Preview or place a booking on a flight that is not cancelled."""
        self._signed_in()
        flight, day, cabin = self._flight(args["flight_number"]), self._day(args["date"]), args["cabin"]
        if not isinstance(args["passengers"], list):
            raise ValueError("passengers must be a list of names.")
        passengers = [str(p).strip() for p in args["passengers"] if str(p).strip()]
        if cabin not in CABINS or not 1 <= len(passengers) <= MAX_PASSENGERS:
            raise ValueError(f"Choose a listed cabin and 1 to {MAX_PASSENGERS} passengers.")
        self._check_flying(flight, day)
        change = {
            **self._view(flight, day, cabin),
            "passengers": passengers,
            "total": _fare(flight, cabin) * len(passengers),
        }

        def apply():
            code = f"NB{self.next_code:04d}"
            self.next_code += 1
            self.bookings[code] = {
                "booking_id": code,
                "user_id": self.user["user_id"],
                "flight": flight["number"],
                "date": day.isoformat(),
                "cabin": cabin,
                "passengers": passengers,
                "seat": None,
                "meal": "standard",
                "cancelled": False,
            }
            return {"booking": self._brief(self.bookings[code])}

        return self._commit(args, change, apply)

    def modify_existing_booking(self, args):
        """Preview or move a booking to another flight and date; a cancelled flight is rebooked at no charge."""
        booking = self._booking(args["booking_id"])
        flight, day = self._flight(args["flight_number"]), self._day(args["date"])
        self._check_flying(flight, day)
        old = self._brief(booking)
        if (flight["from"], flight["to"]) != (old["from"], old["to"]):
            raise ValueError("A booking can move only to a flight on the same route.")
        new_total = _fare(flight, booking["cabin"]) * len(booking["passengers"])
        free = old["status"]["state"] == "cancelled"
        change = {
            "from": old,
            "to": self._view(flight, day, booking["cabin"]),
            "fare_difference": 0 if free else new_total - old["total"],
            "no_charge_because_cancelled": free,
        }

        def apply():
            booking.update(
                flight=flight["number"], date=day.isoformat(), seat=None, paid=old["total"] + change["fare_difference"]
            )
            return {"booking": self._brief(booking), "fare_difference": change["fare_difference"]}

        return self._commit(args, change, apply)

    def cancel_booking(self, args):
        """Preview or cancel a booking; the refund is in full for a cancelled flight or an early cancellation."""
        booking = self._booking(args["booking_id"])
        brief, rule = self._brief(booking), DATA["refund"]
        early = (date.fromisoformat(booking["date"]) - self._today()).days >= rule["full_days_ahead"]
        pct = 100 if brief["status"]["state"] == "cancelled" or early else rule["late_pct"]
        change = {"booking": brief, "refund": (brief["total"] * pct + 50) // 100, "refund_pct": pct}

        def apply():
            booking["cancelled"] = True
            return {"booking_id": booking["booking_id"], "refund": change["refund"]}

        return self._commit(args, change, apply)

    def select_seat_and_meal(self, args):
        """Preview or set a booking's seat, meal or both; a seat another booking holds on the flight is refused."""
        booking = self._booking(args["booking_id"])
        self._flying(booking)
        seat, meal = str(args.get("seat") or "").strip().upper() or None, args.get("meal")
        if not (seat or meal) or meal not in (None, *DATA["meals"]) or (seat and not re.fullmatch(SEAT, seat)):
            raise ValueError(f"Provide a seat such as 14C, a meal from {DATA['meals']}, or both.")
        taken = any(
            b is not booking
            and not b["cancelled"]
            and (b["flight"], b["date"], b["seat"]) == (booking["flight"], booking["date"], seat)
            for b in self.bookings.values()
        )
        if seat and taken:
            raise ValueError(f"Seat {seat} is taken on that flight.")
        change = {"booking_id": booking["booking_id"], "flight": booking["flight"], "date": booking["date"]}
        change |= {"seat": seat or booking["seat"], "meal": meal or booking["meal"]}

        def apply():
            booking.update(seat=change["seat"], meal=change["meal"])
            return {"booking": self._brief(booking)}

        return self._commit(args, change, apply)

    def upgrade_class(self, args):
        """Preview or move a booking to a higher cabin at the fare difference."""
        booking, cabin = self._booking(args["booking_id"]), args["cabin"]
        self._flying(booking)
        if cabin not in CABINS or CABINS[cabin] <= CABINS[booking["cabin"]]:
            raise ValueError("Choose a cabin above the booking's current one.")
        flight, pax = FLIGHTS[booking["flight"]], len(booking["passengers"])
        change = {
            "booking_id": booking["booking_id"],
            "from": booking["cabin"],
            "to": cabin,
            "fare_difference": (_fare(flight, cabin) - _fare(flight, booking["cabin"])) * pax,
        }

        def apply():
            booking.update(cabin=cabin, paid=self._brief(booking)["total"] + change["fare_difference"])
            return {"booking": self._brief(booking), "fare_difference": change["fare_difference"]}

        return self._commit(args, change, apply)
