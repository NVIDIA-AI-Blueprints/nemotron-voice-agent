# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-memory Demo Air tools: search, status, bookings and changes, as a server tool source. Nothing real is booked.

Results are plain data for the model to word. A change returns ``needs_confirmation`` until its preview, with the
amount it charges or refunds, has played and a later caller turn repeats it with ``confirmed: true``. Day offsets in
``data.yaml`` count from today in Demo Air's time zone, and each departure is local to its airport.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from zoneinfo import ZoneInfo

from nemotron_voice_agent.core.catalog import load_yaml_file

from ..session import Readback, SessionTools, spoken_amounts
from .schemas import airline_tools

if TYPE_CHECKING:
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.port import ToolCallContext

DATA = load_yaml_file(Path(__file__).with_name("data.yaml"), required=True)
MAX_RESULTS = 5
MAX_PASSENGERS = 6
AIRLINE_TOOLS = airline_tools(DATA, MAX_RESULTS)
FLIGHTS = {flight["number"]: flight for flight in DATA["flights"]}
CITIES = {code: airport["city"] for code, airport in DATA["airports"].items()}
FARE_MULTIPLIERS = DATA["cabins"]
HOME = ZoneInfo(DATA["timezone"])


def _fare(flight: Mapping[str, Any], cabin: str) -> int:
    return round(flight["base"] * FARE_MULTIPLIERS[cabin])


class AirlineTools(SessionTools):
    """One session's sign-in and bookings, in memory: a server tool source made fresh for each session."""

    label: ClassVar[str] = "airline"
    tool_names: ClassVar[frozenset[str]] = frozenset(tool["name"] for tool in AIRLINE_TOOLS)
    read_only_tools: ClassVar[frozenset[str]] = frozenset(
        {"flights_search", "get_flight_status", "get_existing_bookings"}
    )
    contextual: ClassVar[frozenset[str]] = frozenset({"new_booking", "modify_existing_booking", "cancel_booking"})

    def __init__(self, *, now: Callable[[], datetime] = lambda: datetime.now(UTC)):
        """Start signed out with the sample accounts' bookings; ``now`` gives the current time."""
        super().__init__()
        self._now = now
        self.user: dict[str, Any] | None = None
        self.bookings: dict[str, dict[str, Any]] = {}
        for account in DATA["accounts"]:
            for booking in deepcopy(account["bookings"]):
                booking["date"] = (self._today() + timedelta(days=booking.pop("day_offset"))).isoformat()
                paid = _fare(FLIGHTS[booking["flight"]], booking["cabin"]) * len(booking["passengers"])
                self.bookings[booking["booking_id"]] = {**booking, "user_id": account["user_id"], "paid": paid}
        self.next_code = 1001
        self.previewed: dict[str, tuple[str, Readback]] = {}

    def tools(self) -> list[dict]:
        """Return a copy of the function tools in the Responses shape; each date argument says today's date."""
        tools = deepcopy(AIRLINE_TOOLS)
        for tool in tools:
            props = tool["parameters"]["properties"]
            if "date" in props:
                props["date"]["description"] += f" Today is {self._today().isoformat()}."
        return tools

    def _today(self) -> date:
        return self._now().astimezone(HOME).date()

    def _day(self, value: Any) -> date:
        """Return a date inside the bookable window, or raise."""
        day, today = date.fromisoformat(str(value)), self._today()
        if not 0 <= (day - today).days <= DATA["horizon_days"]:
            end = today + timedelta(days=DATA["horizon_days"])
            raise ValueError(f"Choose a date from {today.isoformat()} to {end.isoformat()}.")
        return day

    def _flight(self, number: Any) -> dict[str, Any]:
        number = str(number).strip().upper()
        if number not in FLIGHTS:
            raise ValueError(f"No Demo Air flight {number}.")
        return FLIGHTS[number]

    def _cabin(self, value: Any) -> str:
        if value not in FARE_MULTIPLIERS:
            raise ValueError(f"Choose a cabin from {', '.join(FARE_MULTIPLIERS)}.")
        return value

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

    def _bookable(self, flight: Mapping[str, Any], day: date) -> str:
        """Return why the flight cannot be booked on ``day``, or an empty string when it can."""
        if self._status(flight["number"], day)["state"] == "cancelled":
            return f"Flight {flight['number']} is cancelled on {day.isoformat()}."
        departs = datetime.combine(
            day, time.fromisoformat(flight["depart"]), ZoneInfo(DATA["airports"][flight["from"]]["tz"])
        )
        return f"Flight {flight['number']} has already left on {day.isoformat()}." if departs <= self._now() else ""

    def flights_search(self, args):
        """Return up to ``MAX_RESULTS`` nonstop flights on a date that can still be booked, by departure first."""
        origin, destination = (str(args[key]).strip().upper() for key in ("origin", "destination"))
        if origin == destination:
            raise ValueError("Choose two different airports.")
        day, cabin = self._day(args["date"]), self._cabin(args.get("cabin") or "economy")
        after = datetime.strptime(args.get("depart_after") or "00:00", "%H:%M").strftime("%H:%M")
        route = [f for f in DATA["flights"] if (f["from"], f["to"]) == (origin, destination)]
        if not route:
            return {"flights": [], "note": "Demo Air has no nonstop flight on this route.", "served_airports": CITIES}
        found = [self._view(f, day, cabin) for f in route if f["depart"] >= after and not self._bookable(f, day)]
        if not found:
            return {"flights": [], "note": f"No flight on this route can still be booked on {day} after {after}."}
        order = {"price": lambda v: v["fare"], "duration": lambda v: v["minutes"]}.get(args.get("sort"))
        return {"flights": sorted(found, key=order or (lambda v: v["depart"]))[:MAX_RESULTS]}

    def get_flight_status(self, args):
        """Return a flight's status on a date."""
        return self._view(self._flight(args["flight_number"]), self._day(args["date"]))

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
        if booking is None or booking["user_id"] != self._signed_in()["user_id"] or booking.get("cancelled"):
            raise ValueError(f"No open booking {code} on this account.")
        return booking

    def _brief(self, booking: Mapping[str, Any]) -> dict[str, Any]:
        view = self._view(FLIGHTS[booking["flight"]], date.fromisoformat(booking["date"]), booking["cabin"])
        return {
            **view,
            "booking_id": booking["booking_id"],
            "passengers": booking["passengers"],
            "total": booking["paid"],
        }

    def get_existing_bookings(self, args):
        """Return the signed-in caller's open bookings with their flights' status."""
        user_id = self._signed_in()["user_id"]
        bookings = self.bookings.values()
        return {"bookings": [self._brief(b) for b in bookings if b["user_id"] == user_id and not b.get("cancelled")]}

    def _commit(
        self,
        args: Mapping[str, Any],
        context: ToolCallContext | None,
        change: dict[str, Any],
        amount: int,
        apply: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """Apply ``change`` once a reply that said ``amount`` played after its preview, or preview it."""
        key = json.dumps({**change, "user": self.user["user_id"]}, sort_keys=True)
        shown, said = self.previewed.get(key), f"${abs(amount):.2f}"
        if (
            args.get("confirmed") is True
            and shown is not None
            and context is not None
            and context.caller_sequence is not None
            and any(
                r.task_id == shown[0] and shown[1].heard(r, context) and said in spoken_amounts(r.text)
                for r in context.played_results
            )
        ):
            self.previewed.clear()
            return {"status": "confirmed", **apply()}
        if context is not None and context.caller_sequence is not None:
            self.previewed[key] = (context.task_id, Readback(context.caller_sequence, context.prior_publications))
        if context is not None and context.require_individual_playback is not None:
            context.require_individual_playback()
        return {
            "status": "needs_confirmation",
            "change": change,
            "next_step": "Nothing is changed yet. Say the change with its amount and wait for the caller's yes.",
        }

    def new_booking(self, args, context):
        """Preview or place a booking on a flight that can still be booked."""
        self._signed_in()
        flight, day, cabin = self._flight(args["flight_number"]), self._day(args["date"]), self._cabin(args["cabin"])
        if not isinstance(args["passengers"], list):
            raise ValueError("passengers must be a list of names.")
        passengers = [str(p).strip() for p in args["passengers"] if str(p).strip()]
        if not 1 <= len(passengers) <= MAX_PASSENGERS:
            raise ValueError(f"Give 1 to {MAX_PASSENGERS} passenger names.")
        if reason := self._bookable(flight, day):
            raise ValueError(reason)
        total = _fare(flight, cabin) * len(passengers)
        change = {**self._view(flight, day, cabin), "passengers": passengers, "total": total}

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
                "paid": total,
            }
            return {"booking": self._brief(self.bookings[code])}

        return self._commit(args, context, change, total, apply)

    def modify_existing_booking(self, args, context):
        """Preview or move a booking to another flight or date on its route; a cancelled flight moves at no charge."""
        booking = self._booking(args["booking_id"])
        flight, day = self._flight(args["flight_number"]), self._day(args["date"])
        old = self._brief(booking)
        if (flight["from"], flight["to"]) != (old["from"], old["to"]):
            raise ValueError("A booking can move only to a flight on the same route.")
        if (flight["number"], day.isoformat()) == (booking["flight"], booking["date"]):
            raise ValueError(f"Booking {booking['booking_id']} is already on that flight and date.")
        if reason := self._bookable(flight, day):
            raise ValueError(reason)
        free = old["status"]["state"] == "cancelled"
        new_total = _fare(flight, booking["cabin"]) * len(booking["passengers"])
        difference = 0 if free else new_total - old["total"]
        change = {
            "from": old,
            "to": self._view(flight, day, booking["cabin"]),
            "fare_difference": difference,
            "no_charge_because_cancelled": free,
        }

        def apply():
            booking.update(flight=flight["number"], date=day.isoformat(), paid=old["total"] + difference)
            return {"booking": self._brief(booking), "fare_difference": difference}

        return self._commit(args, context, change, difference, apply)

    def cancel_booking(self, args, context):
        """Preview or cancel a booking; the refund is in full for a cancelled flight or an early cancellation."""
        booking = self._booking(args["booking_id"])
        brief, rule = self._brief(booking), DATA["refund"]
        if brief["status"]["state"] != "cancelled" and (
            reason := self._bookable(FLIGHTS[booking["flight"]], date.fromisoformat(booking["date"]))
        ):
            raise ValueError(reason)
        early = (date.fromisoformat(booking["date"]) - self._today()).days >= rule["full_days_ahead"]
        pct = 100 if brief["status"]["state"] == "cancelled" or early else rule["late_pct"]
        refund = (brief["total"] * pct + 50) // 100
        change = {"booking": brief, "refund": refund, "refund_pct": pct}

        def apply():
            booking["cancelled"] = True
            return {"booking_id": booking["booking_id"], "refund": refund}

        return self._commit(args, context, change, refund, apply)
