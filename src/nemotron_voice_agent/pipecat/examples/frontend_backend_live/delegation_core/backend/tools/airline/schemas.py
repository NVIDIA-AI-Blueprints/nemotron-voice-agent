# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Function schemas for the Demo Air tools (Responses function-tool format), the one contract for the model and the UI.

Each name is a method of ``AirlineTools``. Airports, cabins and meals come from ``data.json``.
"""

import json
from pathlib import Path

DATA = json.loads(Path(__file__).with_name("data.json").read_text(encoding="utf-8"))

AIRPORTS = sorted(DATA["airports"])
CABINS = list(DATA["cabins"])
_TIME = r"^([01][0-9]|2[0-3]):[0-5][0-9]$"
SEAT = r"^[1-9][0-9]?[A-F]$"
_FLIGHT = {"type": "string", "pattern": r"^DA[0-9]{3}$", "description": "Flight number, for example DA101."}
_DATE = {"type": "string", "pattern": r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$", "description": "Date as YYYY-MM-DD."}
_BOOKING = {"type": "string", "description": "Six-character booking code, for example K7Q2ZP."}
_CABIN = {"type": "string", "enum": CABINS, "description": "Cabin."}
_CONFIRMED = {
    "type": "boolean",
    "description": (
        "Set false to preview the change. Set true only after the caller heard the preview and said yes to exactly "
        "that change."
    ),
}


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
        "strict": False,
    }


AIRLINE_TOOLS = [
    _tool(
        "flights_search",
        (
            "Search Demo Air nonstop flights between two airports on one date, up to five, with the cabin's fare. "
            f"Demo Air flies only between {', '.join(DATA['airports'].values())}. Dates run from "
            f"today to {DATA['airline']['horizon_days']} days ahead. A pair with no nonstop returns no flights."
        ),
        {
            "origin": {"type": "string", "enum": AIRPORTS, "description": "Departure airport code."},
            "destination": {"type": "string", "enum": AIRPORTS, "description": "Arrival airport code."},
            "date": _DATE,
            "cabin": _CABIN,
            "depart_after": {"type": "string", "pattern": _TIME, "description": "Earliest departure, 24-hour HH:MM."},
            "sort": {
                "type": "string",
                "enum": ["departure", "price", "duration"],
                "description": "Defaults to departure.",
            },
        },
        ["origin", "destination", "date"],
    ),
    _tool(
        "get_flight_status",
        "Get one flight's status on a date: on time, delayed with the delay, or cancelled with the reason.",
        {"flight_number": _FLIGHT, "date": _DATE},
        ["flight_number", "date"],
    ),
    _tool(
        "get_ontime_trend",
        "Get how often a flight usually arrives on time and its average delay.",
        {"flight_number": _FLIGHT},
        ["flight_number"],
    ),
    _tool(
        "sign_in",
        "Sign the caller in with their user ID, for example jane_doe_001. Required before any booking tool.",
        {"user_id": {"type": "string", "description": "User ID as the caller gave it."}},
        ["user_id"],
    ),
    _tool(
        "get_existing_bookings",
        "List the signed-in caller's bookings, each with its flight, date, cabin, seat, meal and flight status.",
        {},
        [],
    ),
    _tool(
        "new_booking",
        "Book a flight for the signed-in caller. Returns a preview until confirmed is true.",
        {
            "flight_number": _FLIGHT,
            "date": _DATE,
            "cabin": _CABIN,
            "passengers": {"type": "array", "items": {"type": "string"}, "description": "Passenger names."},
            "confirmed": _CONFIRMED,
        },
        ["flight_number", "date", "cabin", "passengers", "confirmed"],
    ),
    _tool(
        "modify_existing_booking",
        "Move a booking to another flight and date, with the fare difference. Previews until confirmed is true.",
        {"booking_id": _BOOKING, "flight_number": _FLIGHT, "date": _DATE, "confirmed": _CONFIRMED},
        ["booking_id", "flight_number", "date", "confirmed"],
    ),
    _tool(
        "cancel_booking",
        "Cancel a booking and say the refund. Returns a preview until confirmed is true.",
        {"booking_id": _BOOKING, "confirmed": _CONFIRMED},
        ["booking_id", "confirmed"],
    ),
    _tool(
        "select_seat_and_meal",
        "Set a booking's seat, meal or both. Returns a preview until confirmed is true.",
        {
            "booking_id": _BOOKING,
            "seat": {"type": "string", "pattern": SEAT, "description": "Seat, for example 14C."},
            "meal": {"type": "string", "enum": DATA["meals"], "description": "Meal choice."},
            "confirmed": _CONFIRMED,
        },
        ["booking_id", "confirmed"],
    ),
    _tool(
        "upgrade_class",
        "Move a booking to a higher cabin and say the price difference. Returns a preview until confirmed is true.",
        {"booking_id": _BOOKING, "cabin": _CABIN, "confirmed": _CONFIRMED},
        ["booking_id", "cabin", "confirmed"],
    ),
]
