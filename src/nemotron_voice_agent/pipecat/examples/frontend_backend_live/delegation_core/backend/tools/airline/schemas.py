# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Function schemas for the Demo Air tools (Responses function-tool format), the one contract for the model and the UI.

``tools.py`` builds them from its data. Each name is a method of ``AirlineTools``.
"""

from collections.abc import Mapping
from typing import Any

_TIME = r"^([01][0-9]|2[0-3]):[0-5][0-9]$"
_FLIGHT = {"type": "string", "pattern": r"^DA[0-9]{3}$", "description": "Flight number, for example DA101."}
_DATE = {"type": "string", "pattern": r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$", "description": "Date as YYYY-MM-DD."}
_BOOKING = {"type": "string", "description": "Six-character booking code, for example K7Q2ZP."}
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


def airline_tools(data: Mapping[str, Any], max_results: int) -> list[dict]:
    """Return the tool schemas for the airports, cabins and booking window in ``data``."""
    airports = {"type": "string", "enum": sorted(data["airports"])}
    cabin = {"type": "string", "enum": list(data["cabins"]), "description": "Cabin."}
    cities = ", ".join(airport["city"] for airport in data["airports"].values())
    return [
        _tool(
            "flights_search",
            (
                f"Search Demo Air nonstop flights between two airports on one date, up to {max_results}, with the "
                f"cabin's fare. Demo Air flies only between {cities}. Dates run from today to "
                f"{data['horizon_days']} days ahead. A pair with no nonstop returns no flights."
            ),
            {
                "origin": {**airports, "description": "Departure airport code."},
                "destination": {**airports, "description": "Arrival airport code."},
                "date": _DATE,
                "cabin": cabin,
                "depart_after": {
                    "type": "string",
                    "pattern": _TIME,
                    "description": "Earliest local departure time, HH:MM.",
                },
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
            "sign_in",
            "Sign the caller in with their user ID, for example jane_doe_001. Required before any booking tool.",
            {"user_id": {"type": "string", "description": "User ID as the caller gave it."}},
            ["user_id"],
        ),
        _tool(
            "get_existing_bookings",
            "List the signed-in caller's bookings, each with its flight, date, cabin, total paid and flight status.",
            {},
            [],
        ),
        _tool(
            "new_booking",
            "Book a flight for the signed-in caller. Returns a preview with the total until confirmed is true.",
            {
                "flight_number": _FLIGHT,
                "date": _DATE,
                "cabin": cabin,
                "passengers": {"type": "array", "items": {"type": "string"}, "description": "Passenger names."},
                "confirmed": _CONFIRMED,
            },
            ["flight_number", "date", "cabin", "passengers", "confirmed"],
        ),
        _tool(
            "modify_existing_booking",
            "Move a booking to another flight or date on its route, with the fare difference. Previews until confirmed "
            "is true.",
            {"booking_id": _BOOKING, "flight_number": _FLIGHT, "date": _DATE, "confirmed": _CONFIRMED},
            ["booking_id", "flight_number", "date", "confirmed"],
        ),
        _tool(
            "cancel_booking",
            "Cancel a booking with its refund. Returns a preview until confirmed is true.",
            {"booking_id": _BOOKING, "confirmed": _CONFIRMED},
            ["booking_id", "confirmed"],
        ),
    ]
