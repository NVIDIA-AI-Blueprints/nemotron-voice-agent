# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-memory cafe tools: menu, cart and checkout, as a server tool source. No external order is ever placed."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING, Any, ClassVar

from .schemas import CAFE_TOOLS

if TYPE_CHECKING:
    from nemotron_voice_agent.core.delegation.backend.port import ToolCallContext, ToolFinalAnswer

MENU = [
    ("esp", "Espresso", "coffee", 3.0, True, "Double shot, pulled to order."),
    ("lat", "Latte", "coffee", 4.5, True, "Espresso with steamed milk."),
    ("cap", "Cappuccino", "coffee", 4.25, True, "Equal parts espresso, milk, foam."),
    ("cbr", "Cold Brew", "coffee", 4.75, True, "18-hour steep, served over ice."),
    ("mch", "Matcha Latte", "tea", 5.0, True, "Ceremonial grade matcha."),
    ("erl", "Earl Grey", "tea", 3.25, True, "Bergamot black tea."),
    ("crs", "Butter Croissant", "pastry", 3.75, False, "Baked this morning."),
    ("bmf", "Blueberry Muffin", "pastry", 3.5, False, "Made with Maine blueberries."),
    ("avt", "Avocado Toast", "food", 8.5, False, "Sourdough, chili flake, lemon."),
]
# The schemas are the one list of tools; each name is a method of CafeTools.
TOOL_NAMES = frozenset(tool["name"] for tool in CAFE_TOOLS)
SIZES = {"small": 0, "medium": 0.5, "large": 1}
SNACK_CATEGORIES = frozenset({"pastry", "food"})
MODIFIERS = {
    "oat_milk": {"label": "Oat milk", "price": 0.75},
    "extra_shot": {"label": "Extra shot", "price": 1},
    "decaf": {"label": "Decaf", "price": 0},
    "iced": {"label": "Iced", "price": 0},
}


def _whole_number(value, default):
    """Return ``value`` as an int, or ``default`` when it is missing or not a number."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def money(value):
    """Round a price to cents."""
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _size_price(item, size):
    """Return the unit price before modifiers and tax."""
    return item[3] + (SIZES[size] if item[4] else 0)


class CafeTools:
    """One IM session's cart and orders, in memory: a server tool source made fresh for each session."""

    label: ClassVar[str] = "cafe"
    read_only_tools: ClassVar[frozenset[str]] = frozenset({"get_menu"})

    def __init__(self):
        """Start with an empty cart."""
        self.lines = []
        self.line_seq, self.order_seq = 0, 41
        self.last_order = None
        self.by_call = {}

    @classmethod
    def from_settings(cls, block: Mapping[str, Any]) -> CafeTools:
        """Return a fresh cart from its ``backend.tools.cafe`` block, which must be empty."""
        if not isinstance(block, Mapping) or block:
            raise ValueError(f"backend.tools.{cls.label} takes no settings; got {block!r}")
        return cls()

    def tools(self) -> list[dict]:
        """Return a copy of the cafe's function tools in the Responses shape, so a caller cannot change the schemas."""
        return deepcopy(CAFE_TOOLS)

    def snapshot(self):
        """Return the cart with line totals, subtotal, tax and total."""
        lines = []
        for line in self.lines:
            item = next(x for x in MENU if x[0] == line["item_id"])
            price = _size_price(item, line["size"])
            price += sum(MODIFIERS[m]["price"] for m in line["modifiers"])
            lines.append({**line, "name": item[1], "line_total": money(price * line["quantity"])})
        subtotal = money(sum(x["line_total"] for x in lines))
        tax = money(subtotal * 0.085)
        return {
            "lines": lines,
            "item_count": sum(x["quantity"] for x in lines),
            "subtotal": subtotal,
            "tax": tax,
            "total": money(subtotal + tax),
            "currency": "USD",
        }

    async def execute(self, call_id: str, name: str, arguments: str) -> str:
        """Run a Café tool and return its result."""
        return await self.execute_with_context(call_id, name, arguments, None)

    async def execute_with_context(
        self, call_id: str, name: str, arguments: str, context: ToolCallContext | None
    ) -> str:
        """Keep one result per call and present checkout outcomes straight from the tool."""
        # A repeated call_id must not add a second item or place a second order.
        if call_id in self.by_call:
            return self.by_call[call_id]
        if name not in TOOL_NAMES:
            result = {"status": "error", "error": f"Unknown tool: {name}"}
        else:
            try:
                parsed = json.loads(arguments)
                result = getattr(self, name)(parsed)
            except (ValueError, TypeError, KeyError, StopIteration, AttributeError) as exc:
                error = "I couldn't place the order." if name == "place_order" else str(exc)
                result = {"status": "error", "error": error}
        self.by_call[call_id] = json.dumps(result)
        if name == "place_order" and context is not None and (answer := context.final_answer) is not None:
            if (order := result.get("order")) is None:
                answer(result["error"], None)
            else:
                self._present_order(answer, order, terminal=parsed.get("continue_work") is not True)
        return self.by_call[call_id]

    def get_menu(self, args):
        """Return menu items matching ``category`` and ``query``, with modifiers and the tax rate."""
        query = str(args.get("query") or "").lower().strip()
        category = args.get("category") or "all"
        categories = SNACK_CATEGORIES if category == "snack" else (category,)
        items = [
            {
                "id": x[0],
                "name": x[1],
                "category": x[2],
                "price": x[3],
                "sizes": SIZES if x[4] else None,
                "prices_by_size": {size: f"${money(_size_price(x, size)):.2f}" for size in SIZES} if x[4] else None,
                "notes": x[5],
            }
            for x in MENU
            if (category == "all" or x[2] in categories)
            and (not query or query in x[1].lower() or query in x[5].lower())
        ]
        return {"items": items, "item_count": len(items), "currency": "USD", "modifiers": MODIFIERS, "tax_rate": 0.085}

    def manage_cart(self, args):
        """View or change the cart, or retrieve the latest pickup receipt."""
        action, status = args["action"], None
        if action == "order_status":
            return {"action": action, "order": self.last_order}
        if action == "add":
            item = next((x for x in MENU if x[0] == args.get("item_id")), None)
            if item is None:
                raise ValueError(f"Unknown item_id {args.get('item_id')!r}. Call get_menu for valid ids.")
            size = args.get("size")
            self.line_seq += 1
            self.lines.append(
                {
                    "line_id": f"line_{self.line_seq}",
                    "item_id": item[0],
                    "quantity": max(1, min(20, _whole_number(args.get("quantity"), 1))),
                    "size": (size if size in SIZES else "medium") if item[4] else None,
                    "modifiers": [m for m in args.get("modifiers") or [] if m in MODIFIERS],
                }
            )
            status = "added"
        elif action == "clear":
            self.lines = []
            status = "cleared"
        elif action in {"remove", "update_quantity", "update_options"}:
            line = next((x for x in self.lines if x["line_id"] == args.get("line_id")), None)
            if line is None:
                raise ValueError(f"Unknown line_id {args.get('line_id')!r}. View the cart for its lines.")
            if action == "update_options":
                if "size" not in args and "modifiers" not in args:
                    raise ValueError("Provide a size or modifiers to change.")
                size = args.get("size", line["size"])
                if "size" in args and (line["size"] is None or not isinstance(size, str) or size not in SIZES):
                    raise ValueError("Choose a listed drink size for a drink line.")
                modifiers = args.get("modifiers", line["modifiers"])
                if not isinstance(modifiers, list) or any(
                    not isinstance(modifier, str) or modifier not in MODIFIERS for modifier in modifiers
                ):
                    raise ValueError("Choose modifiers from the menu or provide an empty list to clear them.")
                line.update(size=size, modifiers=list(modifiers))
                status = "updated"
            else:
                quantity = max(0, min(20, _whole_number(args.get("quantity"), 1)))
                if action == "remove" or quantity == 0:
                    self.lines.remove(line)
                    status = "removed"
                else:
                    line["quantity"] = quantity
                    status = "updated"
        elif action != "view":
            raise ValueError("Unsupported cart action")
        cart = self.snapshot()
        result = {"action": action}
        if status:
            result["status"] = status
        if status == "added":
            result["added_line"] = cart["lines"][-1]
        result["cart"] = cart
        return result

    @staticmethod
    def _present_order(answer: ToolFinalAnswer, order: dict, *, terminal: bool) -> None:
        """Present the receipt that the Café recorded."""
        order_id = order["order_id"]
        prefix, number = order_id.split("-", 1)
        spoken_id = f"{' '.join(prefix)} {number}"
        total = f"${order['total']:.2f}"
        speak = (
            f"Your pickup order {spoken_id} has been placed. "
            f"The total is {total}. It'll be ready in {order['ready_in_minutes']} minutes."
        )
        if order["customer_name"] != "guest":
            speak += f" It's under {order['customer_name']}."
        answer(speak, f"Pickup order {order_id}\nTotal: {total}", committed=True, terminal=terminal)

    def place_order(self, args):
        """Submit the current cart after the caller explicitly requests checkout."""
        cart = self.snapshot()
        if not cart["lines"]:
            return {"status": "error", "error": "Your cart is empty. What would you like to add?", "cart": cart}
        if args.get("confirmed") is not True:
            return {
                "status": "error",
                "error": "Ask me to place your order when you're ready.",
                "cart": cart,
            }
        self.order_seq += 1
        self.last_order = {
            "order_id": f"BB-{self.order_seq}",
            "customer_name": args.get("customer_name", "guest"),
            "ready_in_minutes": 4,
            "total": cart["total"],
            "lines": cart["lines"],
            "placed_at": datetime.now(UTC).isoformat(),
        }
        self.lines = []
        return {"status": "confirmed", "order": self.last_order, "cart": self.snapshot()}
