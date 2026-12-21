# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-memory cafe tools: menu, cart and checkout, as a server tool source. No external order is ever placed."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING, Any, ClassVar

from .schemas import CAFE_TOOLS

if TYPE_CHECKING:
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.port import ToolCallContext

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
_MENU_NAME_PATTERNS = [
    r"\s+".join(re.escape(word) for word in name.split())
    for name in sorted((item[1] for item in MENU), key=len, reverse=True)
]
_MENU_NAMES = re.compile(rf"\b({'|'.join(_MENU_NAME_PATTERNS)})s?\b", re.IGNORECASE)
_USD_AMOUNTS = re.compile(r"\$(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\.[0-9]{2}(?![0-9]|[.,][0-9])")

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


@dataclass(frozen=True)
class CartReadback:
    """The caller turn and pre-existing publications when a task obtained this cart."""

    caller_sequence: int
    prior_publications: frozenset[str]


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
        self._readbacks: dict[str, CartReadback] = {}
        self._preview_sequence: int | None = None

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
        """Run a tool without playback or caller-turn evidence."""
        return await self.execute_with_context(call_id, name, arguments, None)

    async def execute_with_context(
        self, call_id: str, name: str, arguments: str, context: ToolCallContext | None
    ) -> str:
        """Run a call with host-published evidence and keep one receipt for its call ID."""
        # A repeated call_id must not add a second item or place a second order.
        if call_id in self.by_call:
            return self.by_call[call_id]
        if name not in TOOL_NAMES:
            result = {"status": "error", "error": f"Unknown tool: {name}"}
        else:
            try:
                parsed = json.loads(arguments)
                result = self.place_order(parsed, context) if name == "place_order" else getattr(self, name)(parsed)
                if name == "manage_cart" and result["action"] == "view" and self._preview_sequence is None:
                    self._remember_cart(context)
            except (ValueError, TypeError, KeyError, StopIteration, AttributeError) as exc:
                result = {"status": "error", "error": str(exc)}
        self.by_call[call_id] = json.dumps(result)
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
        """View or change the cart; returns the full cart afterwards."""
        action, status = args["action"], None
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
            self._readbacks.clear()
            self._preview_sequence = None
            result["status"] = status
        if status == "added":
            result["added_line"] = cart["lines"][-1]
        result["cart"] = cart
        return result

    def _remember_cart(self, context: ToolCallContext | None, *, explicit_preview: bool = False) -> None:
        if context is None or (sequence := context.caller_sequence) is None:
            if explicit_preview and self._preview_sequence is None:
                self._readbacks.clear()
            return
        if self._preview_sequence is not None and sequence < self._preview_sequence:
            return
        if explicit_preview and sequence != self._preview_sequence:
            self._readbacks.clear()
            self._preview_sequence = sequence
        self._readbacks.setdefault(context.task_id, CartReadback(sequence, context.prior_publications))

    def _delivered_before_caller(self, context: ToolCallContext | None, cart: dict) -> bool:
        """Require the current cart names and total in a completed reply before approval."""
        if context is None or context.caller_sequence is None:
            return False
        names = {line["name"].casefold() for line in cart["lines"]}
        total = f"${cart['total']:.2f}"
        return any(
            (readback := self._readbacks.get(result.task_id)) is not None
            and result.item_id not in readback.prior_publications
            and readback.caller_sequence < result.sequence < context.caller_sequence
            and total in {amount.replace(",", "") for amount in _USD_AMOUNTS.findall(result.text)}
            and names <= {" ".join(name.casefold().split()) for name in _MENU_NAMES.findall(result.text)}
            for result in context.played_results
        )

    def place_order(self, args, context: ToolCallContext | None = None):
        """Preview the cart or submit following playback and subsequent caller input."""
        cart = self.snapshot()
        if not cart["lines"]:
            return {"status": "error", "error": "The cart is empty.", "cart": cart}
        explicit_preview = args.get("confirmed") is not True
        if explicit_preview or not self._delivered_before_caller(context, cart):
            self._remember_cart(context, explicit_preview=explicit_preview)
            if context is not None and context.require_individual_playback is not None:
                context.require_individual_playback()
            return {
                "status": "needs_confirmation",
                "cart": cart,
                "total": cart["total"],
                "confirmation_summary": ", ".join(f"{x['quantity']} {x['name']}" for x in cart["lines"]),
                "next_step": "Present the full current cart and wait for the caller's approval.",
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
        self._readbacks.clear()
        self._preview_sequence = None
        return {"status": "confirmed", "order": self.last_order, "cart": self.snapshot()}
