# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Function schemas for the cafe tools the backend may call (Responses function-tool format)."""

CAFE_TOOLS = [
    {
        "type": "function",
        "name": "get_menu",
        "description": (
            "Look up Bluebird Cafe menu items with prices, drink sizes, and item notes. "
            "Use prices_by_size for a drink's exact price before modifiers and tax. "
            "Prices exclude tax. The tax rate is applied to the cart subtotal. Also returns the modifier catalog."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["all", "coffee", "tea", "pastry", "food", "snack"],
                    "description": "Limit results to one category. Snacks include pastries and food. Defaults to all.",
                },
                "query": {
                    "type": "string",
                    "description": "Optional case-insensitive substring match in item names or notes.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        "strict": False,
    },
    {
        "type": "function",
        "name": "manage_cart",
        "description": (
            "Use view to check the current cart or find an existing line for an edit. Use order_status to answer "
            "whether the latest pickup order was placed. Add uses a menu item ID "
            "and the options requested for the new item. Changes return the updated cart and total. Each "
            "line_total is the cost of the whole quantity on "
            "that line. An add also returns added_line with the actual quantity, size, and line_total."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["view", "order_status", "add", "update_quantity", "update_options", "remove", "clear"],
                    "description": (
                        "Use add for more units even if the item is already in the cart. It creates a new line "
                        "and applies menu defaults to unspecified options. Use update_quantity when the caller "
                        "changes the count of a specific line, keeping its options. Use update_options to edit a "
                        "line's size, modifiers, or both, keeping its ID and quantity."
                    ),
                },
                "item_id": {
                    "type": "string",
                    "description": "Menu item id, required for add. Example: 'lat'.",
                },
                "line_id": {
                    "type": "string",
                    "description": "Cart line id, required for update_quantity, update_options, and remove.",
                },
                "quantity": {
                    "type": "integer",
                    "description": "Defaults to 1. Use 1 to 20 for add and 0 to 20 for update_quantity. "
                    "Updating to zero removes the line.",
                },
                "size": {
                    "type": "string",
                    "enum": ["small", "medium", "large"],
                    "description": (
                        "For add, omit size unless the caller specifies a size or asks for the same size. "
                        "Omitting size on add uses medium, regardless of what is already in the cart. "
                        "Omit for food and pastries or to keep the current size when editing."
                    ),
                },
                "modifiers": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["oat_milk", "extra_shot", "decaf", "iced"],
                    },
                    "description": (
                        "Optional modifiers for add or update_options. On edit, supply the full replacement list, "
                        "use an empty list to clear it, or omit to keep current modifiers."
                    ),
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        "strict": False,
    },
    {
        "type": "function",
        "name": "place_order",
        "description": (
            "Submit the current cart when the caller explicitly asks to place the pickup order. "
            "The request itself authorizes checkout. This tool returns the caller-facing receipt and clears the cart."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "customer_name": {
                    "type": "string",
                    "description": "Pickup name supplied by the caller, or 'guest' if they gave no name.",
                },
                "confirmed": {
                    "type": "boolean",
                    "description": (
                        "True only when the caller explicitly asks to submit the cart. "
                        "Use manage_cart to answer cart or price questions."
                    ),
                },
                "continue_work": {
                    "type": "boolean",
                    "description": (
                        "True when the caller also requested work that must happen after checkout. "
                        "The voice app presents the receipt directly. After checkout, finish and report "
                        "only the remaining work. Omit this field when checkout completes the request."
                    ),
                },
            },
            "required": ["customer_name", "confirmed"],
            "additionalProperties": False,
        },
        "strict": False,
    },
]
