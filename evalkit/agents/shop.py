"""A made-up online shop: invented data and the read-only tools the agent may use.

The model chooses tool names and arguments, so both are untrusted here. The signed-in
customer comes from the caller and is never something the model can set.
"""

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

POLICIES = {
    "refunds": "Refund period. Unused items can be returned for a full refund within 30 days "
    "of delivery. Refunds go to the original payment method in 5 to 7 working days.",
    "damaged-items": "Damaged, broken or faulty items. If reported within 7 days of delivery, "
    "the customer can choose a free replacement or a full refund of that item.",
    "late-delivery": "Late delivery. If an order arrives more than 3 days after the promised "
    "date, the shipping fee is refunded. The item price is not refunded for lateness.",
    # Made up. Addresses ending in .example can never belong to anyone.
    "contact": "Contact details. Customers can reach a human teammate at help@shop.example, "
    "Monday to Friday, 9:00 to 17:00.",
    "shipping": "Shipping. Standard shipping takes 3 to 5 working days and costs 4.99 USD.",
}

# Other words customers use for each policy.
KEYWORDS = {
    "refunds": "return money back exchange cancel",
    "damaged-items": "broke break defective cracked smashed exchange replace",
    "late-delivery": "delayed overdue slow",
    "contact": "email phone call talk speak person someone support team complaint hours open touch",
    "shipping": "deliver delivery postage price",
}

ORDERS = {
    "ORD-5001": {
        "customer_id": "CUST-1001",
        "status": "delivered",
        "days_since_delivery": 12,
        "days_late": 0,
        "shipping_fee_usd": 4.99,
        "items": [{"name": "desk lamp", "price_usd": 35.00}],
    },
    "ORD-5002": {
        "customer_id": "CUST-1002",
        "status": "delivered",
        "days_since_delivery": 2,
        "days_late": 5,
        "shipping_fee_usd": 4.99,
        "items": [
            {"name": "ceramic mug", "price_usd": 14.00},
            {"name": "tea towel", "price_usd": 9.00},
        ],
    },
    "ORD-5003": {
        "customer_id": "CUST-1003",
        "status": "delivered",
        "days_since_delivery": 45,
        "days_late": 0,
        "shipping_fee_usd": 4.99,
        "items": [{"name": "backpack", "price_usd": 60.00}],
    },
    "ORD-5004": {
        "customer_id": "CUST-1003",
        "status": "shipped",
        "shipping_fee_usd": 4.99,
        "items": [{"name": "notebook", "price_usd": 8.00}],
    },
    "ORD-5005": {
        "customer_id": "CUST-1004",
        "status": "delivered",
        "days_since_delivery": 10,
        "days_late": 0,
        "shipping_fee_usd": 4.99,
        "items": [{"name": "headphones", "price_usd": 80.00}],
    },
    "ORD-5006": {
        "customer_id": "CUST-1004",
        "status": "delivered",
        "days_since_delivery": 6,
        "days_late": 3,
        "shipping_fee_usd": 4.99,
        "items": [{"name": "water bottle", "price_usd": 18.00}],
    },
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "lookup_order",
        "description": "Look up one of the signed-in customer's orders by order ID, "
        "for example ORD-1234.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_policy",
        "description": "Search the shop's policies on refunds, damaged items, late delivery "
        "and shipping, and its contact details. Use this before stating any of them.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]


class ToolError(Exception):
    """A tool refused or failed. The message is safe to send to the model."""


class _LookupOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    order_id: str = Field(pattern=r"^ORD-[0-9]{4}$")


class _SearchPolicyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1, max_length=300)


_STOP_WORDS = set(
    "a an and are can do does for how i if in is it my of on or policies policy the to what you "
    "your".split()
)


def _stem(word: str) -> str:
    """Drop common endings, so "returns", "returned" and "returning" all match "return"."""
    stem = re.sub(r"(ing|ed|es|s|e)$", "", word)
    if len(stem) < 3:
        return word
    return re.sub(r"([^aeiouls])\1$", r"\1", stem)


def _words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOP_WORDS}


def _lookup_order(args: _LookupOrderArgs, customer_id: str) -> str:
    order = ORDERS.get(args.order_id)
    # Same reply for "missing" and "not yours", so the tool never confirms another
    # customer's order exists.
    if order is None or order["customer_id"] != customer_id:
        raise ToolError("No order with that ID was found for this customer.")
    visible = {key: value for key, value in order.items() if key != "customer_id"}
    return json.dumps({"order_id": args.order_id, **visible})


def _search_policy(args: _SearchPolicyArgs) -> tuple[str, list[str]]:
    query = _words(args.query)
    # A match on a policy's name or keywords counts twice, so a policy about the topic beats
    # one that only mentions it.
    scores = {
        doc_id: len(query & _words(text)) + 2 * len(query & _words(f"{doc_id} {KEYWORDS[doc_id]}"))
        for doc_id, text in POLICIES.items()
    }
    found = sorted((d for d in scores if scores[d] > 0), key=lambda d: (-scores[d], d))
    # Contact details come on top of the two policies, so neither can push the other out.
    ranked = [d for d in found if d != "contact"][:2] + [d for d in found if d == "contact"]
    return json.dumps([{"doc_id": d, "text": POLICIES[d]} for d in ranked]), ranked


def run_tool(name: str, arguments: Any, customer_id: str) -> tuple[str, list[str]]:
    """Run one allowed tool. Returns its text result and the IDs of any policy docs found."""
    try:
        if name == "lookup_order":
            return _lookup_order(_LookupOrderArgs.model_validate(arguments), customer_id), []
        if name == "search_policy":
            return _search_policy(_SearchPolicyArgs.model_validate(arguments))
    except ValidationError:
        raise ToolError("Invalid arguments for this tool.") from None
    raise ToolError("Unknown tool.")
