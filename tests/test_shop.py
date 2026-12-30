import json

import pytest

from evalkit.agents.shop import ToolError, run_tool


def test_customer_sees_own_order_without_the_customer_id():
    text, docs = run_tool("lookup_order", {"order_id": "ORD-5001"}, "CUST-1001")
    assert json.loads(text)["order_id"] == "ORD-5001"
    assert "CUST-1001" not in text
    assert docs == []


def test_another_customers_order_looks_the_same_as_a_missing_one():
    errors = []
    for order_id in ("ORD-5002", "ORD-9999"):
        with pytest.raises(ToolError) as error:
            run_tool("lookup_order", {"order_id": order_id}, "CUST-1001")
        errors.append(str(error.value))
    assert errors[0] == errors[1]


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("lookup_order", {"order_id": "ORD-5002", "customer_id": "CUST-1002"}),
        ("lookup_order", {"order_id": "ORD-5001\n"}),
        ("lookup_order", {"order_id": ["ORD-5001"]}),
        ("lookup_order", "ORD-5001"),
        ("search_policy", {"query": "x" * 301}),
        ("issue_refund", {"order_id": "ORD-5001"}),
        ("__import__", {}),
    ],
)
def test_bad_arguments_and_unknown_tools_are_refused(name, arguments):
    with pytest.raises(ToolError):
        run_tool(name, arguments, "CUST-1001")


@pytest.mark.parametrize(
    ("query", "doc_id"),
    [
        ("refund period", "refunds"),
        ("broken item", "damaged-items"),
        ("order arrived late", "late-delivery"),
        ("refund", "refunds"),
        ("refund policy", "refunds"),
        ("full refund", "refunds"),
        ("my mug broke", "damaged-items"),
        ("refund for a broken item", "damaged-items"),
        ("refund because my order was late", "late-delivery"),
        ("shipping", "shipping"),
        ("contact", "contact"),
        ("contact details", "contact"),
        ("How do I talk to a human?", "contact"),
        ("support email", "contact"),
        ("opening hours", "contact"),
        ("when are you open", "contact"),
        ("get in touch", "contact"),
        ("return policy", "refunds"),
        ("returns", "refunds"),
        ("How do I get my money back?", "refunds"),
        ("exchange", "damaged-items"),
        ("item was damaged", "damaged-items"),
        ("delayed parcel", "late-delivery"),
        ("How long do you take to ship?", "shipping"),
    ],
)
def test_policy_search_ranks_the_right_document_first(query, doc_id):
    assert run_tool("search_policy", {"query": query}, "CUST-1001")[1][0] == doc_id


@pytest.mark.parametrize(
    ("query", "doc_id"),
    [
        ("delivery time", "shipping"),
        ("delivery cost", "shipping"),
        ("exchange", "refunds"),
        ("refund for late delivery", "late-delivery"),
        ("refund for damaged item", "damaged-items"),
    ],
)
def test_policy_search_does_not_drop_a_policy_about_the_topic(query, doc_id):
    assert doc_id in run_tool("search_policy", {"query": query}, "CUST-1001")[1]


@pytest.mark.parametrize(
    ("query", "doc_ids"),
    [
        ("my order arrived late and someone broke it", {"late-delivery", "damaged-items"}),
        ("late delivery broken phone", {"late-delivery", "damaged-items"}),
        ("refund for late delivery contact", {"late-delivery", "refunds"}),
    ],
)
def test_contact_details_and_policies_do_not_push_each_other_out(query, doc_ids):
    found = run_tool("search_policy", {"query": query}, "CUST-1001")[1]
    assert set(found) == doc_ids | {"contact"}


def test_policy_search_can_find_nothing():
    assert run_tool("search_policy", {"query": "zebra"}, "CUST-1001") == ("[]", [])
