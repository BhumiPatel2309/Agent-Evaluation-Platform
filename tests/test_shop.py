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


def test_policy_search_can_find_nothing():
    assert run_tool("search_policy", {"query": "zebra"}, "CUST-1001") == ("[]", [])
