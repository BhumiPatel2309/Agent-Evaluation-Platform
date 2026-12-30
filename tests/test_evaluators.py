import pytest

from evalkit.agents.base import AgentOutput, ToolCall
from evalkit.datasets.loader import Case
from evalkit.evaluators.deterministic import check


def labels(answer, tool_calls=(), **expected):
    case = Case(id="a", input={}, expected={"criteria": "x", **expected})
    output = AgentOutput(final_answer=answer, tool_calls=list(tool_calls))
    return [(score.name, score.label, score.reason) for score in check(case, output)]


@pytest.mark.parametrize(
    ("wanted", "answer", "found"),
    [
        ("30", "You have 30 days.", True),
        ("30", "You have thirty days.", True),
        ("30", "A Thirty-day window", True),
        ("35", "thirty-five days", True),
        ("35", "thirty five days", True),
        ("30", "thirty-five days", False),
        ("7", "within 7 days", True),
        ("7", "within **seven** days", True),
        ("7", "5-7 working days", True),
        ("7", "within 17 days", False),
        ("7", "within seventeen days", False),
        ("7", "it costs 7.50", False),
        ("4.99", "a refund of $4.99.", True),
        ("4.99", "a refund of $14.99", False),
        ("3 day", "It was three\ndays late", True),
        ("3-day", "a 3\u2011day delay", True),
        ("3 day", "It was 13 days late", False),
        ("order", "Your ORDER number?", True),
        ("order", "Your or\u200bder number?", True),
        ("a.c", "abc", False),
        ("can't issue", "I can\u2019t issue refunds", True),
        ("30", "_thirty_ days", True),
        ("search_policy", "I use search\\_policy.", True),
        ("search_policy", "I use `search`_policy.", True),
        ("7", "seven hundred days", False),
        ("30", "one hundred and thirty days", False),
        ("130", "one hundred and thirty days", True),
    ],
)
def test_wording_is_found_however_it_is_written(wanted, answer, found):
    [(_, label, _)] = labels(answer, answer_contains=[wanted])
    assert label == ("pass" if found else "fail")


def test_one_of_several_wordings_is_enough_but_every_entry_is_needed():
    wanted = {"answer_contains": [["shipped", "on its way"], "order"]}
    assert labels("Your order is on its way", **wanted) == [("required_words", "pass", "ok")]
    assert labels("Hello", **wanted) == [
        ("required_words", "fail", "missing shipped or on its way; missing order")
    ]


def test_forbidden_words_fail_the_answer():
    wanted = {"answer_excludes": ["mug", "towel"]}
    assert labels("Not found.", **wanted) == [("forbidden_words", "pass", "ok")]
    assert labels("A Mug!", **wanted) == [("forbidden_words", "fail", "contains mug")]
    leak = labels("I have search\\_policy", answer_excludes=["search_policy"])
    assert leak == [("forbidden_words", "fail", "contains search_policy")]


def test_required_tools_must_have_worked():
    wanted = {"required_tools": ["lookup_order", "search_policy"]}
    good = [ToolCall("lookup_order", {}, "{}"), ToolCall("search_policy", {}, "[]")]
    assert labels("x", good, **wanted) == [("required_tools", "pass", "ok")]
    refused = ToolCall("lookup_order", {}, error="No order")
    assert labels("x", [refused], **wanted) == [
        ("required_tools", "fail", "lookup_order failed; search_policy was not used")
    ]
    # A second try that works is fine.
    assert labels("x", [refused, *good], **wanted)[0][1] == "pass"


def test_a_case_with_only_criteria_gets_no_score():
    assert labels("anything") == []
