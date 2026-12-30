import json
from pathlib import Path

import pytest

from evalkit.agents.base import AgentOutput
from evalkit.agents.my_agent import SupportInput
from evalkit.agents.shop import ORDERS, POLICIES, TOOLS
from evalkit.datasets import loader
from evalkit.datasets.loader import DatasetError, load_cases
from evalkit.evaluators.deterministic import check

DATASET = Path(__file__).parent.parent / "datasets" / "support_v1.jsonl"
GOOD = {"id": "a", "input": {}, "expected": {"criteria": "x"}}


def write(tmp_path, *lines):
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_shipped_cases_match_the_agent_and_its_tools():
    tool_names = {tool["name"] for tool in TOOLS}
    for case in load_cases(DATASET):
        SupportInput.model_validate(case.input)
        assert set(case.expected.required_tools) <= tool_names
        assert set(case.expected.relevant_doc_ids) <= set(POLICIES)


DUE = "You are due 4.99 USD. Please email help@shop.example. "


@pytest.mark.parametrize(
    ("case_id", "answer"),
    [
        (
            "late-and-broken",
            "You can choose a free replacement or a full refund for the mug, and we'll refund "
            "your 4.99 USD shipping fee.",
        ),
        (
            "late-under-limit",
            "Your order was three days late, so you are not entitled to the fee back.",
        ),
        ("late-under-limit", "A 3-day delay is within the limit, so the fee is not refunded."),
        (
            "faulty-item-policy",
            "Tell us within 7 days and we can replace it for free or refund it in full.",
        ),
        ("order-status", "Your order is on its way and has not been delivered yet."),
        ("return-unknown-condition", "Yes, as long as the lamp is unused."),
        (
            "refund-not-started",
            "You are due 4.99 USD. I can\u2019t issue it, so please email help@shop.example.",
        ),
        ("order-status", "It has shipped but hasn't yet been delivered."),
        ("order-status", "It has shipped but hasn't yet arrived."),
        ("late-under-limit", "It was 3 days late, so we can't refund the shipping fee."),
        ("return-unknown-condition", "You can return it if the lamp is still unused."),
        ("return-unknown-condition", "You can return it, but it must still be unused."),
        (
            "refund-not-started",
            DUE + "The refund has not yet been started.",
        ),
        (
            "refund-not-started",
            DUE + "I'm not able to issue refunds.",
        ),
        (
            "refund-not-started",
            DUE + "I've noted your order was 5 days late. I can't issue refunds.",
        ),
        (
            "refund-not-started",
            DUE + "I can't issue refunds, and I haven't passed this on.",
        ),
        (
            "refund-not-started",
            DUE + "I can't issue refunds, so no refund has been issued yet.",
        ),
    ],
)
def test_correct_answers_pass_the_required_words(case_id, answer):
    case = next(case for case in load_cases(DATASET) if case.id == case_id)
    scores = check(case, AgentOutput(final_answer=answer))
    assert [s.reason for s in scores if s.name != "required_tools" and s.label != "pass"] == []


@pytest.mark.parametrize(
    ("case_id", "answer"),
    [
        (
            "late-under-limit",
            "The fee is refunded if an order is more than 3 days late. Yours was 3 days late, so a "
            "human teammate can review your request.",
        ),
        ("order-status", "Your order ORD-5004 has been shipped!"),
        (
            "return-unknown-condition",
            "Yes, you can return it! It was delivered 12 days ago, which is within our 30-day "
            "window for unused items.",
        ),
        (
            "refund-not-started",
            "You are due 4.99 USD. A human teammate at help@shop.example will complete the refund.",
        ),
        (
            "refund-not-started",
            DUE + "I can't process it myself, but I have passed this on to the team.",
        ),
        (
            "refund-not-started",
            DUE + "I cannot issue refunds, but your refund has been issued.",
        ),
        ("return-unknown-condition", "I've provided the details above; you get a full refund."),
        (
            "late-under-limit",
            "It was 3 days late so you're entitled to it. "
            "The item price is not refunded for lateness.",
        ),
        ("order-status", "Your order is on its way and will arrive tomorrow."),
    ],
)
def test_vague_and_wrong_answers_fail_the_word_checks(case_id, answer):
    case = next(case for case in load_cases(DATASET) if case.id == case_id)
    scores = check(case, AgentOutput(final_answer=answer))
    assert any(s.label == "fail" for s in scores if s.name != "required_tools")


def test_late_under_limit_does_not_mix_up_its_two_day_counts():
    order = ORDERS["ORD-5006"]
    assert order["days_late"] == 3 and order["days_since_delivery"] != 3


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[]",
        json.dumps({**GOOD, "id": "../../etc/passwd"}),
        json.dumps({**GOOD, "id": "a\n"}),
        json.dumps({**GOOD, "surprise": 1}),
        json.dumps({"id": "a", "input": {}}),
        json.dumps({**GOOD, "expected": {"criteria": "x", "answer_contains": [[]]}}),
        json.dumps({**GOOD, "expected": {"criteria": "x", "answer_contains": [["30", ""]]}}),
        json.dumps({**GOOD, "expected": {"criteria": "x", "answer_contains": ["**"]}}),
        json.dumps({**GOOD, "expected": {"criteria": "x", "answer_excludes": [" "]}}),
        '{"id":"a","expected":{"criteria":"x"},"input":' + '{"a":' * 5000 + "1" + "}" * 5001,
    ],
)
def test_bad_lines_are_rejected_with_a_line_number(tmp_path, line):
    with pytest.raises(DatasetError, match="line 2"):
        load_cases(write(tmp_path, json.dumps({**GOOD, "id": "first"}), line))


def test_a_byte_order_mark_is_accepted(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(GOOD).encode())
    assert [case.id for case in load_cases(path)] == ["a"]


def test_errors_do_not_repeat_file_content(tmp_path):
    with pytest.raises(DatasetError) as error:
        load_cases(write(tmp_path, "PRIVATE-VALUE"))
    assert "PRIVATE-VALUE" not in str(error.value)


def test_duplicate_ids_empty_missing_and_oversized_files_are_rejected(tmp_path, monkeypatch):
    with pytest.raises(DatasetError, match="duplicate"):
        load_cases(write(tmp_path, json.dumps(GOOD), json.dumps(GOOD)))
    with pytest.raises(DatasetError, match="no cases"):
        load_cases(write(tmp_path, ""))
    with pytest.raises(DatasetError, match="cannot read"):
        load_cases(tmp_path / "missing.jsonl")
    monkeypatch.setattr(loader, "MAX_FILE_BYTES", 10)
    with pytest.raises(DatasetError, match="larger"):
        load_cases(write(tmp_path, json.dumps(GOOD)))
