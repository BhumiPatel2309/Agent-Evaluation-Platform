import json
from pathlib import Path

import pytest

from evalkit.agents.my_agent import SupportInput
from evalkit.agents.shop import POLICIES, TOOLS
from evalkit.datasets import loader
from evalkit.datasets.loader import DatasetError, load_cases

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


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[]",
        json.dumps({**GOOD, "id": "../../etc/passwd"}),
        json.dumps({**GOOD, "id": "a\n"}),
        json.dumps({**GOOD, "surprise": 1}),
        json.dumps({"id": "a", "input": {}}),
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
