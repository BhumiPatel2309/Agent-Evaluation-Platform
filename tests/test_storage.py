import os
import sqlite3
import stat

import pytest

from evalkit.agents.base import AgentOutput, ToolCall, Usage
from evalkit.datasets.loader import Case, content_hash
from evalkit.evaluators.base import Judgement, Score
from evalkit.runner.runner import Result
from evalkit.storage.db import StorageError, Store

CASES = [Case(id="a", input={"q": "'; DROP TABLE runs; --"}, expected={"criteria": "x"})]
CONFIG = {"cases": 1, "repeats": 1}
RESULT = Result(
    "a",
    0,
    "fail",
    AgentOutput(
        input_tokens=5,
        cost_usd=0.25,
        retry_reasons=["HTTP 503"],
        final_answer="'; DROP TABLE results; --",
        tool_calls=[ToolCall("lookup_order", {"order_id": "x"}, None, "refused")],
    ),
    None,
    [
        Score("required_words", 0.0, "fail", "missing 30"),
        Score("required_tools", 1.0, "pass", "ok"),
    ],
    Judgement(Score("judge", 0.5, "partial", "nearly"), Usage(output_tokens=9, cost_usd=0.5)),
)


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "results.db")
    yield store
    store.close()


def test_a_run_reads_back_exactly_as_it_was_saved(store):
    run_id = store.start_run("d.jsonl", CASES, "agent-1", CONFIG)
    store.add_result(run_id, RESULT)
    store.finish_run(run_id, "finished")
    run = store.find_run("latest")
    assert (run.dataset_name, run.agent_version, run.status) == ("d.jsonl", "agent-1", "finished")
    assert run.dataset_hash == content_hash(CASES) and run.config == CONFIG
    assert store.results(run_id) == [RESULT]


def test_results_survive_closing_the_file_and_runs_do_not_mix(tmp_path):
    path = tmp_path / "results.db"
    store = Store(path)
    first = store.start_run("d.jsonl", CASES, "agent-1", CONFIG)
    store.add_result(first, RESULT)
    store.close()  # The run never finished, as if the program had crashed.
    store = Store(path)
    second = store.start_run("d.jsonl", CASES, "agent-2", CONFIG)
    assert [run.id for run in store.runs()] == [second, first]
    assert store.find_run(first[:8]).status == "running"
    assert store.results(first) == [RESULT] and store.results(second) == []
    store.close()


def test_a_broken_character_does_not_make_the_file_unreadable(store):
    run_id = store.start_run("d.jsonl", CASES, "agent-1", CONFIG)
    broken = AgentOutput(final_answer="hi \ud83d", tool_calls=[ToolCall("\ud83d", {"a": "\ud83d"})])
    store.add_result(run_id, Result("a", 0, "pass", broken))
    assert store.results(run_id)[0].output.final_answer == "hi ?"


def test_the_dataset_version_follows_the_questions():
    changed = CASES[0].model_copy(update={"input": {"q": "new"}})
    assert content_hash(CASES) == content_hash([CASES[0].model_copy()])
    assert content_hash(CASES) != content_hash([changed])


@pytest.mark.parametrize("wanted", ["zzz", "", "%"])
def test_an_unclear_run_id_is_an_error(store, wanted):
    for _ in range(2):
        store.start_run("d.jsonl", CASES, "agent-1", CONFIG)
    with pytest.raises(StorageError, match="match"):
        store.find_run(wanted)


def test_other_files_are_refused_and_left_alone(tmp_path):
    text = tmp_path / "notes.db"
    text.write_bytes(b"my notes, long enough to not look like an empty file" * 40)
    other = tmp_path / "other.db"
    db = sqlite3.connect(other)
    db.execute("CREATE TABLE mine (x)")
    db.commit()
    db.close()
    for path in (text, other, tmp_path / "no-folder" / "x.db"):
        before = path.read_bytes() if path.exists() else None
        with pytest.raises(StorageError):
            Store(path)
        assert (path.read_bytes() if path.exists() else None) == before


def test_reading_does_not_create_a_file(tmp_path):
    with pytest.raises(StorageError, match="no results file"):
        Store(tmp_path / "x.db", create=False)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.name == "nt", reason="Windows does not use these permissions")
def test_only_the_owner_can_read_the_results(store, tmp_path):
    assert stat.S_IMODE((tmp_path / "results.db").stat().st_mode) == 0o600
