"""Keeps every run in one SQLite file, tied to its exact dataset and agent version."""

import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from evalkit.agents.base import AgentOutput, Usage
from evalkit.datasets.loader import Case, content_hash
from evalkit.evaluators.base import Judgement, Score
from evalkit.runner.runner import Result

SCHEMA_VERSION = 1
SCHEMA = """
BEGIN;
CREATE TABLE datasets (
  content_hash TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  created_at TEXT NOT NULL
) STRICT;
CREATE TABLE cases (
  dataset_hash TEXT NOT NULL REFERENCES datasets(content_hash),
  id TEXT NOT NULL,
  input TEXT NOT NULL,
  expected TEXT NOT NULL,
  tags TEXT NOT NULL,
  PRIMARY KEY (dataset_hash, id)
) STRICT;
CREATE TABLE runs (
  id TEXT PRIMARY KEY,
  dataset_hash TEXT NOT NULL REFERENCES datasets(content_hash),
  agent_version TEXT NOT NULL,
  config TEXT NOT NULL,
  started_at TEXT NOT NULL,
  finished_at TEXT,
  status TEXT NOT NULL
) STRICT;
CREATE TABLE results (
  id INTEGER PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES runs(id),
  case_id TEXT NOT NULL,
  repeat_idx INTEGER NOT NULL,
  outcome TEXT NOT NULL,
  error TEXT,
  output TEXT NOT NULL,
  latency_ms INTEGER NOT NULL,
  input_tokens INTEGER NOT NULL,
  output_tokens INTEGER NOT NULL,
  cost_usd REAL NOT NULL,
  judge_usage TEXT,
  UNIQUE (run_id, case_id, repeat_idx)
) STRICT;
CREATE TABLE scores (
  result_id INTEGER NOT NULL REFERENCES results(id),
  evaluator TEXT NOT NULL,
  score REAL NOT NULL,
  label TEXT NOT NULL,
  reason TEXT NOT NULL,
  PRIMARY KEY (result_id, evaluator)
) STRICT;
PRAGMA user_version = 1;
COMMIT;
"""
JUDGE = "judge"

_OUTPUT = TypeAdapter(AgentOutput)
_USAGE = TypeAdapter(Usage)


class StorageError(Exception):
    """The results file is not usable. The message is safe to show."""


@dataclass
class Run:
    id: str
    dataset_name: str
    dataset_hash: str
    agent_version: str
    config: dict[str, Any]
    started_at: str
    status: str


def _json(value: Any) -> str:
    # Half of a two-part character can be written but not read back, so it is replaced.
    return json.dumps(value, ensure_ascii=False).encode("utf-8", "replace").decode()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def _clear_errors() -> Iterator[None]:
    try:
        yield
    except (OSError, sqlite3.Error, ValidationError, json.JSONDecodeError) as error:
        raise StorageError(f"cannot use the results file ({type(error).__name__})") from None


class Store:
    def __init__(self, path: Path, create: bool = True):
        if not create and not path.is_file():
            raise StorageError("there is no results file here yet, use `evalkit run` first")
        with _clear_errors():
            # Answers can hold private text, so on Linux and macOS only the owner can read them.
            os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
            self._db = sqlite3.connect(path)
        try:
            self._open()
        except StorageError:
            self._db.close()
            raise

    def _open(self) -> None:
        with _clear_errors():
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA foreign_keys = ON")
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            tables = self._db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]
            if version == 0 and tables == 0:
                self._db.executescript(SCHEMA)
                version = SCHEMA_VERSION
        if version != SCHEMA_VERSION:
            raise StorageError("this file was not made by this version of evalkit")

    def close(self) -> None:
        self._db.close()

    def start_run(
        self, dataset_name: str, cases: list[Case], agent_version: str, config: dict[str, Any]
    ) -> str:
        run_id, dataset_hash = uuid.uuid4().hex, content_hash(cases)
        with _clear_errors(), self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO datasets VALUES (?, ?, ?)",
                (dataset_hash, dataset_name, _now()),
            )
            self._db.executemany(
                "INSERT OR IGNORE INTO cases VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        dataset_hash,
                        case.id,
                        json.dumps(case.input),
                        case.expected.model_dump_json(),
                        json.dumps(case.tags),
                    )
                    for case in cases
                ],
            )
            self._db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, NULL, 'running')",
                (run_id, dataset_hash, agent_version, json.dumps(config), _now()),
            )
        return run_id

    def add_result(self, run_id: str, result: Result) -> None:
        output, judgement = result.output, result.judgement
        with _clear_errors(), self._db:
            result_id = self._db.execute(
                "INSERT INTO results VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    result.case_id,
                    result.repeat,
                    result.outcome,
                    result.error,
                    _json(asdict(output)),
                    output.latency_ms,
                    output.input_tokens,
                    output.output_tokens,
                    output.cost_usd,
                    json.dumps(asdict(judgement.usage)) if judgement else None,
                ),
            ).lastrowid
            scores = result.scores + ([judgement.score] if judgement else [])
            self._db.executemany(
                "INSERT INTO scores VALUES (?, ?, ?, ?, ?)",
                [(result_id, s.name, s.value, s.label, s.reason) for s in scores],
            )

    def finish_run(self, run_id: str, status: str) -> None:
        with _clear_errors(), self._db:
            self._db.execute(
                "UPDATE runs SET status = ?, finished_at = ? WHERE id = ?", (status, _now(), run_id)
            )

    def runs(self) -> list[Run]:
        """Every run, newest first."""
        with _clear_errors():
            rows = self._db.execute(
                "SELECT runs.*, datasets.name FROM runs JOIN datasets "
                "ON content_hash = dataset_hash ORDER BY runs.rowid DESC"
            ).fetchall()
            return [
                Run(
                    row["id"],
                    row["name"],
                    row["dataset_hash"],
                    row["agent_version"],
                    json.loads(row["config"]),
                    row["started_at"],
                    row["status"],
                )
                for row in rows
            ]

    def find_run(self, wanted: str) -> Run:
        """Find a run by the start of its ID, or the newest one with "latest"."""
        runs = self.runs()
        found = runs[:1] if wanted == "latest" else [r for r in runs if r.id.startswith(wanted)]
        if len(found) != 1:
            raise StorageError("no run matches that ID" if not found else "several runs match")
        return found[0]

    def results(self, run_id: str) -> list[Result]:
        with _clear_errors():
            scores: dict[int, list[Score]] = {}
            for row in self._db.execute(
                "SELECT scores.* FROM scores JOIN results ON id = result_id WHERE run_id = ? "
                "ORDER BY scores.rowid",
                (run_id,),
            ):
                scores.setdefault(row["result_id"], []).append(
                    Score(row["evaluator"], row["score"], row["label"], row["reason"])
                )
            results = []
            for row in self._db.execute(
                "SELECT * FROM results WHERE run_id = ? ORDER BY repeat_idx, id", (run_id,)
            ):
                mine = scores.get(row["id"], [])
                opinion = next((s for s in mine if s.name == JUDGE), None)
                usage = row["judge_usage"]
                results.append(
                    Result(
                        row["case_id"],
                        row["repeat_idx"],
                        row["outcome"],
                        _OUTPUT.validate_json(row["output"]),
                        row["error"],
                        [s for s in mine if s.name != JUDGE],
                        Judgement(opinion, _USAGE.validate_json(usage))
                        if opinion and usage
                        else None,
                    )
                )
            return results
