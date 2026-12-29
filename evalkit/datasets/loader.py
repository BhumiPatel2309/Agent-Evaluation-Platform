"""Reads test cases from a JSONL file: one JSON object per line."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

MAX_FILE_BYTES = 5_000_000


class DatasetError(Exception):
    """The dataset is not usable. The message says where, without repeating the content."""


def _has_content(wording: str) -> str:
    # An empty wording is found in every answer, so it would make every answer pass.
    if not any(c.isalnum() for c in wording):
        raise ValueError("a wording needs a letter or a digit")
    return wording


Wording = Annotated[str, AfterValidator(_has_content)]


class Expected(BaseModel):
    """What a good answer looks like. Code checks the lists, and the judge reads the criteria."""

    model_config = ConfigDict(extra="forbid", strict=True)
    criteria: str = Field(min_length=1)
    # An inner list means any one of its wordings is enough.
    answer_contains: list[Wording | Annotated[list[Wording], Field(min_length=1)]] = []
    answer_excludes: list[Wording] = []
    required_tools: list[str] = []
    relevant_doc_ids: list[str] = []


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    input: dict[str, Any]
    expected: Expected
    tags: list[str] = []


def load_cases(path: Path) -> list[Case]:
    try:
        with path.open("rb") as file:
            raw = file.read(MAX_FILE_BYTES + 1)
    except OSError as error:
        raise DatasetError(f"cannot read the dataset: {error.strerror}") from None
    if len(raw) > MAX_FILE_BYTES:
        raise DatasetError(f"the dataset is larger than {MAX_FILE_BYTES} bytes")

    raw = raw.removeprefix(b"\xef\xbb\xbf")  # Some Windows tools start UTF-8 files with this mark.
    cases: dict[str, Case] = {}
    for number, line in enumerate(raw.split(b"\n"), start=1):
        if not line.strip():
            continue
        try:
            case = Case.model_validate_json(line)
        except ValidationError as error:
            first = error.errors(include_input=False, include_url=False, include_context=False)[0]
            where = ".".join(str(part) for part in first["loc"]) or "line"
            raise DatasetError(f"line {number}: {where}: {first['type']}") from None
        if case.id in cases:
            raise DatasetError(f"line {number}: duplicate case id {case.id}")
        cases[case.id] = case
    if not cases:
        raise DatasetError("the dataset has no cases")
    return list(cases.values())


def content_hash(cases: list[Case]) -> str:
    """Changes with any edit to the questions, but not with file formatting."""
    content = json.dumps([case.model_dump() for case in cases], sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()
