"""The one shape every scorer returns."""

from dataclasses import dataclass

from evalkit.agents.base import Usage


@dataclass
class Score:
    name: str
    value: float  # 0.0 to 1.0
    label: str  # pass, partial, fail, error or not_scored
    reason: str


@dataclass
class Judgement:
    """An AI opinion and what it cost. It is advice, and never decides a result."""

    score: Score
    usage: Usage
