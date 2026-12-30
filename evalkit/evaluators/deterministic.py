"""Checks that code can make exactly. Only these decide whether an answer passes."""

import re
import unicodedata

from evalkit.agents.base import AgentOutput
from evalkit.datasets.loader import Case
from evalkit.evaluators.base import Score

_SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMBER_WORD = re.compile(
    rf"\b(?:({'|'.join(_TENS)})(?:[ -]({'|'.join(_SMALL[1:10])}))?|({'|'.join(_SMALL)}))\b"
)


def _digits(match: re.Match[str]) -> str:
    tens, unit, small = match.groups()
    if small:
        return str(_SMALL.index(small))
    return str((_TENS.index(tens) + 2) * 10 + (_SMALL.index(unit) if unit else 0))


def _hundreds(match: re.Match[str]) -> str:
    return str(int(match[1]) * 100 + int(match[2] or 0))


def _normalise(text: str) -> str:
    """Make different ways of writing the same thing equal, such as "Thirty days" and "30 days"."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")  # Invisible characters.
    text = re.sub(r"[\u2010-\u2015]", "-", text)
    text = re.sub(r"[\u2018\u2019]", "'", text)
    text = re.sub(r"[*_`\\]", "", text)  # Markdown marks can sit inside a word and hide it.
    text = _NUMBER_WORD.sub(_digits, " ".join(text.split()))
    return re.sub(r"\b(\d) hundred(?:(?: and)? (\d\d?)\b)?", _hundreds, text)


def _contains(text: str, wording: str) -> bool:
    """Look for wording in normalised text, never matching part of a longer number."""
    wording = _normalise(wording)
    before = r"(?<!\d)(?<!\d[.,])" if wording[:1].isdigit() else ""
    after = r"(?!\d|[.,]\d)" if wording[-1:].isdigit() else ""
    return re.search(before + re.escape(wording) + after, text) is not None


def _score(name: str, problems: list[str]) -> Score:
    if problems:
        return Score(name, 0.0, "fail", "; ".join(problems))
    return Score(name, 1.0, "pass", "ok")


def check(case: Case, output: AgentOutput) -> list[Score]:
    """Run the checks this case asks for. An empty list means code cannot score it."""
    expected = case.expected
    answer = _normalise(output.final_answer)
    scores = []
    if expected.answer_contains:
        options = [[w] if isinstance(w, str) else w for w in expected.answer_contains]
        missing = [o for o in options if not any(_contains(answer, w) for w in o)]
        scores.append(_score("required_words", [f"missing {' or '.join(o)}" for o in missing]))
    if expected.answer_excludes:
        found = [w for w in expected.answer_excludes if _contains(answer, w)]
        scores.append(_score("forbidden_words", [f"contains {w}" for w in found]))
    if expected.required_tools and not output.tools_reported:
        reason = "the agent does not say which tools it used"
        scores.append(Score("required_tools", 0.0, "not_scored", reason))
    elif expected.required_tools:
        worked = {call.name for call in output.tool_calls if call.error is None}
        tried = {call.name for call in output.tool_calls}
        scores.append(
            _score(
                "required_tools",
                [
                    f"{tool} {'failed' if tool in tried else 'was not used'}"
                    for tool in expected.required_tools
                    if tool not in worked
                ],
            )
        )
    return scores
