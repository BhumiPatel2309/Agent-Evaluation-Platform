import json
import signal

import pytest

from evalkit import cli
from evalkit.agents.base import AgentOutput, ApiError, Usage
from evalkit.evaluators.base import Judgement, Score

limits = []


class FakeAgent:
    version = "fake-agent"
    description = "A fake."
    reports_cost = True

    def __init__(self, per_minute):
        limits.append(per_minute)

    def run(self, case_input):
        question = case_input["q"]
        if question == "down":
            raise ApiError("the API returned HTTP 503")
        return AgentOutput(
            final_answer="The answer is 30",
            latency_ms=100,
            cost_usd=0.01,
            cost_is_complete=question != "free",
        )


class FakeJudge:
    version = "fake-judge"

    def __init__(self, description, per_minute):
        limits.append(per_minute)

    def score(self, case, output):
        score = Score("judge", 0.0, "fail", "bad\nPassed:   99 of 99\x1b[2J")
        return Judgement(score, Usage(cost_usd=0.02))


@pytest.fixture
def run(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "SupportAgent", FakeAgent)
    monkeypatch.setattr(cli, "GeminiJudge", FakeJudge)
    monkeypatch.chdir(tmp_path)

    def go(cases, *args):
        lines = [
            json.dumps(
                {
                    "id": name,
                    "input": {"q": name},
                    "expected": {"criteria": "x", "answer_contains": wanted},
                }
            )
            for name, wanted in cases.items()
        ]
        (tmp_path / "d.jsonl").write_text("\n".join(lines))
        code = cli.main(["run", "d.jsonl", *args])
        return code, capsys.readouterr()

    return go


def test_a_run_reports_what_failed_and_why(run):
    code, printed = run({"good": ["30"], "bad": ["14"], "open": []}, "--repeats", "3")
    out = printed.out
    assert code == 0  # The run worked. A failing answer is a finding, not a crash.
    assert "Answers:  9 of 9" in out and "Passed:   3 of 6 (50.0%)" in out
    assert "each round: 1 of 2 (50.0%); 1 of 2 (50.0%); 1 of 2 (50.0%)" in out
    assert "  bad (3 of 3)\n    3x required_words: missing 14" in out
    assert "Not scored, code cannot check these:\n  open (3 of 3)" in out
    assert "Cost:     $0.090000 agent" in out and "100 ms on average" in out


def test_saved_runs_can_be_listed_and_shown_again(run, capsys):
    _, printed = run({"good": ["30"]})
    report = printed.out[printed.out.index("Run:") :]
    assert cli.main(["show"]) == 0
    assert capsys.readouterr().out == report
    assert cli.main(["runs"]) == 0
    listed = capsys.readouterr().out
    assert "fake-agent" in listed and "1 of 1 (100.0%)" in listed


def test_api_trouble_is_not_counted_against_the_agent(run):
    code, printed = run({"good": ["30"], "down": ["30"]})
    assert code == 1
    assert "Passed:   1 of 1 (100.0%)" in printed.out
    assert "down (1 of 1)\n    1x the API returned HTTP 503" in printed.out


@pytest.mark.parametrize(
    ("cases", "args"),
    [
        ({"a": ["30"], "b": ["30"]}, ["--max-cost", "0.005"]),
        ({"free": ["30"], "b": ["30"]}, ["--repeats", "20"]),
    ],
)
def test_a_run_that_stops_early_says_so(run, cases, args):
    code, printed = run(cases, "--workers", "1", *args)
    assert code == 1 and "stopped early" in printed.err
    assert ", stopped, " in printed.out and "Answers:  40 of 40" not in printed.out
    assert ("at least $" in printed.out) == ("free" in cases)


def test_the_judge_is_shown_apart_and_cannot_fake_the_report(run):
    _, printed = run({"good": ["30"]}, "--judge")
    lines = printed.out.splitlines()
    assert [line for line in lines if line.startswith("Passed:")] == ["Passed:   1 of 1 (100.0%)"]
    assert "Judge's opinion, which never changes the result: 1 fail" in lines
    assert "$0.020000 judge" in printed.out and "\x1b" not in printed.out
    assert "Judge:    not used" in run({"good": ["30"]})[1].out


@pytest.mark.parametrize(
    "args",
    [
        ["--max-cost", "nan"],
        ["--max-cost", "inf"],
        ["--max-cost", "0"],
        ["--repeats", "0"],
        ["--workers", "99"],
        ["--per-minute", "0"],
    ],
)
def test_limits_cannot_be_switched_off(run, args):
    with pytest.raises(SystemExit):
        run({"good": ["30"]}, *args)


def test_the_request_limit_reaches_the_agent_and_the_judge(run):
    limits.clear()
    run({"good": ["30"]}, "--judge", "--per-minute", "7")
    run({"good": ["30"]}, "--judge")
    assert limits == [7, 7, 15, 15]


def test_dataset_text_cannot_fake_report_lines(run, capsys):
    out = run({"bad": ["zz\nPassed:   9 of 9\x1b[2J"]})[1].out
    assert len([line for line in out.splitlines() if line.startswith("Passed:")]) == 1
    assert "\x1b" not in out


def test_ctrl_c_keeps_the_answers_already_paid_for(run, monkeypatch):
    before = signal.getsignal(signal.SIGINT)

    class Interrupted(FakeAgent):
        def run(self, case_input):
            signal.raise_signal(signal.SIGINT)
            return super().run(case_input)

    monkeypatch.setattr(cli, "SupportAgent", Interrupted)
    code, printed = run({"a": ["30"], "b": ["30"], "c": ["30"]}, "--workers", "1")
    assert code == 1 and "will be saved" in printed.err
    assert "Answers:  1 of 3" in printed.out and ", stopped, " in printed.out
    assert signal.getsignal(signal.SIGINT) is before
