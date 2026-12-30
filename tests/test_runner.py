import threading
import time

import pytest

from evalkit.agents.base import AgentError, AgentOutput, ApiError, Usage
from evalkit.datasets.loader import Case
from evalkit.evaluators.base import Judgement, Score
from evalkit.runner.runner import run_suite

CASES = [
    Case(id=name, input={"n": name}, expected={"criteria": "x", "answer_contains": ["yes"]})
    for name in ("a", "b", "c")
]


class FakeAgent:
    version = "fake"
    description = "A fake."
    reports_cost = True

    def __init__(self, answer="yes", cost=0.01, error=None, complete=True):
        self.answer, self.cost, self.error, self.complete = answer, cost, error, complete
        self.calls = []

    def run(self, case_input):
        self.calls.append(case_input["n"])
        output = AgentOutput(
            final_answer=self.answer, cost_usd=self.cost, cost_is_complete=self.complete
        )
        if self.error:
            self.error.output = output
            raise self.error
        return output


class FakeJudge:
    version = "fake"

    def __init__(self, label="fail", cost=0.0, complete=True):
        self.label, self.cost, self.complete = label, cost, complete

    def score(self, case, output):
        return Judgement(
            Score("judge", 0.0, self.label, "because"),
            Usage(cost_usd=self.cost, cost_is_complete=self.complete),
        )


def run(agent, repeats=1, workers=1, max_cost=1.0, judge=None, cases=CASES):
    return list(run_suite(agent, cases, repeats, workers, max_cost, judge))


def test_every_case_runs_once_per_repeat_in_full_rounds():
    agent = FakeAgent()
    results = run(agent, repeats=2)
    assert agent.calls == ["a", "b", "c", "a", "b", "c"]
    assert [(r.case_id, r.repeat) for r in results][3:] == [("a", 1), ("b", 1), ("c", 1)]


@pytest.mark.parametrize(
    ("agent", "outcome"),
    [
        (FakeAgent("yes"), "pass"),
        (FakeAgent("no"), "fail"),
        (FakeAgent(error=AgentError("gave up")), "fail"),
        (FakeAgent(error=ApiError("HTTP 503")), "api_error"),
    ],
)
def test_outcomes_separate_bad_answers_from_api_trouble(agent, outcome):
    result = run(agent)[0]
    assert result.outcome == outcome
    assert result.error == (str(agent.error) if agent.error else None)
    assert result.output.cost_usd == 0.01


def test_a_case_code_cannot_check_is_not_a_pass():
    case = Case(id="a", input={"n": "a"}, expected={"criteria": "x"})
    assert run(FakeAgent(), cases=[case])[0].outcome == "not_scored"


@pytest.mark.parametrize(("answer", "outcome"), [("yes", "pass"), ("no", "fail")])
@pytest.mark.parametrize("opinion", ["pass", "partial", "fail", "error"])
def test_the_judge_never_changes_the_outcome(answer, outcome, opinion):
    result = run(FakeAgent(answer), judge=FakeJudge(opinion))[0]
    assert result.outcome == outcome
    assert result.judgement.score.label == opinion


def test_nothing_new_starts_once_the_money_is_spent():
    agent = FakeAgent(cost=0.4)
    assert len(run(agent, repeats=5, max_cost=1.0)) == 3
    # The judge's spending counts too, and so does a failed answer's.
    assert len(run(FakeAgent(cost=0.1), repeats=5, judge=FakeJudge(cost=0.4))) == 2
    assert len(run(FakeAgent(cost=0.5, error=AgentError("x")), repeats=5)) == 2


def test_an_agent_that_never_reports_costs_is_asked_everything():
    agent = FakeAgent(cost=0.0, complete=False)
    agent.reports_cost = False
    assert len(run(agent, repeats=3)) == 9
    # The judge's costs are still watched.
    assert len(run(agent, repeats=3, judge=FakeJudge(complete=False))) == 3
    assert len(run(agent, repeats=3, max_cost=0.5, judge=FakeJudge(cost=0.3))) == 2


@pytest.mark.parametrize(("answer", "outcome"), [("yes", "not_scored"), ("no", "fail")])
def test_unreported_tools_are_never_a_pass(answer, outcome):
    expected = {"criteria": "x", "answer_contains": ["yes"], "required_tools": ["search"]}
    agent = FakeAgent()
    agent.run = lambda _: AgentOutput(final_answer=answer, tools_reported=False)
    [result] = run(agent, cases=[Case(id="a", input={}, expected=expected)])
    assert result.outcome == outcome
    assert result.scores[-1].reason == "the agent does not say which tools it used"


def test_unknown_costs_stop_the_run():
    assert len(run(FakeAgent(complete=False), repeats=5)) == 3
    assert len(run(FakeAgent(), repeats=5, judge=FakeJudge(complete=False))) == 3


def test_stopping_starts_nothing_new_but_keeps_answers_in_progress():
    stop = threading.Event()
    both_started = threading.Barrier(2, timeout=5)

    class Stopped(FakeAgent):
        def run(self, case_input):
            both_started.wait()
            stop.set()
            return super().run(case_input)

    agent = Stopped()
    assert len(list(run_suite(agent, CASES, 5, 2, 1.0, None, stop))) == 2


def test_a_crash_does_not_lose_the_other_answers():
    both_started = threading.Barrier(2, timeout=5)

    class Crashing(FakeAgent):
        def run(self, case_input):
            both_started.wait()
            if case_input["n"] == "a":
                raise TypeError("a bug")
            time.sleep(0.3)  # Still working when the other one crashes.
            return super().run(case_input)

    kept = []
    with pytest.raises(TypeError, match="a bug"):
        for result in run_suite(Crashing(), CASES, 1, 2, 1.0):
            kept.append(result.case_id)
    assert kept == ["b"]


def test_cases_run_at_the_same_time_up_to_the_limit():
    # Passes only when two calls are in progress together. A third would break the barrier's count.
    barrier = threading.Barrier(2, timeout=5)
    lock, now, most = threading.Lock(), [0], [0]

    class Meeting(FakeAgent):
        def run(self, case_input):
            with lock:
                now[0] += 1
                most[0] = max(most[0], now[0])
            barrier.wait()
            with lock:
                now[0] -= 1
            return super().run(case_input)

    assert len(run(Meeting(), repeats=2, workers=2)) == 6
    assert most[0] == 2
