"""Asks the agent every question and scores the answers, within a spending limit."""

from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Protocol

from evalkit.agents.base import Agent, AgentError, AgentOutput, ApiError
from evalkit.datasets.loader import Case
from evalkit.evaluators.base import Judgement, Score
from evalkit.evaluators.deterministic import check

# An outcome. The security scanner mistakes it for a password.
PASS = "pass"  # noqa: S105 # nosec
FAIL = "fail"
API_ERROR = "api_error"  # The API was unavailable, which says nothing about the agent.
NOT_SCORED = "not_scored"  # No code check applies, so this is never counted as a pass.


class Judge(Protocol):
    version: str

    def score(self, case: Case, output: AgentOutput) -> Judgement: ...


@dataclass
class Result:
    case_id: str
    repeat: int
    outcome: str
    output: AgentOutput
    error: str | None = None
    scores: list[Score] = field(default_factory=list)
    judgement: Judgement | None = None


def run_case(agent: Agent, judge: Judge | None, case: Case, repeat: int) -> Result:
    try:
        output = agent.run(case.input)
    except AgentError as error:
        outcome = API_ERROR if isinstance(error, ApiError) else FAIL
        return Result(case.id, repeat, outcome, error.output or AgentOutput(), str(error))
    scores = check(case, output)
    if not scores:
        outcome = NOT_SCORED
    else:
        outcome = PASS if all(score.label == "pass" for score in scores) else FAIL
    # The outcome is already decided here, so the judge cannot change it.
    judgement = judge.score(case, output) if judge else None
    return Result(case.id, repeat, outcome, output, None, scores, judgement)


def run_suite(
    agent: Agent,
    cases: list[Case],
    repeats: int,
    workers: int,
    max_cost_usd: float,
    judge: Judge | None = None,
) -> Iterator[Result]:
    """Yield results as they finish. Yields fewer than asked for if the limit is reached.

    Work already in progress is finished, so the total can end slightly over the limit.
    """
    jobs = iter([(case, repeat) for repeat in range(repeats) for case in cases])
    running: set[Future[Result]] = set()
    spent, can_track_cost = 0.0, True
    with ThreadPoolExecutor(workers) as pool:
        while True:
            while len(running) < workers and can_track_cost and spent < max_cost_usd:
                job = next(jobs, None)
                if job is None:
                    break
                running.add(pool.submit(run_case, agent, judge, *job))
            if not running:
                return
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                used = [result.output] + ([result.judgement.usage] if result.judgement else [])
                spent += sum(usage.cost_usd for usage in used)
                # Without a known cost the limit means nothing, so nothing new is started.
                can_track_cost &= all(usage.cost_is_complete for usage in used)
                yield result
