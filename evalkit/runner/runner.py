"""Asks the agent every question and scores the answers, within a spending limit."""

import threading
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
MAX_UNKNOWN_COSTS = 3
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
    labels = {score.label for score in scores}
    if FAIL in labels:
        outcome = FAIL
    else:
        # A pass needs at least one check, and every check has to pass.
        outcome = PASS if labels == {PASS} else NOT_SCORED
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
    stop: threading.Event | None = None,
) -> Iterator[Result]:
    """Yield results as they finish. Yields fewer if the limit is reached or stop is set.

    Answers in progress are already being paid for, so they are always finished and yielded.
    That means the total can end slightly over the limit.
    """
    jobs = iter([(case, repeat) for repeat in range(repeats) for case in cases])
    running: set[Future[Result]] = set()
    spent, unknown_costs = 0.0, 0
    crash: BaseException | None = None
    with ThreadPoolExecutor(workers) as pool:
        while True:
            while (
                len(running) < workers
                and spent < max_cost_usd
                # When costs keep going missing, the spending limit means nothing.
                and unknown_costs < MAX_UNKNOWN_COSTS
                and crash is None
                and not (stop and stop.is_set())
            ):
                job = next(jobs, None)
                if job is None:
                    break
                running.add(pool.submit(run_case, agent, judge, *job))
            if not running:
                if crash:
                    raise crash
                return
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                if error := future.exception():
                    crash = crash or error
                    continue
                result = future.result()
                used = [result.judgement.usage] if result.judgement else []
                if agent.reports_cost:
                    used.append(result.output)
                spent += sum(usage.cost_usd for usage in used)
                unknown_costs += not all(usage.cost_is_complete for usage in used)
                yield result
