"""Command line entry point."""

import argparse
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from evalkit.agents.base import Agent, AgentError
from evalkit.agents.http_agent import HttpAgent
from evalkit.agents.my_agent import SupportAgent
from evalkit.datasets.loader import DatasetError, load_cases
from evalkit.evaluators import deterministic
from evalkit.evaluators.judge import GeminiJudge
from evalkit.fingerprint import fingerprint
from evalkit.gemini import DEFAULT_PER_MINUTE
from evalkit.report import case_report, pass_rate, printable, run_report
from evalkit.runner.runner import API_ERROR, run_suite
from evalkit.storage.db import StorageError, Store


@contextmanager
def _stop_on_interrupt() -> Iterator[threading.Event]:
    """The first Ctrl+C asks the run to finish what it started. A second one quits at once."""
    stop = threading.Event()
    before = signal.getsignal(signal.SIGINT)

    def ask(*_: object) -> None:
        stop.set()
        signal.signal(signal.SIGINT, before)
        print("stopping, the answers in progress will be saved", file=sys.stderr)

    signal.signal(signal.SIGINT, ask)
    try:
        yield stop
    finally:
        signal.signal(signal.SIGINT, before)


def _between(kind: type, low: float, high: float) -> Callable[[str], float]:
    def parse(text: str) -> float:
        value = kind(text)
        if not low <= value <= high:  # Also refuses "nan", which would switch a limit off.
            raise argparse.ArgumentTypeError(f"must be from {low} to {high}")
        return value

    return parse


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evalkit")
    commands = parser.add_subparsers(dest="command", required=True)

    run_case = commands.add_parser("run-case", help="ask one question and show the answer")
    run_case.add_argument("dataset", type=Path)
    run_case.add_argument("case_id")
    run_case.set_defaults(action=_run_case)

    run = commands.add_parser("run", help="ask every question, score the answers and save them")
    run.add_argument("dataset", type=Path)
    run.add_argument("--repeats", type=_between(int, 1, 20), default=1, help="rounds (default 1)")
    run.add_argument("--workers", type=_between(int, 1, 16), default=4, help="at once (default 4)")
    run.add_argument(
        "--per-minute",
        type=_between(int, 1, 10_000),
        default=DEFAULT_PER_MINUTE,
        metavar="N",
        help=f"most requests a minute to each model (default {DEFAULT_PER_MINUTE}, the free limit)",
    )
    run.add_argument(
        "--max-cost",
        type=_between(float, 0.001, 20),
        default=0.50,
        metavar="USD",
        help="start nothing new after spending this much (default 0.50)",
    )
    run.add_argument(
        "--judge",
        action="store_true",
        help="also send everything to Gemini for an opinion, which never decides",
    )
    run.set_defaults(action=_run)

    for command in (run_case, run):
        command.add_argument(
            "--agent", type=Path, metavar="FILE", help="your agent's TOML file (default: the demo)"
        )

    runs = commands.add_parser("runs", help="list saved runs")
    runs.set_defaults(action=_runs)
    show = commands.add_parser("show", help="show a saved run")
    show.add_argument("run_id", nargs="?", default="latest", help="start of a run ID")
    show.set_defaults(action=_show)
    for command in (run, runs, show):
        command.add_argument("--db", type=Path, default=Path("evalkit.db"), help="results file")
    return parser


def _agent(path: Path | None, **limits: int) -> Agent:
    if not path:
        return SupportAgent(**limits)
    agent = HttpAgent(path, **limits)
    if agent.secret_names:
        # The file picks both, so whoever runs it should see where their secrets go.
        print(f"note: sending {', '.join(agent.secret_names)} to {agent.site}", file=sys.stderr)
    return agent


def _run_case(args: argparse.Namespace) -> int:
    case = next((c for c in load_cases(args.dataset) if c.id == args.case_id), None)
    if case is None:
        raise DatasetError("no case with that id")
    agent = _agent(args.agent)
    try:
        output = agent.run(case.input)
    except AgentError as error:
        if error.output is not None:
            print(case_report(case.id, agent.version, error.output))
        raise
    print(case_report(case.id, agent.version, output))
    return 0


def _run(args: argparse.Namespace) -> int:
    cases = load_cases(args.dataset)
    agent = _agent(args.agent, per_minute=args.per_minute)
    judge = GeminiJudge(agent.description, per_minute=args.per_minute) if args.judge else None
    if not agent.reports_cost:
        print(
            f"note: this agent does not report its cost, so --max-cost cannot limit it. "
            f"It will be asked {len(cases) * args.repeats} questions.",
            file=sys.stderr,
        )
    config = {
        "cases": len(cases),
        "repeats": args.repeats,
        "workers": args.workers,
        "per_minute": args.per_minute,
        "max_cost_usd": args.max_cost,
        "checks": fingerprint([Path(deterministic.__file__)]),
        "judge": judge.version if judge else None,
    }
    planned = len(cases) * args.repeats
    store = Store(args.db)
    try:
        run_id = store.start_run(args.dataset.name, cases, agent.version, config)
        results, status = [], "stopped"
        try:
            with _stop_on_interrupt() as stop:
                for result in run_suite(
                    agent, cases, args.repeats, args.workers, args.max_cost, judge, stop
                ):
                    store.add_result(run_id, result)
                    results.append(result)
                    print(
                        f"{len(results)}/{planned} {result.case_id}: {result.outcome}", flush=True
                    )
            if len(results) == planned:
                status = "finished"
        finally:
            store.finish_run(run_id, status)
        # Read back from the file, so what you see is what was saved.
        print("\n" + run_report(store.find_run(run_id), store.results(run_id)))
    finally:
        store.close()
    if status != "finished":
        print("error: the run stopped early, see Answers above", file=sys.stderr)
    return int(status != "finished" or any(r.outcome == API_ERROR for r in results))


def _runs(args: argparse.Namespace) -> int:
    store = Store(args.db, create=False)
    try:
        for run in store.runs():
            line = f"{run.id[:8]}  {run.started_at}  {run.status}  {run.agent_version}  "
            line += f"{run.dataset_name} {run.dataset_hash[:12]}  "
            print(printable(line + pass_rate(store.results(run.id))))
    finally:
        store.close()
    return 0


def _show(args: argparse.Namespace) -> int:
    store = Store(args.db, create=False)
    try:
        run = store.find_run(args.run_id)
        print(run_report(run, store.results(run.id)))
    finally:
        store.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="backslashreplace")
    try:
        return args.action(args)
    except (DatasetError, AgentError, StorageError) as error:
        print(printable(f"error: {error}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
