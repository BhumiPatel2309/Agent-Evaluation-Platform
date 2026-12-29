"""Command line entry point."""

import argparse
import json
import sys
from pathlib import Path

from evalkit.agents.base import AgentError, AgentOutput
from evalkit.agents.my_agent import SupportAgent
from evalkit.datasets.loader import DatasetError, load_cases


def printable(text: str) -> str:
    """Escape control characters, so model or dataset text can't drive the terminal."""
    return "".join(
        c if c == "\n" or c.isprintable() else c.encode("unicode_escape").decode() for c in text
    )


def _report(case_id: str, version: str, output: AgentOutput) -> str:
    # Every answer line is marked, so an answer can't pass itself off as part of the report.
    answer = [f"  | {line}" for line in output.final_answer.split("\n")]
    lines = [f"Case:    {case_id}", f"Agent:   {version}", "Answer:"]
    lines += answer if output.final_answer else ["  (none)"]
    lines.append(f"Tool calls ({len(output.tool_calls)}):")
    for call in output.tool_calls:
        failed = f" FAILED: {call.error}" if call.error else ""
        lines.append(f"  {json.dumps(call.name)} {json.dumps(call.arguments)}{failed}")
    lines += [
        f"Policies found: {', '.join(output.retrieved_doc_ids) or 'none'}",
        f"Latency: {output.latency_ms} ms",
        f"Retries: {output.retries}, waited {output.retry_wait_ms} ms",
        f"Tokens:  {output.input_tokens} in, {output.output_tokens} out",
        f"Cost:    ${output.cost_usd:.6f}",
    ]
    return printable("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalkit")
    commands = parser.add_subparsers(dest="command", required=True)
    run_case = commands.add_parser("run-case", help="run the agent on one case")
    run_case.add_argument("dataset", type=Path)
    run_case.add_argument("case_id")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="backslashreplace")

    try:
        case = next((c for c in load_cases(args.dataset) if c.id == args.case_id), None)
        if case is None:
            raise DatasetError("no case with that id")
        agent = SupportAgent()
        output = agent.run(case.input)
    except (DatasetError, AgentError) as error:
        print(printable(f"error: {error}"), file=sys.stderr)
        if isinstance(error, AgentError) and error.output is not None:
            print(_report(case.id, agent.version, error.output))
        return 1
    print(_report(case.id, agent.version, output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
