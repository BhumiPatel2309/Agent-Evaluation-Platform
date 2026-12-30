"""Turns results into plain text that is safe to print."""

import json
from collections import Counter

from evalkit.agents.base import AgentOutput, Usage
from evalkit.runner.runner import API_ERROR, FAIL, NOT_SCORED, PASS, Result
from evalkit.storage.db import Run


def printable(text: str) -> str:
    """Escape control characters, so model or dataset text can't drive the terminal."""
    return "".join(
        c if c == "\n" or c.isprintable() else c.encode("unicode_escape").decode() for c in text
    )


def _one_line(text: str) -> str:
    """Keep model text on its own line, so it can't pass itself off as part of the report."""
    return " ".join(text.split())


def _cost(usages: list[Usage]) -> str:
    known = all(usage.cost_is_complete for usage in usages)
    total = sum(usage.cost_usd for usage in usages)
    if not known and not total:
        return "unknown"
    return f"{'' if known else 'at least '}${total:.6f}"


def _retries(usages: list[Usage]) -> str:
    reasons = Counter(reason for usage in usages for reason in usage.retry_reasons)
    detail = ", ".join(f"{count}x {reason}" for reason, count in reasons.items())
    return f"{reasons.total()} ({detail})" if detail else "0"


def case_report(case_id: str, version: str, output: AgentOutput) -> str:
    # Every answer line is marked, so an answer can't pass itself off as part of the report.
    answer = [f"  | {line}" for line in output.final_answer.split("\n")]
    lines = [f"Case:    {case_id}", f"Agent:   {version}", "Answer:"]
    lines += answer if output.final_answer else ["  (none)"]
    count = len(output.tool_calls) if output.tools_reported else "not reported"
    lines.append(f"Tool calls ({count}):")
    tokens = f"{output.input_tokens} in, {output.output_tokens} out"
    for call in output.tool_calls:
        failed = f" FAILED: {_one_line(call.error)}" if call.error else ""
        lines.append(f"  {json.dumps(call.name)} {json.dumps(call.arguments)}{failed}")
    lines += [
        f"Documents found: {', '.join(output.retrieved_doc_ids) or 'none'}",
        f"Latency: {output.latency_ms} ms",
        f"Retries: {len(output.retry_reasons)}, waited {output.wait_ms} ms",
        f"Tokens:  {tokens if output.input_tokens or output.output_tokens else 'unknown'}",
        f"Cost:    {_cost([output])}",
    ]
    return printable("\n".join(lines))


def pass_rate(results: list[Result]) -> str:
    passed = sum(r.outcome == PASS for r in results)
    scored = passed + sum(r.outcome == FAIL for r in results)
    return f"{passed} of {scored} ({passed / scored:.1%})" if scored else "nothing scored"


def _problems(result: Result) -> list[str]:
    failed = [f"{s.name}: {s.reason}" for s in result.scores if s.label != "pass"]
    return ([result.error] if result.error else []) + failed


def _group(results: list[Result], outcome: str, everything: list[Result]) -> list[str]:
    """One line per case with this outcome, and how often each reason came up."""
    lines = []
    for case_id in dict.fromkeys(r.case_id for r in results if r.outcome == outcome):
        mine = [r for r in results if r.outcome == outcome and r.case_id == case_id]
        total = sum(r.case_id == case_id for r in everything)
        lines.append(f"  {case_id} ({len(mine)} of {total})")
        reasons = Counter(_one_line(p) for r in mine for p in _problems(r))
        lines += [f"    {count}x {reason}" for reason, count in reasons.items()]
    return lines


def _judge_report(results: list[Result]) -> list[str]:
    labels = Counter(r.judgement.score.label for r in results if r.judgement)
    if not labels:
        return []
    counts = ", ".join(
        f"{labels[k]} {k}" for k in ("pass", "partial", "fail", "error") if labels[k]
    )
    lines = ["", f"Judge's opinion, which never changes the result: {counts}"]
    for r in results:
        # Where the judge agrees with a pass, there is nothing to look at.
        if r.judgement and r.judgement.score.label != "pass":
            score = r.judgement.score
            lines.append(f"  {r.case_id} (round {r.repeat + 1}, checks say {r.outcome})")
            lines.append(f"    {score.label}: {_one_line(score.reason)}")
        elif r.judgement and r.outcome == FAIL:
            lines.append(f"  {r.case_id} (round {r.repeat + 1}, checks say fail)")
            lines.append(f"    pass: {_one_line(r.judgement.score.reason)}")
    return lines


def run_report(run: Run, results: list[Result]) -> str:
    planned = run.config["cases"] * run.config["repeats"]
    outputs = [r.output for r in results]
    judgements = [r.judgement for r in results if r.judgement]
    lines = [
        f"Run:      {run.id[:8]}, {run.status}, started {run.started_at}",
        f"Dataset:  {run.dataset_name}, version {run.dataset_hash[:12]}",
        f"Agent:    {run.agent_version}",
        f"Checks:   {run.config['checks']}",
        f"Judge:    {run.config['judge'] or 'not used'}",
        f"Answers:  {len(results)} of {planned}",
        f"Passed:   {pass_rate(results)}",
    ]
    repeats = sorted({r.repeat for r in results})
    if len(repeats) > 1:
        rates = [pass_rate([r for r in results if r.repeat == n]) for n in repeats]
        lines.append(f"  each round: {'; '.join(rates)}")
    if results:
        answered = [r.output.latency_ms for r in results if r.error is None]
        mean = f"{sum(answered) / len(answered):.0f} ms" if answered else "no answers"
        lines += [
            f"Latency:  {mean} on average, without waits",
            f"Retries:  {_retries(outputs)} agent"
            + (f"; {_retries([j.usage for j in judgements])} judge" if judgements else ""),
            f"Cost:     {_cost(outputs)} agent"
            + (f", {_cost([j.usage for j in judgements])} judge" if judgements else ""),
        ]
    for title, outcome in [
        ("Failed", FAIL),
        ("API errors, not counted for or against the agent", API_ERROR),
        ("Not scored, code cannot check these", NOT_SCORED),
    ]:
        if group := _group(results, outcome, results):
            lines += ["", f"{title}:", *group]
    lines += _judge_report(results)
    return printable("\n".join(lines))
