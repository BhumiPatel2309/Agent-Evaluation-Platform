"""The one interface the platform uses to talk to any agent."""

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: Any | None = None
    error: str | None = None  # Set when the tool refused or failed.


@dataclass
class Usage:
    """What a piece of work took."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_is_complete: bool = True  # False when a reply did not say what it used.
    retry_reasons: list[str] = field(default_factory=list)
    wait_ms: int = 0  # Time spent waiting to retry, or for the rate limit.


@dataclass
class AgentOutput(Usage):
    final_answer: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tools_reported: bool = True  # False when the agent did not say which tools it used.
    retrieved_doc_ids: list[str] = field(default_factory=list)
    latency_ms: int = 0  # Leaves out wait_ms.
    trace: list[dict] = field(default_factory=list)


class AgentError(Exception):
    """The agent could not finish a case. The message is safe to show and store."""

    output: AgentOutput | None = None  # What happened before the failure, if anything did.


class ApiError(AgentError):
    """The API was unavailable or its reply was unusable, so this is not the agent's fault."""


class Agent(Protocol):
    version: str
    description: str  # Tells the judge what the agent is for.
    reports_cost: bool  # False means a spending limit cannot cover this agent.

    def run(self, case_input: dict[str, Any]) -> AgentOutput: ...
