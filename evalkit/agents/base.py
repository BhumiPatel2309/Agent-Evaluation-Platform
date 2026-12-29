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
class AgentOutput:
    final_answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    retrieved_doc_ids: list[str] = field(default_factory=list)
    latency_ms: int = 0  # Leaves out time spent waiting to retry.
    retries: int = 0
    retry_wait_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    trace: list[dict] = field(default_factory=list)


class AgentError(Exception):
    """The agent could not finish a case. The message is safe to show and store."""

    output: AgentOutput | None = None  # What happened before the failure, if anything did.


class Agent(Protocol):
    version: str

    def run(self, case_input: dict[str, Any]) -> AgentOutput: ...
