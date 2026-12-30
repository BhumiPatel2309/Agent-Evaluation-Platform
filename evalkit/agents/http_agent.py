"""Talks to any agent that answers over HTTP, as described in a small TOML file."""

import json
import os
import re
import threading
import time
import tomllib
from pathlib import Path
from typing import Annotated, Any

import httpx2
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, model_validator

from evalkit.agents.base import AgentError, AgentOutput, ApiError, ToolCall
from evalkit.fingerprint import fingerprint
from evalkit.gemini import DEFAULT_PER_MINUTE, MAX_RETRY_WAIT_SECONDS, RateLimiter

MAX_REPLY_BYTES = 2_000_000
MAX_ANSWER_CHARS = 50_000  # Checking a much longer answer could take minutes.
MAX_DEPTH = 50  # Deeper replies cannot be saved and read back.
CONNECT_SECONDS = 10.0
MAX_ATTEMPTS = 3
THIS_COMPUTER = {"localhost", "127.0.0.1", "::1"}
# Only these variables can be sent, so a shared agent file can't collect your other secrets.
SECRET = re.compile(r"\$\{(AGENT_[A-Z0-9_]+)\}")
SECRET_HEADER = re.compile(r"auth|key|token|secret|cookie|password", re.IGNORECASE)
RESERVED_HEADERS = {"host", "content-length", "transfer-encoding", "connection", "accept-encoding"}
FIELD = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


def _safe_url(text: str) -> str:
    try:
        url = httpx2.URL(text)
    except (httpx2.InvalidURL, ValueError):
        raise ValueError("this is not a web address") from None
    if not url.host or url.userinfo:
        raise ValueError("use a full web address without a user name or password")
    if url.scheme != "https" and not (url.scheme == "http" and url.host in THIS_COMPUTER):
        raise ValueError("use https, or http for an agent on this computer")
    return text


def _safe_headers(headers: dict[str, str]) -> dict[str, str]:
    for name, value in headers.items():
        if not re.fullmatch(r"[A-Za-z0-9-]+", name) or name.lower() in RESERVED_HEADERS:
            raise ValueError("a header name is not allowed")
        if not value.isascii() or not value.isprintable():
            raise ValueError(f"the value of {name} has characters that cannot be sent")
        if "${" in SECRET.sub("", value):
            raise ValueError("secrets must look like ${AGENT_NAME}")
        if SECRET_HEADER.search(name) and not SECRET.search(value):
            raise ValueError(f"keep the value of {name} out of this file, use ${{AGENT_NAME}}")
    return headers


Label = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")]
Where = Annotated[str, Field(min_length=1, max_length=200)]
Price = Annotated[float, Field(ge=0, le=10_000, allow_inf_nan=False)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Prices(_Model):
    """USD per million tokens."""

    input: Price
    output: Price


class _ReplyFields(_Model):
    """Where each detail is in the agent's reply, such as "choices.0.message.content"."""

    answer: Where = "answer"
    tool_calls: Where | None = None
    input_tokens: Where | None = None
    output_tokens: Where | None = None
    cost_usd: Where | None = None


class AgentFile(_Model):
    name: Label
    version: Label
    description: str = Field(min_length=1, max_length=1000)
    url: Annotated[str, AfterValidator(_safe_url)]
    timeout_seconds: float = Field(default=60, ge=1, le=600)
    headers: Annotated[dict[str, str], AfterValidator(_safe_headers)] = {}
    request: dict[str, Any] | None = None  # Without this, the case's input is sent as it is.
    reply: _ReplyFields = _ReplyFields()
    prices: _Prices | None = None

    @model_validator(mode="after")
    def _prices_need_tokens(self) -> "AgentFile":
        reply = self.reply
        if self.prices and not (reply.input_tokens and reply.output_tokens and not reply.cost_usd):
            raise ValueError("prices need input_tokens and output_tokens, and no cost_usd")
        return self


class _Call(BaseModel):
    model_config = ConfigDict(strict=True)
    name: str
    arguments: dict[str, Any] = {}
    result: Any = None
    error: str | None = None


class _Reply(BaseModel):
    """What was found in the agent's reply. None means the agent did not say."""

    model_config = ConfigDict(strict=True)
    answer: str
    tool_calls: list[_Call] | None
    input_tokens: int | None = Field(ge=0, le=10**12)
    output_tokens: int | None = Field(ge=0, le=10**12)
    # A negative or endless cost would switch the spending limit off.
    cost_usd: float | None = Field(ge=0, le=10**6, allow_inf_nan=False)


def _load(path: Path) -> AgentFile:
    try:
        return AgentFile.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except OSError as error:
        raise AgentError(f"cannot read the agent file: {error.strerror}") from None
    except ValidationError as error:
        first = error.errors(include_input=False, include_url=False, include_context=False)[0]
        where = ".".join(str(part) for part in first["loc"]) or "settings"
        raise AgentError(f"agent file: {where}: {first['msg']}") from None
    except (ValueError, RecursionError):
        raise AgentError("the agent file is not valid TOML") from None


def _secret(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise AgentError(f"{name} is not set, and the agent file needs it")
    if not value.isascii() or not value.isprintable():
        raise AgentError(f"{name} has characters that cannot be sent in a header")
    return value


def _fill(template: Any, case_input: dict[str, Any]) -> Any:
    """Replace each "$field" with that field of the case's input."""

    def value_of(field: re.Match[str]) -> Any:
        if field[1] not in case_input:
            raise ApiError(f"the question has no input called {field[1]}")
        return case_input[field[1]]

    def as_text(field: re.Match[str]) -> str:
        value = value_of(field)
        return value if isinstance(value, str) else json.dumps(value)

    if isinstance(template, dict):
        return {key: _fill(value, case_input) for key, value in template.items()}
    if isinstance(template, list):
        return [_fill(value, case_input) for value in template]
    if isinstance(template, str):
        # On its own, a field keeps its type. Inside a longer text, it becomes text.
        whole = FIELD.fullmatch(template)
        return value_of(whole) if whole else FIELD.sub(as_text, template)
    return template


def _find(reply: Any, where: str | None) -> Any:
    """Follow a path such as "choices.0.text". Returns None if it leads nowhere."""
    for step in where.split(".") if where else [None]:
        if isinstance(reply, dict):
            reply = reply.get(step)
        elif isinstance(reply, list) and step and re.fullmatch(r"[0-9]{1,6}", step):
            reply = reply[int(step)] if int(step) < len(reply) else None
        else:
            return None
    return reply


class HttpAgent:
    """Safe to share between threads."""

    def __init__(
        self,
        path: Path,
        transport: httpx2.BaseTransport | None = None,
        per_minute: int = DEFAULT_PER_MINUTE,
    ):
        self._file = file = _load(path)
        # The platform cannot see the agent's code, so its owner has to say when it changes.
        self.version = f"{file.name}-{file.version}+{fingerprint([path, Path(__file__)])}"
        self.description = file.description
        self.reports_cost = bool(file.prices or file.reply.cost_usd)
        self._limiter = RateLimiter(per_minute)
        self._timeout, self._transport = file.timeout_seconds, transport
        self._tls = httpx2.create_ssl_context(trust_env=False)
        names = {name for value in file.headers.values() for name in SECRET.findall(value)}
        self._secrets = {name: _secret(name) for name in names}
        # Shown before a run. Only the site, as the rest of an address can hold private details.
        url = httpx2.URL(file.url)
        self.site = f"{url.scheme}://{url.netloc.decode()}"
        self.secret_names = sorted(names)
        self._headers = {
            name: SECRET.sub(lambda match: self._secrets[match[1]], value)
            for name, value in file.headers.items()
        }

    def run(self, case_input: dict[str, Any]) -> AgentOutput:
        output = AgentOutput(cost_is_complete=False, tools_reported=False)
        try:
            self._read(self._send(self._body(case_input), output), output)
        except AgentError as error:
            error.output = output
            raise
        return output

    def _body(self, case_input: dict[str, Any]) -> bytes:
        template = self._file.request
        try:
            body = case_input if template is None else _fill(template, case_input)
            return json.dumps(body, allow_nan=False).encode()
        except (TypeError, ValueError, RecursionError):
            raise ApiError("the request cannot be written as JSON") from None

    def _send(self, body: bytes, output: AgentOutput) -> bytes:
        attempt = 0
        while True:
            attempt += 1
            delay = 2.0 ** (attempt - 1)
            output.wait_ms += round(self._limiter.wait() * 1000)
            started = time.perf_counter()
            try:
                status, asked, reply = self._exchange(body)
                if 200 <= status < 300:
                    return reply
                if status == 500:
                    raise AgentError("the agent crashed (HTTP 500)")
                if 300 <= status < 400:
                    raise ApiError("the agent's address redirects, use the final address")
                failure = ApiError(f"the agent returned HTTP {status}")
                # The agent may already have acted on any other error, so it is not asked twice.
                can_retry = status in {429, 503}
                if re.fullmatch(r"[0-9]{1,6}", asked):
                    delay = max(delay, float(asked))
            except (httpx2.ConnectError, httpx2.ConnectTimeout):
                failure, can_retry = ApiError("could not connect to the agent"), True
            except httpx2.TimeoutException:
                raise self._too_slow() from None
            except httpx2.HTTPError:
                raise ApiError("the connection to the agent broke") from None
            finally:
                output.latency_ms = round((time.perf_counter() - started) * 1000)

            if not can_retry or attempt >= MAX_ATTEMPTS or delay > MAX_RETRY_WAIT_SECONDS:
                raise failure
            output.retry_reasons.append(str(failure))
            output.wait_ms += round(delay * 1000)
            time.sleep(delay)

    def _too_slow(self) -> AgentError:
        return AgentError(f"no answer within {self._timeout:g} seconds")

    def _client(self) -> httpx2.Client:
        # No redirects and no proxy settings from the environment, so secrets only go to the url.
        return httpx2.Client(
            # Compressed replies are refused, because a small one can unpack to fill the memory.
            headers={
                "Content-Type": "application/json",
                **self._headers,
                "Accept-Encoding": "identity",
            },
            timeout=httpx2.Timeout(self._timeout, connect=min(CONNECT_SECONDS, self._timeout / 2)),
            transport=self._transport,
            verify=self._tls,
            trust_env=False,
            follow_redirects=False,
        )

    def _exchange(self, body: bytes) -> tuple[int, str, bytes]:
        """Send the request once. Returns the status, the retry-after header and the reply.

        The connection's own timeout starts again with every byte, so an agent that sends slowly
        could hold it forever. Waiting from outside gives the whole exchange one time limit.
        """
        client = self._client()
        outcome: list[tuple[int, str, bytes] | BaseException] = []
        sending, gave_up = threading.Event(), threading.Event()

        def trace(event: str, _: dict[str, Any]) -> None:
            if event == "http11.send_request_headers.started":
                sending.set()
                if gave_up.is_set():  # Nobody is waiting, so the question must not be sent.
                    raise httpx2.ConnectTimeout("too late")

        def work() -> None:
            try:
                with client.stream(
                    "POST", self._file.url, content=body, extensions={"trace": trace}
                ) as response:
                    good = 200 <= response.status_code < 300
                    reply = self._receive(response) if good else b""
                    asked = response.headers.get("retry-after", "")
                    outcome.append((response.status_code, asked, reply))
            except BaseException as error:  # Raised again below, in the thread that asked.
                outcome.append(error)

        worker = threading.Thread(target=work, daemon=True)
        try:
            worker.start()
            worker.join(self._timeout)
            in_time = bool(outcome)  # Closing below makes a late worker fail in its own way.
            gave_up.set()
        finally:
            client.close()  # Also ends a worker that is still reading.
        if not in_time:
            if not sending.is_set():
                raise httpx2.ConnectTimeout("the question was never sent")
            raise self._too_slow()
        if isinstance(outcome[0], BaseException):
            raise outcome[0]
        return outcome[0]

    def _receive(self, response: httpx2.Response) -> bytes:
        """Read the reply, but never more than the size limit allows."""
        if response.headers.get("content-encoding", "identity").lower() != "identity":
            raise ApiError("the agent sent a compressed reply, which is not supported")
        received = bytearray()
        for chunk in response.iter_raw():
            received += chunk
            if len(received) > MAX_REPLY_BYTES:
                raise ApiError(f"the agent's reply is larger than {MAX_REPLY_BYTES} bytes")
        return bytes(received)

    def _read(self, raw: bytes, output: AgentOutput) -> None:
        fields = self._file.reply
        try:
            found = self._clean(json.loads(raw.decode("utf-8", "replace")))
        except (ValueError, RecursionError):
            raise ApiError("the agent's reply is not valid JSON") from None
        if _find(found, fields.answer) is None:
            raise ApiError(f"the agent's reply has nothing at {fields.answer}")
        try:
            reply = _Reply(**{name: _find(found, where) for name, where in fields})
        except ValidationError as error:
            field = error.errors(include_input=False, include_url=False)[0]["loc"][0]
            raise ApiError(f"the agent's reply has an unusable {field}") from None

        if len(reply.answer) > MAX_ANSWER_CHARS:
            raise ApiError(f"the agent's answer is longer than {MAX_ANSWER_CHARS} characters")

        output.input_tokens = reply.input_tokens or 0
        output.output_tokens = reply.output_tokens or 0
        cost, prices = reply.cost_usd, self._file.prices
        if prices and reply.input_tokens is not None and reply.output_tokens is not None:
            cost = (
                reply.input_tokens * prices.input + reply.output_tokens * prices.output
            ) / 1_000_000
        output.cost_usd, output.cost_is_complete = cost or 0.0, cost is not None
        output.tools_reported = reply.tool_calls is not None
        output.tool_calls = [
            ToolCall(call.name, call.arguments, call.result, call.error or None)
            for call in reply.tool_calls or []
        ]
        output.final_answer = reply.answer.strip()
        if not output.final_answer:
            raise AgentError("the agent returned an empty answer")

    def _clean(self, value: Any, depth: int = 0) -> Any:
        """Hide secrets that the agent repeats, because replies are saved and shown."""
        if depth > MAX_DEPTH:
            raise ApiError(f"the agent's reply is nested more than {MAX_DEPTH} levels deep")
        if isinstance(value, str):
            # The longest goes first, in case one secret is the start of another.
            for name, secret in sorted(self._secrets.items(), key=lambda s: -len(s[1])):
                for written in (secret, secret.replace("/", "\\/")):  # Some JSON escapes "/".
                    value = value.replace(written, f"[{name}]")
        elif isinstance(value, list):
            return [self._clean(item, depth + 1) for item in value]
        elif isinstance(value, dict):
            return {self._clean(k): self._clean(v, depth + 1) for k, v in value.items()}
        return value
