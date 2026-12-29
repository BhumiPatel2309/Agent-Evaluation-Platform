"""A locked-down Gemini connection with bounded retries, shared by the agent and the judge."""

import json
import os
import re
import threading
import time
from collections import deque
from typing import NamedTuple

import httpx2
from google import genai
from google.genai import client as genai_client
from google.genai import errors, types

from evalkit.agents.base import AgentError, ApiError, Usage

API_URL = "https://generativelanguage.googleapis.com/"
TIMEOUT_MS = 30_000  # Longest single wait on the network, not a limit on the whole request.
MAX_ATTEMPTS = 3
MAX_RETRY_WAIT_SECONDS = 60.0
DEFAULT_PER_MINUTE = 15  # The free limit for each model, checked 2026-12-29.
WINDOW_SECONDS = 61.0  # A minute, and a little extra because requests take time to arrive.
RETRY_CODES = {408, 429, 500, 502, 503, 504, 529}


class Prices(NamedTuple):
    """USD per million tokens. Thinking is billed as output."""

    input: float
    output: float


class RateLimiter:
    """Spaces out requests, so no more than the limit start in any one minute."""

    def __init__(self, per_minute: int):
        self._starts: deque[float] = deque(maxlen=per_minute)
        self._lock = threading.Lock()

    def wait(self) -> float:
        """Wait for a free place and return the seconds waited."""
        with self._lock:
            now = time.monotonic()
            full = len(self._starts) == self._starts.maxlen
            start = max(now, self._starts[0] + WINDOW_SECONDS) if full else now
            self._starts.append(start)
        if start > now:
            time.sleep(start - now)
        return start - now


def _server_delay(error: errors.APIError) -> float:
    """Seconds the API asked us to wait, from the Retry-After header or the error body."""
    headers = getattr(error.response, "headers", {})
    found = re.fullmatch(r"[0-9]{1,6}", headers.get("retry-after", "")) or re.search(
        r'(?<="retryDelay": ")[0-9]{1,6}(\.[0-9]+)?(?=s")', json.dumps(error.details)
    )
    return float(found.group()) if found else 0.0


class Gemini:
    """One model with fixed settings. Safe to share between threads."""

    def __init__(
        self,
        model: str,
        prices: Prices,
        config: types.GenerateContentConfig,
        api_key: str | None = None,
        transport: httpx2.BaseTransport | None = None,
        per_minute: int = DEFAULT_PER_MINUTE,
    ):
        # Only this variable is read, so another Google key on the machine is never used.
        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise AgentError("GEMINI_API_KEY is not set, see the README")
        self._model, self._prices, self._config = model, prices, config
        self._limiter = RateLimiter(per_minute)
        # Fixed address, no redirects, and no proxy or certificate settings from the
        # environment, so the key only ever goes to Google.
        try:
            self._client = genai.Client(
                api_key=api_key,
                enterprise=False,
                # Environment variables can otherwise turn on a recorder that prints the key.
                debug_config=genai_client.DebugConfig(client_mode=None),
                http_options=types.HttpOptions(
                    base_url=API_URL,
                    api_version="v1",
                    timeout=TIMEOUT_MS,
                    # Retries happen in _generate, where they can be counted.
                    retry_options=types.HttpRetryOptions(attempts=1),
                    httpx_client=httpx2.Client(
                        transport=transport, trust_env=False, follow_redirects=False
                    ),
                ),
            )
        except (ImportError, OSError, ValueError):
            raise AgentError("could not set up the Gemini client on this computer") from None

    def ask(self, history: list[types.Content], usage: Usage) -> types.Content:
        """Send the conversation, add up its usage, and return the model's complete turn."""
        response = self._generate(history, usage)

        reported = response.usage_metadata
        if reported is None:
            usage.cost_is_complete = False
        else:
            tokens_in = (reported.prompt_token_count or 0) + (
                reported.tool_use_prompt_token_count or 0
            )
            tokens_out = (reported.candidates_token_count or 0) + (
                reported.thoughts_token_count or 0
            )
            usage.input_tokens += tokens_in
            usage.output_tokens += tokens_out
            usage.cost_usd += (
                tokens_in * self._prices.input + tokens_out * self._prices.output
            ) / 1_000_000

        if not response.candidates:
            if response.prompt_feedback and response.prompt_feedback.block_reason:
                raise AgentError("the API blocked the prompt")
            raise ApiError("the API returned an empty reply")
        candidate = response.candidates[0]
        # A turn is only complete, and its tool calls safe to run, after a normal stop.
        if candidate.finish_reason != types.FinishReason.STOP:
            reason = candidate.finish_reason.value if candidate.finish_reason else "unknown"
            raise AgentError(f"the model stopped early: {reason}")
        return candidate.content or types.Content()

    def _generate(
        self, history: list[types.Content], usage: Usage
    ) -> types.GenerateContentResponse:
        """Call the API, trying again after short outages and rate limits."""
        attempt = 0
        while True:
            attempt += 1
            delay = 2.0 ** (attempt - 1)
            can_retry = True
            usage.wait_ms += round(self._limiter.wait() * 1000)
            # Only the error type or status is kept: SDK messages can echo request details.
            try:
                return self._client.models.generate_content(
                    model=self._model, contents=history, config=self._config
                )
            except errors.APIError as error:
                failure = ApiError(f"the API returned HTTP {error.code}")
                can_retry = error.code in RETRY_CODES
                delay = max(delay, _server_delay(error))
            except httpx2.TimeoutException:
                failure = ApiError("the API request timed out")
                usage.cost_is_complete = False  # Google may have done the work and charged for it.
            except httpx2.HTTPError:
                failure = ApiError("could not connect to the API")
            except ValueError:
                raise ApiError("the API request or reply was not valid") from None

            # Trying again sooner than the API asked would only fail again.
            if not can_retry or attempt >= MAX_ATTEMPTS or delay > MAX_RETRY_WAIT_SECONDS:
                raise failure
            usage.retry_reasons.append(str(failure))
            usage.wait_ms += round(delay * 1000)
            time.sleep(delay)
