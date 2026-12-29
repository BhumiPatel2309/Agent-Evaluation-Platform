# Agent Evaluation Platform

A tool that runs a test set against an LLM agent, scores every answer and tool call, stores each run, and shows whether a change made the agent better or worse.

## Status

Phase 0. One command runs the target agent on one test case and prints what it did. Nothing is scored yet.

## Run one case

You need [uv](https://docs.astral.sh/uv/) and a Gemini API key from [Google AI Studio](https://aistudio.google.com). Copy `.env.example` to `.env` and put the key there. Git ignores `.env`. Each run makes a few small API calls, which cost money on a paid key.

```bash
uv sync --locked
uv run --env-file .env evalkit run-case datasets/support_v1.jsonl refund-period
```

On a free key, Google may use what you send to improve its products, and people may read it. Use invented data only.

## Three words to know

- **Case:** one test question and what a good answer must include.
- **Run:** one full round of asking the agent the questions.
- **Result:** what the agent did on one case: its answer, tool calls, time, tokens and cost.

## The target agent

A support assistant for a made-up shop. All its data is invented. It treats customer messages and its own model's tool calls as untrusted:

- Its tools only read data. It cannot issue refunds or change anything.
- The signed-in customer comes from the case, never from the model, so it cannot open another customer's order.
- The API key is only ever sent to Google's Gemini address. Redirects, and proxy or certificate settings in environment variables, cannot change that. This also means it does not work through a proxy.
- Message size, turns, tool calls, retries and network waits are capped.

## Development

```bash
uv run pre-commit install
uv run ruff check && uv run ruff format --check && uv run pytest
```

The tests need no API key and make no network calls.

## Roadmap

- **Phase 0:** project setup, a target agent, and the first hand-written test cases
- **Phase 1:** command-line runner, code-based checks, and an LLM judge
- **Phase 2:** Postgres storage, API, and run comparison with confidence intervals
- **Phase 3:** dashboard, evaluation in CI, judge calibration, and deployment
