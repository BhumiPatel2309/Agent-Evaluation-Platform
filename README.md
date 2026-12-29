# Agent Evaluation Platform

A tool that runs a test set against an LLM agent, scores every answer and tool call, stores each run, and shows whether a change made the agent better or worse.

## Status

Phase 1. One command asks the agent every question, scores the answers with code, saves the run, and says what failed and why. An AI judge can add a second opinion.

## Run one case

You need [uv](https://docs.astral.sh/uv/) and a Gemini API key from [Google AI Studio](https://aistudio.google.com). Copy `.env.example` to `.env` and put the key there. Git ignores `.env`. Each run makes a few small API calls, which cost money on a paid key.

```bash
uv sync --locked
uv run --env-file .env evalkit run-case datasets/support_v1.jsonl refund-period
```

## Run the whole set

```bash
uv run --env-file .env evalkit run datasets/support_v1.jsonl --repeats 3 --judge
uv run evalkit runs
uv run evalkit show latest
```

- `--repeats` asks every question several times, because the same question can get different answers.
- `--max-cost` (default 0.50 USD) stops new questions once that much is spent. Questions already in progress finish, so the total can end slightly higher. A run also stops if the cost of three answers is unknown. Ctrl+C stops it too, and saves the answers in progress.
- `--workers` (default 4) is how many questions are asked at once.
- `--per-minute` (default 15, the free limit) is the most requests sent to each model in a minute. A question needs two or three, so 60 answers take about 10 minutes. Raise it on a paid key.
- `--judge` adds the AI judge.

Runs are saved in `evalkit.db`, which Git ignores. Each run keeps its exact questions and the versions of the agent, the checks and the judge. The file holds full answers, so treat it as private.

The command exits with 1 if the run stopped early or the API was unavailable for a question. Failing answers do not change the exit code.

## How answers are scored

- **Code checks decide.** They look for required words, forbidden words, and tools that must have worked. "Thirty days" counts as "30 days", and "7" does not match "17".
- **Not scored** means the question has only written criteria, which code cannot check. It never counts as a pass.
- **API errors** are listed apart and do not count for or against the agent.
- **The AI judge only advises.** It is a different model from the agent, and its opinion never changes a result. It has not been compared with human labels yet, so do not rely on it.

## Free keys

On a free key, Google may use what you send to improve its products, and people may read it. Use invented data only.

## Three words to know

- **Case:** one test question and what a good answer must include.
- **Run:** one full round of asking the agent the questions.
- **Result:** what the agent did on one case: its answer, tool calls, time, tokens, cost and scores.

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
