# Agent Evaluation Platform

A tool that runs a test set against an LLM agent, scores every answer and tool call, stores each run, and shows whether a change made the agent better or worse.

## Status

Phase 1. One command asks an agent every question, scores the answers with code, saves the run, and says what failed and why. An AI judge can add a second opinion.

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

## Test your own agent

Any agent that answers over HTTP can be tested, in any language. You need two files: your questions, one JSON object per line like [`examples/converter.jsonl`](examples/converter.jsonl), and a short description of your agent like [`examples/converter_agent.toml`](examples/converter_agent.toml).

Try it with the example agent, which needs no API key. Start it in one terminal:

```bash
uv run python examples/converter_agent.py
```

Then test it in another. One question fails, because this agent does not understand "ten":

```bash
uv run evalkit run examples/converter.jsonl --agent examples/converter_agent.toml
```

| Setting | Meaning |
| --- | --- |
| `name`, `version`, `description`, `url` | Required. The platform cannot see your agent's code, so change `version` whenever the agent changes. The judge reads `description`. |
| `[request]` | The JSON to send. `$question` becomes the `question` field of each case's `input`, on its own or inside a longer text. Without this section, the whole `input` is sent. |
| `[reply]` | Where to find `answer`, and if your agent reports them, `tool_calls`, `input_tokens`, `output_tokens` and `cost_usd`. `choices.0.text` means the `text` of the first item in `choices`. |
| `[prices]` | USD per million `input` and `output` tokens, to work out the cost from the tokens. |
| `[headers]` | Extra headers. Write secrets as `${AGENT_NAME}`. |
| `timeout_seconds` | Longest wait for an answer, 60 by default. |

[`examples/chat_model.toml`](examples/chat_model.toml) shows a service with an OpenAI-style address.

- **What your agent does not report stays unknown.** Without `tool_calls`, a question that needs a tool is "not scored", never a pass. Each tool call needs a `name`, and can have `arguments`, `result` and `error`.
- **Without a cost, `--max-cost` cannot limit your agent.** The run says so before it starts.
- **What counts against the agent:** wrong or empty answers, HTTP 500, and taking too long. Other HTTP errors, connection problems and unusable replies are listed as API errors.
- **Secrets stay out of the file.** Put them in `.env` and start the command with `uv run --env-file .env evalkit`. Only variables starting with `AGENT_` can be used, so a file from someone else cannot collect your other keys. It can still send any `AGENT_` secret to its own address, so read a file you did not write, and load only the secrets that agent needs. The command prints which secrets go where. Do not put a key in `url` or `[request]`, where it cannot be protected.
- **Repeated secrets are hidden** in saved and shown replies, but only when they are repeated as they are. An agent could still save a disguised copy, such as base64, in `evalkit.db`, or have it sent to Gemini with `--judge`.
- **Addresses must use `https`,** except for an agent on your own computer. Redirects and proxy settings are ignored.
- **Questions are really sent.** If your agent can change things, such as issue refunds, point this at a test copy. After HTTP 429, HTTP 503 or a failed connection, a question is sent again.

## How answers are scored

- **Code checks decide.** They look for required words, forbidden words, and tools that must have worked. "Thirty days" counts as "30 days", and "7" does not match "17".
- **Not scored** means the question has only written criteria, which code cannot check. It never counts as a pass.
- **API errors** are listed apart and do not count for or against the agent.
- **The AI judge only advises.** It is a different model from the agent, and its opinion never changes a result. It has not been compared with human labels yet, so do not rely on it. `--judge` sends each question's whole `input`, its criteria, and the agent's answer and tool results to Google, so do not use it with real customer data unless that is allowed.

## Free keys

On a free key, Google may use what you send to improve its products, and people may read it. Use invented data only.

## Three words to know

- **Case:** one test question and what a good answer must include.
- **Run:** one full round of asking the agent the questions.
- **Result:** what the agent did on one case: its answer, tool calls, time, tokens, cost and scores.

## The demo agent

Used when `--agent` is left out. A support assistant for a made-up shop. All its data is invented. It treats customer messages and its own model's tool calls as untrusted:

- Its tools only read data. It cannot issue refunds or change anything.
- The signed-in customer comes from the case, never from the model, so it cannot open another customer's order.
- The API key is only ever sent to Google's Gemini address. Redirects, and proxy or certificate settings in environment variables, cannot change that. This also means it does not work through a proxy.
- Message size, turns, tool calls, retries and network waits are capped.

## Development

```bash
uv run pre-commit install
uv run ruff check && uv run ruff format --check && uv run pytest
```

The tests need no API key and never leave your computer.

## Roadmap

- **Phase 0:** project setup, a target agent, and the first hand-written test cases
- **Phase 1:** command-line runner, code-based checks, and an LLM judge
- **Any agent:** test your own agent over HTTP, not only the demo
- **Phase 2:** Postgres storage, API, and run comparison with confidence intervals
- **Phase 3:** dashboard, evaluation in CI, judge calibration, and deployment
