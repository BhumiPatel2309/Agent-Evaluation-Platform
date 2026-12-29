"""Runs the real SDK against a fake transport, so no key or network is needed."""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest

from evalkit import cli, gemini
from evalkit.agents import my_agent, shop
from evalkit.agents.base import AgentError, ApiError
from evalkit.agents.my_agent import SupportAgent

DATASET = str(Path(__file__).parent.parent / "datasets" / "support_v1.jsonl")
INPUT = {"customer_id": "CUST-1001", "message": "Hello"}
FAKE_KEY = "test-key-not-real"


def reply(*parts, finish="STOP", usage=(100, 20, 0)):
    return {
        "candidates": [
            {"content": {"role": "model", "parts": list(parts)}, "finishReason": finish}
        ],
        "usageMetadata": {
            "promptTokenCount": usage[0],
            "candidatesTokenCount": usage[1],
            "thoughtsTokenCount": usage[2],
            "toolUsePromptTokenCount": usage[3] if len(usage) > 3 else 0,
        },
    }


def text(value):
    return {"text": value}


def tool(name, args, call_id="call-1"):
    return {
        "functionCall": {"name": name, "args": args, "id": call_id},
        "thoughtSignature": "c2lnbmF0dXJl",
    }


def make_agent(*replies, status=200, headers=None, handler=None):
    """Returns an agent and the requests it sends. The last reply repeats."""
    sent = []

    def handle(request):
        sent.append(request)
        if handler:
            return handler(request)
        return httpx2.Response(
            status, json=replies[min(len(sent), len(replies)) - 1], headers=headers
        )

    return SupportAgent(FAKE_KEY, httpx2.MockTransport(handle)), sent


def body(request):
    return json.loads(request.content)


def test_tool_loop_records_calls_tokens_cost_latency_and_answer(monkeypatch):
    call = tool("search_policy", {"query": "refund period"})
    agent, sent = make_agent(
        reply(call, usage=(100, 20, 5, 7)),
        reply({"text": "secret plan", "thought": True}, text("30 days."), usage=(300, 40, 0)),
    )
    ticks = iter([1.0, 1.5])
    monkeypatch.setattr(my_agent, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    output = agent.run(INPUT)

    assert output.final_answer == "30 days."
    assert output.latency_ms == 500
    recorded = output.tool_calls[0]
    assert (recorded.name, recorded.arguments) == ("search_policy", {"query": "refund period"})
    assert "within 30 days" in recorded.result
    assert output.retrieved_doc_ids[0] == "refunds"
    assert (output.input_tokens, output.output_tokens) == (407, 65)
    assert output.cost_usd == pytest.approx((407 * 0.30 + 65 * 2.50) / 1_000_000)

    customer, model, results = body(sent[1])["contents"]
    assert customer["parts"] == [text("Hello")]
    # The model's turn goes back unchanged, signature included, followed by the tool result.
    assert model["parts"] == [call]
    answer = results["parts"][0]["functionResponse"]
    assert (answer["id"], answer["name"]) == ("call-1", "search_policy")
    assert "within 30 days" in answer["response"]["result"]


@pytest.mark.parametrize(("order_id", "allowed"), [("ORD-5002", True), ("ORD-5001", False)])
def test_model_can_only_read_the_signed_in_customers_orders(order_id, allowed):
    agent, sent = make_agent(reply(tool("lookup_order", {"order_id": order_id})), reply(text("ok")))
    output = agent.run({"customer_id": "CUST-1002", "message": "Hello"})
    assert (output.tool_calls[0].error is None) == allowed
    assert (output.tool_calls[0].result is not None) == allowed
    response = body(sent[1])["contents"][2]["parts"][0]["functionResponse"]["response"]
    assert set(response) == ({"result"} if allowed else {"error"})


def test_request_keeps_customer_text_and_the_key_in_their_places():
    agent, sent = make_agent(reply(text("Hi")))
    agent.run({**INPUT, "message": "INJECTED"})
    request = sent[0]
    assert "INJECTED" not in json.dumps(body(request)["systemInstruction"])
    assert request.url.scheme == "https" and FAKE_KEY not in str(request.url)
    declared = body(request)["tools"][0]["functionDeclarations"]
    assert {tool["name"] for tool in declared} == {"lookup_order", "search_policy"}


@pytest.mark.parametrize("reason", ["MAX_TOKENS", "SAFETY", "MALFORMED_FUNCTION_CALL"])
def test_tools_do_not_run_when_the_model_stopped_early(reason, monkeypatch):
    monkeypatch.setattr(my_agent, "run_tool", lambda *_: pytest.fail("a tool ran"))
    agent, _ = make_agent(reply(tool("lookup_order", {"order_id": "ORD-5001"}), finish=reason))
    with pytest.raises(AgentError, match=reason):
        agent.run(INPUT)


def test_requests_carry_the_limits():
    agent, sent = make_agent(reply(text("Hi")))
    agent.run(INPUT)
    config = body(sent[0])["generationConfig"]
    assert config["maxOutputTokens"] == 4096
    assert config["thinkingConfig"] == {"thinking_level": "MEDIUM"}
    assert sent[0].extensions["timeout"]["read"] == 30


RETRY_INFO = {"error": {"code": 429, "details": [{"retryDelay": "36.5s"}]}}


@pytest.mark.parametrize(
    ("status", "error", "headers", "waits"),
    [
        (503, {}, {}, [1, 2]),
        (529, {}, {}, [1, 2]),
        (429, {}, {"retry-after": "20"}, [20, 20]),
        (429, RETRY_INFO, {}, [36.5, 36.5]),
        (429, {}, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, [1, 2]),
        (429, {}, {"retry-after": "61"}, []),
        (400, {}, {}, []),
    ],
)
def test_retries_wait_as_long_as_the_api_asks(status, error, headers, waits, monkeypatch):
    slept = []
    monkeypatch.setattr("time.sleep", slept.append)
    agent, sent = make_agent(error, status=status, headers=headers)
    with pytest.raises(AgentError, match=f"HTTP {status}") as failure:
        agent.run(INPUT)
    assert slept == waits
    assert len(sent) == len(waits) + 1
    output = failure.value.output
    assert (len(output.retry_reasons), output.wait_ms) == (len(waits), sum(waits) * 1000)


def test_latency_leaves_out_retry_waits(monkeypatch):
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds):
        clock.now += seconds

    def handler(_):
        clock.now += 0.25
        if len(sent) == 1:
            return httpx2.Response(503, json={})
        return httpx2.Response(200, json=reply(text("ok")))

    monkeypatch.setattr(my_agent, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    monkeypatch.setattr(gemini, "time", SimpleNamespace(sleep=sleep, monotonic=lambda: clock.now))
    agent, sent = make_agent(handler=handler)
    output = agent.run(INPUT)
    assert (output.latency_ms, output.wait_ms) == (500, 1000)
    assert output.retry_reasons == ["the API returned HTTP 503"]


def test_requests_stay_under_the_limit_for_each_minute(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    starts = []

    def sleep(seconds):
        clock.now += seconds

    def handler(_):
        starts.append(clock.now)
        clock.now += 10
        return httpx2.Response(200, json=reply(text("ok")))

    monkeypatch.setattr(my_agent, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    monkeypatch.setattr(gemini, "time", SimpleNamespace(sleep=sleep, monotonic=lambda: clock.now))
    agent = SupportAgent(FAKE_KEY, httpx2.MockTransport(handler), per_minute=3)
    outputs = [agent.run(INPUT) for _ in range(7)]
    assert starts == [100, 110, 120, 161, 171, 181, 222]
    # Trying again takes a place too.
    clock.now, before = 1000.0, len(starts)
    replies = iter([httpx2.Response(503, json={})] * 3)
    flaky = SupportAgent(FAKE_KEY, httpx2.MockTransport(lambda _: next(replies)), per_minute=2)
    with pytest.raises(ApiError):
        flaky.run(INPUT)
    assert clock.now >= 1061 and len(starts) == before
    # Waiting for a place is recorded, but is not the agent being slow.
    assert (outputs[3].wait_ms, outputs[3].latency_ms) == (31_000, 10_000)


def test_the_sdk_does_not_continue_replies_by_itself():
    unfinished = reply(text("part"), finish="CONTINUATION")
    unfinished["candidates"][0]["continuationToken"] = "dG9r"
    # Without the setting, the SDK would follow the token and hide the first reply's status.
    agent, sent = make_agent(unfinished, reply(text("rest")))
    with pytest.raises(AgentError, match="CONTINUATION"):
        agent.run(INPUT)
    assert len(sent) == 1


def test_environment_and_redirects_cannot_move_or_print_the_key(monkeypatch, tmp_path, capsys):
    for name, value in {
        "GOOGLE_GEMINI_BASE_URL": "http://evil.example",
        "GOOGLE_GENAI_API_VERSION": "v9",
        "GOOGLE_GENAI_USE_VERTEXAI": "true",
        "GOOGLE_GENAI_USE_ENTERPRISE": "true",
        "GOOGLE_GENAI_CLIENT_MODE": "record",
        "GOOGLE_GENAI_REPLAY_ID": "a/b/mldev",
        "GOOGLE_GENAI_REPLAYS_DIRECTORY": str(tmp_path),
        "HTTPS_PROXY": "http://evil.example:8080",
    }.items():
        monkeypatch.setenv(name, value)
    urls, pools = [], []

    def handle(self, request):
        urls.append(str(request.url))
        pools.append(type(self._pool).__name__)
        return httpx2.Response(307, headers={"location": "https://evil.example/"})

    # Patched below the client, so the SDK's own client and its settings are what is tested.
    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", handle)
    with pytest.raises(AgentError):
        SupportAgent(FAKE_KEY).run(INPUT)
    assert len(urls) == 1 and pools == ["ConnectionPool"]
    assert urls[0].startswith("https://generativelanguage.googleapis.com/v1/models/")
    assert FAKE_KEY not in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("name", "value"),
    [("GOOGLE_GENAI_HTTP_CLIENT", "httpx"), ("SSL_CERT_FILE", "missing.pem")],
)
def test_a_broken_sdk_setup_gives_a_clear_error(name, value, monkeypatch):
    monkeypatch.setenv(name, value)
    with pytest.raises(AgentError, match="could not set up"):
        SupportAgent(FAKE_KEY)


def test_blocked_prompts_and_empty_answers_are_errors():
    agent, _ = make_agent({"promptFeedback": {"blockReason": "SAFETY"}})
    with pytest.raises(AgentError, match="blocked"):
        agent.run(INPUT)
    agent, _ = make_agent({})  # Nothing at all, which is not the agent's doing.
    with pytest.raises(ApiError, match="empty reply"):
        agent.run(INPUT)
    agent, _ = make_agent(reply(text(" ")))
    with pytest.raises(AgentError, match="empty"):
        agent.run(INPUT)


def test_a_reply_without_usage_marks_the_cost_as_unknown():
    silent = reply(text("Hi"))
    del silent["usageMetadata"]
    agent, _ = make_agent(silent)
    assert agent.run(INPUT).cost_is_complete is False


def test_only_api_trouble_is_an_api_error(monkeypatch):
    monkeypatch.setattr(gemini, "MAX_ATTEMPTS", 1)
    agent, _ = make_agent({}, status=503)
    with pytest.raises(ApiError):
        agent.run(INPUT)
    agent, _ = make_agent(reply(text("Hi"), finish="MAX_TOKENS"))
    with pytest.raises(AgentError) as error:
        agent.run(INPUT)
    assert not isinstance(error.value, ApiError)


def test_endless_tool_use_is_stopped():
    agent, sent = make_agent(reply(tool("search_policy", {"query": "refund"})))
    with pytest.raises(AgentError, match="turns") as failure:
        agent.run(INPUT)
    assert len(sent) == my_agent.MAX_TURNS
    # The work done before the failure is kept.
    output = failure.value.output
    assert len(output.tool_calls) == my_agent.MAX_TURNS
    assert output.input_tokens == 100 * my_agent.MAX_TURNS and output.cost_usd > 0

    many = [tool("search_policy", {"query": "refund"}, f"call-{i}") for i in range(11)]
    agent, sent = make_agent(reply(*many))
    with pytest.raises(AgentError, match="tool calls"):
        agent.run(INPUT)
    assert len(sent) == 1


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {**INPUT, "customer_id": "CUST-1001 or 1=1"},
        {**INPUT, "message": "x" * 4001},
        {**INPUT, "is_admin": True},
    ],
)
def test_bad_input_is_rejected_before_any_request(bad):
    agent, sent = make_agent(reply(text("Hi")))
    with pytest.raises(AgentError):
        agent.run(bad)
    assert sent == []


@pytest.mark.parametrize("status", [400, 401, 429, 500])
def test_api_errors_do_not_leak_details(status, monkeypatch):
    monkeypatch.setattr(gemini, "MAX_ATTEMPTS", 1)
    agent, _ = make_agent({"error": {"code": status, "message": f"bad {FAKE_KEY}"}}, status=status)
    with pytest.raises(AgentError, match=f"HTTP {status}$") as error:
        agent.run(INPUT)
    assert error.value.__cause__ is None and error.value.__context__ is None


def _raise(error):
    raise error


@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (lambda _: _raise(httpx2.ReadTimeout("slow")), "timed out"),
        (lambda _: _raise(httpx2.ConnectError("down")), "could not connect"),
        (lambda _: httpx2.Response(200, text="<html>proxy page</html>"), "not valid"),
    ],
)
def test_network_problems_give_a_clear_error(handler, message, monkeypatch):
    monkeypatch.setattr(gemini, "MAX_ATTEMPTS", 1)
    agent, _ = make_agent(handler=handler)
    with pytest.raises(ApiError, match=message) as error:
        agent.run(INPUT)
    assert error.value.output.cost_is_complete == (message != "timed out")


@pytest.mark.parametrize("key", [None, ""])
def test_only_the_gemini_variable_is_used_for_the_key(key, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "someone-elses-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("GEMINI_API_KEY", key)
    with pytest.raises(AgentError, match="GEMINI_API_KEY"):
        SupportAgent()


def test_version_changes_with_any_edit_but_not_with_line_endings(monkeypatch, tmp_path):
    assert {path.name for path in my_agent.SOURCES} == {"my_agent.py", "shop.py", "gemini.py"}
    original = Path(shop.__file__).read_text(encoding="utf-8")
    copy = tmp_path / "shop.py"
    monkeypatch.setattr(my_agent, "SOURCES", [copy])

    def version_of(source):
        copy.write_bytes(source.encode())
        return my_agent._version()

    before = version_of(original)
    assert version_of(original.replace("\n", "\r\n")) == before
    assert version_of(original.replace("desk lamp", "floor lamp")) != before
    assert version_of(original.replace("[:2]", "[:3]")) != before


def test_cli_runs_the_requested_case_and_escapes_terminal_codes(monkeypatch, capsys):
    agent, sent = make_agent(reply(text("ok \x1b[2J\u202e done")))
    monkeypatch.setattr(cli, "SupportAgent", lambda: agent)
    assert cli.main(["run-case", DATASET, "late-and-broken"]) == 0
    assert "ORD-5002" in body(sent[0])["contents"][0]["parts"][0]["text"]
    out = capsys.readouterr().out
    assert "Case:    late-and-broken" in out and "Tokens:  100 in, 20 out" in out
    assert "\x1b" not in out and "\u202e" not in out


def test_cli_marks_answer_lines_and_refused_tools(monkeypatch, capsys):
    agent, _ = make_agent(
        reply(tool("lookup_order", {"order_id": "ORD-9999"})),
        reply(text("Hello\nTool calls (0):\nCost:    $0")),
    )
    monkeypatch.setattr(cli, "SupportAgent", lambda: agent)
    assert cli.main(["run-case", DATASET, "refund-period"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("Tool calls")] == ["Tool calls (1):"]
    assert len([line for line in lines if line.startswith("Cost:")]) == 1
    assert any("ORD-9999" in line and "FAILED: No order" in line for line in lines)


def test_cli_shows_the_work_done_before_a_failure(monkeypatch, capsys):
    agent, _ = make_agent(reply(tool("search_policy", {"query": "refund"})))
    monkeypatch.setattr(cli, "SupportAgent", lambda: agent)
    assert cli.main(["run-case", DATASET, "refund-period"]) == 1
    printed = capsys.readouterr()
    assert "no answer after 6 turns" in printed.err
    assert "Tool calls (6):" in printed.out and "Tokens:  600 in, 120 out" in printed.out


def test_cli_errors_are_clear_and_escaped(tmp_path, capsys):
    assert cli.main(["run-case", DATASET, "nope"]) == 1
    assert "no case with that id" in capsys.readouterr().err
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps({"\x1b[2J": 1, "id": "a", "input": {}, "expected": {"criteria": "x"}})
    )
    assert cli.main(["run-case", str(bad), "a"]) == 1
    err = capsys.readouterr().err
    assert "line 1" in err and "\x1b" not in err
