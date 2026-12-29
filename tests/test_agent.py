"""Runs the real SDK against a fake transport, so no key or network is needed."""

import json
from types import SimpleNamespace

import httpx2
import pytest

from evalkit import cli
from evalkit.agents import my_agent
from evalkit.agents.base import AgentError
from evalkit.agents.my_agent import SupportAgent

DATASET = "datasets/support_v1.jsonl"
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


def make_agent(*replies, status=200, handler=None):
    """Returns an agent and the requests it sends. The last reply repeats."""
    sent = []

    def handle(request):
        sent.append(request)
        if handler:
            return handler(request)
        return httpx2.Response(status, json=replies[min(len(sent), len(replies)) - 1])

    http_client = httpx2.Client(transport=httpx2.MockTransport(handle))
    return SupportAgent(FAKE_KEY, http_client), sent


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
    agent.run({"customer_id": "CUST-1002", "message": "Hello"})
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


def test_failed_requests_are_tried_three_times(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    agent, sent = make_agent({"error": {"code": 503}}, status=503)
    with pytest.raises(AgentError, match="HTTP 503"):
        agent.run(INPUT)
    assert len(sent) == 3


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
    }.items():
        monkeypatch.setenv(name, value)
    urls = []

    def handle(_, request):
        urls.append(str(request.url))
        return httpx2.Response(307, headers={"location": "https://evil.example/"})

    # Patched below the client, so the SDK's own client and its settings are what is tested.
    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", handle)
    with pytest.raises(AgentError):
        SupportAgent(FAKE_KEY).run(INPUT)
    assert len(urls) == 1
    assert urls[0].startswith("https://generativelanguage.googleapis.com/v1/models/")
    assert FAKE_KEY not in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_blocked_prompts_and_empty_answers_are_errors():
    agent, _ = make_agent({"promptFeedback": {"blockReason": "SAFETY"}})
    with pytest.raises(AgentError, match="blocked"):
        agent.run(INPUT)
    agent, _ = make_agent(reply(text(" ")))
    with pytest.raises(AgentError, match="empty"):
        agent.run(INPUT)


def test_endless_tool_use_is_stopped():
    agent, sent = make_agent(reply(tool("search_policy", {"query": "refund"})))
    with pytest.raises(AgentError, match="turns"):
        agent.run(INPUT)
    assert len(sent) == my_agent.MAX_TURNS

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
    monkeypatch.setattr(my_agent, "MAX_ATTEMPTS", 1)
    agent, _ = make_agent({"error": {"code": status, "message": f"bad {FAKE_KEY}"}}, status=status)
    with pytest.raises(AgentError, match=f"HTTP {status}$") as error:
        agent.run(INPUT)
    assert error.value.__suppress_context__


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
    monkeypatch.setattr(my_agent, "MAX_ATTEMPTS", 1)
    agent, _ = make_agent(handler=handler)
    with pytest.raises(AgentError, match=message):
        agent.run(INPUT)


@pytest.mark.parametrize("key", [None, ""])
def test_only_the_gemini_variable_is_used_for_the_key(key, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "someone-elses-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("GEMINI_API_KEY", key)
    with pytest.raises(AgentError, match="GEMINI_API_KEY"):
        SupportAgent()


@pytest.mark.parametrize("name", ["SYSTEM_PROMPT", "TOOLS", "POLICIES", "MAX_TURNS"])
def test_version_changes_with_the_agents_setup(name, monkeypatch):
    before = my_agent._version()
    monkeypatch.setattr(my_agent, name, "something else")
    assert my_agent._version() != before


def test_cli_runs_the_requested_case_and_escapes_terminal_codes(monkeypatch, capsys):
    agent, sent = make_agent(reply(text("ok \x1b[2J\u202e done")))
    monkeypatch.setattr(cli, "SupportAgent", lambda: agent)
    assert cli.main(["run-case", DATASET, "late-and-broken"]) == 0
    assert "ORD-5002" in body(sent[0])["contents"][0]["parts"][0]["text"]
    out = capsys.readouterr().out
    assert "Case:    late-and-broken" in out and "Tokens:  100 in, 20 out" in out
    assert "\x1b" not in out and "\u202e" not in out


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
