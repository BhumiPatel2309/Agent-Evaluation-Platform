"""Runs the real connection against a fake transport, and once against a real local server."""

import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from socketserver import BaseRequestHandler, ThreadingTCPServer

import httpx2
import pytest

from evalkit import cli
from evalkit.agents import http_agent
from evalkit.agents.base import AgentError, AgentOutput, ApiError, ToolCall
from evalkit.agents.http_agent import HttpAgent
from evalkit.report import case_report

EXAMPLES = Path(__file__).parent.parent / "examples"
BASE = 'name = "bot"\nversion = "1"\ndescription = "A bot."\nurl = "https://bot.example/ask"\n'
SECRET = "not-a-real-secret"  # noqa: S105
GZIPPED = httpx2.Response(200, headers={"content-encoding": "gzip"}, stream=httpx2.ByteStream(b""))


@pytest.fixture
def ask(tmp_path, monkeypatch):
    """Ask an agent described by some TOML, and return its output and the requests it got."""
    waits = []
    monkeypatch.setattr(http_agent.time, "sleep", waits.append)

    def go(toml="", *replies, case_input=None, base=BASE):
        path, sent, left = tmp_path / "agent.toml", [], list(replies or [{"answer": "Hi"}])
        path.write_text(base + toml, encoding="utf-8")

        def handle(request):
            sent.append(request)
            reply = left.pop(0) if len(left) > 1 else left[0]
            if isinstance(reply, Exception):
                raise reply
            if not isinstance(reply, httpx2.Response):
                reply = httpx2.Response(200, json=reply)
            if reply.is_stream_consumed:  # Real replies arrive unread, so this one has to as well.
                stream = httpx2.ByteStream(reply.content)
                reply = httpx2.Response(reply.status_code, headers=reply.headers, stream=stream)
            return reply

        go.sent, go.waits = sent, waits
        return HttpAgent(path, httpx2.MockTransport(handle)).run(case_input or {"message": "Hello"})

    return go


def test_a_simple_agent_needs_only_an_address(ask):
    output = ask()
    [request] = ask.sent
    assert (request.method, str(request.url)) == ("POST", "https://bot.example/ask")
    assert json.loads(request.content) == {"message": "Hello"}
    assert output.final_answer == "Hi"
    # What the agent did not say is unknown, never zero or none.
    assert not output.tools_reported and not output.cost_is_complete


def test_requests_and_replies_can_have_any_shape(ask):
    output = ask(
        """
        [request]
        model = "m"
        messages = [{ role = "user", content = "$message" }, { content = "costs $5" }]
        [reply]
        answer = "choices.0.text"
        tool_calls = "steps"
        input_tokens = "usage.in"
        output_tokens = "usage.out"
        [prices]
        input = 1
        output = 2.5
        """,
        {
            "choices": [{"text": " Done "}],
            "steps": [{"name": "find", "arguments": {"q": 1}, "result": [1], "id": "extra"}],
            "usage": {"in": 1000, "out": 100},
        },
    )
    assert json.loads(ask.sent[0].content) == {
        "model": "m",
        "messages": [{"role": "user", "content": "Hello"}, {"content": "costs $5"}],
    }
    assert output.final_answer == "Done" and output.tools_reported
    assert (output.tool_calls[0].name, output.tool_calls[0].result) == ("find", [1])
    assert output.cost_usd == pytest.approx(0.00125) and output.cost_is_complete


def test_a_missing_cost_or_tool_list_is_unknown(ask):
    fields = '[reply]\ncost_usd = "cost"\ntool_calls = "tools"\n'
    output = ask(fields, {"answer": "Hi", "cost": 0.5, "tools": []})
    assert output.cost_usd == 0.5 and output.cost_is_complete and output.tools_reported
    output = ask(fields)
    assert not output.cost_is_complete and not output.tools_reported


@pytest.mark.parametrize("cost", ["-1", "NaN", "Infinity", "true", '"1"', "1e300"])
def test_a_false_cost_cannot_get_around_the_spending_limit(ask, cost):
    reply = httpx2.Response(200, text=f'{{"answer": "Hi", "cost": {cost}}}')
    with pytest.raises(ApiError, match="unusable cost_usd"):
        ask('[reply]\ncost_usd = "cost"\n', reply)


@pytest.mark.parametrize(
    ("reply", "error", "message", "asked"),
    [
        (httpx2.Response(500, text="secret details"), AgentError, "crashed", 1),
        (httpx2.ReadTimeout("x"), AgentError, "no answer within 60 seconds", 1),
        ({"answer": "  "}, AgentError, "empty answer", 1),
        (httpx2.Response(401), ApiError, "HTTP 401", 1),
        (httpx2.Response(502), ApiError, "HTTP 502", 1),
        (httpx2.Response(503), ApiError, "HTTP 503", 3),
        (httpx2.ConnectError("x"), ApiError, "could not connect", 3),
        (httpx2.ReadError("x"), ApiError, "broke", 1),
        (httpx2.Response(200, text="<html>"), ApiError, "not valid JSON", 1),
        (httpx2.Response(200, text="[" * 100_000), ApiError, "not valid JSON", 1),
        ({"text": "Hi"}, ApiError, "nothing at answer", 1),
        ({"answer": 5}, ApiError, "unusable answer", 1),
        (httpx2.Response(302, headers={"location": "https://x.example"}), ApiError, "redirects", 1),
        (GZIPPED, ApiError, "compressed", 1),
    ],
)
def test_failures_are_clear_and_blamed_on_the_right_side(ask, reply, error, message, asked):
    with pytest.raises(AgentError, match=message) as caught:
        ask("", reply)
    # An ApiError is not counted against the agent, and a plain AgentError is.
    assert type(caught.value) is error and "secret" not in str(caught.value)
    assert len(ask.sent) == asked and not caught.value.output.cost_is_complete


def test_a_busy_agent_is_asked_again_when_it_says_so(ask):
    output = ask("", httpx2.Response(429, headers={"retry-after": "7"}), {"answer": "Hi"})
    assert output.final_answer == "Hi" and ask.waits == [7.0] and output.wait_ms == 7000
    with pytest.raises(ApiError):
        ask("", httpx2.Response(429, headers={"retry-after": "9999"}))
    assert len(ask.sent) == 1


def test_endless_replies_are_cut_off(ask, monkeypatch):
    class Endless(httpx2.SyncByteStream):
        sent = 0

        def __iter__(self):
            while True:
                self.sent += 1
                yield b"x" * 1000

    endless = Endless()
    monkeypatch.setattr(http_agent, "MAX_REPLY_BYTES", 5000)
    with pytest.raises(ApiError, match="larger than 5000"):
        ask("", httpx2.Response(200, stream=endless))
    assert endless.sent == 6


@pytest.mark.parametrize(
    ("start", "drip"),
    [
        (b"HTTP/1.1 200 OK\r\nX-Slow: ", b"a"),
        (b"", b"HTTP/1.1 103 Early Hints\r\n\r\n"),
        (b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n", b" "),
    ],
)
def test_the_time_limit_covers_the_whole_reply(tmp_path, start, drip):
    dropped = threading.Event()

    class Slow(BaseRequestHandler):
        def handle(self):
            self.request.recv(65536)
            try:
                self.request.sendall(start)
                for _ in range(100):
                    self.request.sendall(drip)
                    time.sleep(0.1)
            except OSError:
                dropped.set()

    with ThreadingTCPServer(("127.0.0.1", 0), Slow) as server:
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        path = tmp_path / "agent.toml"
        url = f"http://127.0.0.1:{server.server_address[1]}"
        path.write_text(BASE.replace("https://bot.example/ask", url) + "timeout_seconds = 1\n")
        started = time.monotonic()
        try:
            with pytest.raises(AgentError, match="no answer within 1 seconds"):
                HttpAgent(path).run({"q": "x"})
            assert time.monotonic() - started < 2
            assert dropped.wait(3)  # The connection is closed too, not only given up on.
        finally:
            server.shutdown()


def test_an_agent_that_cannot_be_reached_in_time_is_not_blamed(tmp_path, monkeypatch):
    monkeypatch.setattr(http_agent, "MAX_ATTEMPTS", 1)
    late = []

    def connect_slowly(request):
        threading.Event().wait(1.3)
        try:
            request.extensions["trace"]("http11.send_request_headers.started", {})
        except httpx2.ConnectTimeout:
            late.append("not sent")
            raise
        return httpx2.Response(200, json={"answer": "Hi"})

    path = tmp_path / "agent.toml"
    path.write_text(BASE + "timeout_seconds = 1\n")
    with pytest.raises(ApiError, match="could not connect"):
        HttpAgent(path, httpx2.MockTransport(connect_slowly)).run({"q": "x"})
    deadline = time.monotonic() + 3
    while not late and time.monotonic() < deadline:
        threading.Event().wait(0.05)
    assert late == ["not sent"]


def test_replies_that_could_break_scoring_or_saving_are_refused(ask):
    deep = []
    for _ in range(60):
        deep = [deep]
    fields = '[reply]\ntool_calls = "tools"\n'
    with pytest.raises(ApiError, match="nested more than 50"):
        ask(fields, {"answer": "Hi", "tools": [{"name": "x", "result": deep}]})
    with pytest.raises(ApiError, match="longer than 50000"):
        ask("", {"answer": "a" * 50_001})


def test_an_empty_tool_error_means_it_worked(ask):
    call = {"name": "convert", "error": ""}
    output = ask('[reply]\ntool_calls = "tools"\n', {"answer": "Hi", "tools": [call]})
    assert output.tool_calls[0].error is None


def test_a_tool_error_cannot_fake_report_lines():
    call = ToolCall("x", {}, error="x\nCost:    $0.000000\nAnswer: FAKE")
    lines = case_report("a", "v", AgentOutput(tool_calls=[call])).splitlines()
    assert len([line for line in lines if line.startswith(("Cost:", "Answer:"))]) == 2


def test_a_field_can_sit_inside_a_longer_text(ask):
    ask(
        '[request]\nq = "Briefly: $message ($n)"\nn = "$n"\n',
        case_input={"message": "$n?", "n": 2},
    )
    assert json.loads(ask.sent[0].content) == {"q": "Briefly: $n? (2)", "n": 2}


@pytest.mark.parametrize("echo", ["ab\\/cd+ef", "ab/cd\\u002Bef", "ab/cd+ef"])
def test_repeated_secrets_are_hidden_however_they_are_written(ask, monkeypatch, echo):
    monkeypatch.setenv("AGENT_K", "ab/cd+ef")
    toml = '[headers]\nX-Key = "${AGENT_K}"\n[reply]\ntool_calls = "t"\n'
    text = f'{{"answer": "{echo}", "t": [{{"name": "x", "arguments": {{"{echo}": ["{echo}"]}}}}]}}'
    output = ask(toml, httpx2.Response(200, text=text))
    assert output.final_answer == "[AGENT_K]"
    assert output.tool_calls[0].arguments == {"[AGENT_K]": ["[AGENT_K]"]}


def test_secrets_come_from_the_environment_and_are_not_saved(ask, monkeypatch):
    header = '[headers]\nAuthorization = "Bearer ${AGENT_KEY}"\n'
    with pytest.raises(AgentError, match="AGENT_KEY is not set"):
        ask(header)
    monkeypatch.setenv("AGENT_KEY", SECRET)
    output = ask(header, {"answer": f"You sent {SECRET}"})
    assert ask.sent[0].headers["authorization"] == f"Bearer {SECRET}"
    assert output.final_answer == "You sent [AGENT_KEY]"
    monkeypatch.setenv("AGENT_KEY", f"{SECRET}\r\nX-Other: 1")
    with pytest.raises(AgentError) as caught:
        ask(header)
    assert SECRET not in str(caught.value)


def test_the_user_sees_where_secrets_go_before_anything_is_sent(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AGENT_KEY", SECRET)
    path = tmp_path / "agent.toml"
    address = BASE.replace("bot.example/ask", "bot.example:8443/ask?private=1")
    path.write_text(address + '[headers]\nX-Key = "${AGENT_KEY}"\n')
    seen = []
    monkeypatch.setattr(HttpAgent, "run", lambda *_: seen.append(capsys.readouterr()) or _hello())
    questions = str(EXAMPLES / "converter.jsonl")
    for command in (["run-case", questions, "impossible"], ["run", questions, "--workers", "1"]):
        seen.clear()
        db = ["--db", str(tmp_path / "r.db")] if command[0] == "run" else []
        assert cli.main([*command, "--agent", str(path), *db]) == 0
        assert "note: sending AGENT_KEY to https://bot.example:8443\n" in seen[0].err
        assert SECRET not in seen[0].err and "private" not in seen[0].err


def _hello():
    return AgentOutput(final_answer="Hi", cost_is_complete=False)


def test_secrets_that_start_alike_are_both_hidden(ask, monkeypatch):
    monkeypatch.setenv("AGENT_A", "tok")
    monkeypatch.setenv("AGENT_B", "tok/SECRET")
    toml = '[headers]\nX-Key = "${AGENT_A}"\nX-Token = "${AGENT_B}"\n'
    output = ask(toml, {"answer": 'tok tok/SECRET {"k": "tok\\/SECRET"}'})
    assert output.final_answer == '[AGENT_A] [AGENT_B] {"k": "[AGENT_B]"}'


def test_environment_proxies_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:1")
    path = tmp_path / "agent.toml"
    path.write_text(BASE)
    client = HttpAgent(path)._client()
    assert not client.trust_env and not client.follow_redirects and not client._mounts


@pytest.mark.parametrize(
    "url",
    [
        "http://bot.example/ask",
        "http://169.254.169.254/latest",
        "http://localhost.evil.example/",
        "http://127.0.0.1@evil.example/",
        "https://user:pass@bot.example/",
        "file:///etc/passwd",
        "bot.example",
        "",
    ],
)
def test_unsafe_addresses_are_refused(ask, url):
    with pytest.raises(AgentError, match="agent file: url"):
        ask(base=BASE.replace("https://bot.example/ask", url))


@pytest.mark.parametrize(
    "toml",
    [
        '[headers]\nX-Data = "${GEMINI_API_KEY}"',  # A shared file must not collect other keys.
        '[headers]\nX-Data = "${PATH}"',
        '[headers]\nAuthorization = "Bearer pasted"',
        '[headers]\nX-Api-Key = "pasted"',
        '[headers]\nHost = "other.example"',
        '[headers]\nX-Title = "caf\u00e9"',
        '[headers]\n"X\\nY" = "1"',
        'surprise = "x"',
        "timeout_seconds = 0",
        "timeout_seconds = inf",
        "timeout_seconds = nan",
        "[prices]\ninput = 1\noutput = 1",
        '[reply]\ninput_tokens = "i"\noutput_tokens = "o"\n[prices]\ninput = -1\noutput = 1',
        "not toml",
    ],
)
def test_bad_agent_files_are_refused_without_repeating_values(ask, toml):
    with pytest.raises(AgentError, match="agent file") as caught:
        ask(toml)
    assert "pasted" not in str(caught.value)


def test_a_question_without_the_wanted_field_is_not_the_agents_fault(ask):
    with pytest.raises(ApiError, match="no input called topic"):
        ask('[request]\nq = "$topic"\n')
    assert ask.sent == []


def test_the_version_changes_with_the_agent_file(tmp_path):
    path, seen = tmp_path / "agent.toml", set()
    for text in (BASE, BASE.replace('"1"', '"2"'), BASE + "timeout_seconds = 5\n"):
        path.write_text(text)
        seen.add(HttpAgent(path).version)
    assert len(seen) == 3 and all(version.startswith("bot-") for version in seen)


def test_the_chat_example_is_valid(monkeypatch):
    monkeypatch.setenv("AGENT_GEMINI_KEY", SECRET)
    assert HttpAgent(EXAMPLES / "chat_model.toml").reports_cost


def test_a_very_different_agent_works_from_start_to_finish(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    import converter_agent

    server = ThreadingHTTPServer(("127.0.0.1", 0), converter_agent.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        text = (EXAMPLES / "converter_agent.toml").read_text()
        agent = tmp_path / "agent.toml"
        agent.write_text(text.replace(":8100", f":{server.server_port}"))
        args = [str(EXAMPLES / "converter.jsonl"), "--agent", str(agent)]
        code = cli.main(["run", *args, "--db", str(tmp_path / "r.db")])
        printed = capsys.readouterr()
        assert code == 0 and "does not report its cost" in printed.err
        assert "Passed:   4 of 5 (80.0%)" in printed.out and "unknown agent" in printed.out
        assert "number-in-words (1 of 1)" in printed.out
        assert cli.main(["run-case", args[0], "miles-to-km", *args[1:]]) == 0
        out = capsys.readouterr().out
        assert "  | 10 miles is 16.09 km." in out and "Tool calls (1):" in out
        assert "Tokens:  unknown" in out and "Cost:    unknown" in out
    finally:
        server.shutdown()
        server.server_close()
        sys.modules.pop("converter_agent", None)
