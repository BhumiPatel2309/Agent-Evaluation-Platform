"""A second agent to test: it converts units, uses no AI, and knows nothing about evalkit.

Start it with `python examples/converter_agent.py`, then see the README.
"""

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UNITS = {("miles", "km"): 1.609344, ("kg", "pounds"): 2.204623, ("inches", "cm"): 2.54}
QUESTION = re.compile(r"(-?\d+(?:\.\d+)?) (\w+) (?:in|to) (\w+)")


def answer(question: str) -> dict:
    found = QUESTION.search(question)
    if not found or found.group(2, 3) not in UNITS:
        return {"text": "Sorry, I can't convert that.", "steps": []}
    amount, (start, end) = float(found[1]), found.group(2, 3)
    result = round(amount * UNITS[start, end], 2)
    step = {"name": "convert", "arguments": {"amount": amount, "from": start, "to": end}}
    return {"text": f"{amount:g} {start} is {result:g} {end}.", "steps": [step]}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = min(int(self.headers.get("Content-Length", 0)), 100_000)
        reply = json.dumps(answer(json.loads(self.rfile.read(length))["question"])).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *_: object) -> None:
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8100
    print(f"listening on http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
