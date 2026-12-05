"""An OpenAI-compatible chat server that plays a scripted policy, to test the eval pipeline without a GPU.

    python scripted_server.py data/v2/test.jsonl data/v2/test_long.jsonl --port 8011

The request's model name picks the policy: oracle, date_blind, never_abstain or always_abstain (make_dataset.POLICIES).
Each episode replays the tool outputs so far, so the server keeps no state. A request that matches no graph row,
such as an exam question, is answered "The answer is (A).". Expected rewards per policy are in the dataset's stats.json.
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from make_dataset import POLICIES

ROWS = []


def find_row(messages):
    text = "\n".join(m.get("content") or "" for m in messages if m.get("role") == "user")
    return next((r for r in ROWS if r["prompt"] in text), None)


def as_edge(node, item):
    edge = (node, item["relation"], item["target"])
    return edge + (item["valid_from"], item["valid_to"]) if "valid_from" in item else edge


def next_move(row, messages, policy_name):
    """(tool node, None) for the next neighbors call, or (None, final reply text)."""
    if policy_name == "always_abstain":
        return None, json.dumps({"answer": None, "edges": []})
    policy, relations = POLICIES[policy_name], json.loads(row["relations"])
    node, path = row["start"], []
    for message in (m for m in messages if m.get("role") == "tool"):
        try:
            items = json.loads(message.get("content") or "")
        except ValueError:
            items = []
        out = [(i["id"], as_edge(node, i)) for i in items] if isinstance(items, list) else []
        pick = policy(out, relations[len(path)], row["date"])
        if pick is None:
            return None, json.dumps({"answer": None, "edges": []})
        path.append(pick)
        node = dict(out)[pick][2]
        if len(path) == len(relations):
            return None, json.dumps({"answer": node, "edges": path})
    return node, None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") in ("/health", ""):
            return self.reply(200, {"status": "ok"})
        if self.path.startswith("/v1/models"):
            return self.reply(200, {"object": "list", "data": [{"id": p, "object": "model"} for p in POLICIES]})
        return self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"):
            return self.reply(404, {"error": "not found"})
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        model, messages = request.get("model"), request.get("messages", [])
        if model not in POLICIES:
            return self.reply(400, {"error": f"unknown policy {model!r}; one of {sorted(POLICIES)}"})
        row = find_row(messages)
        node, text = (None, "The answer is (A).") if row is None else next_move(row, messages, model)
        message = {"role": "assistant", "content": text}
        if node is not None:
            call = {"id": f"call-{time.monotonic_ns()}", "type": "function",
                    "function": {"name": "neighbors", "arguments": json.dumps({"node": node})}}
            message = {"role": "assistant", "content": "", "tool_calls": [call]}
        self.reply(200, {
            "id": f"chatcmpl-{time.monotonic_ns()}", "object": "chat.completion", "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": message, "logprobs": None,
                         "finish_reason": "tool_calls" if node is not None else "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="+", help="JSONL splits whose prompts the server should recognise")
    p.add_argument("--port", type=int, default=8011)
    a = p.parse_args()
    for path in a.datasets:
        with open(path) as f:
            ROWS.extend(json.loads(line) for line in f if line.strip())
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
