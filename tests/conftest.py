import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

QUESTIONS = [
    ("How many heroes are there?", "SELECT COUNT(*) FROM hero"),
    ("Name the tallest hero.", "SELECT name FROM hero ORDER BY height DESC LIMIT 1"),
    ("List hero names from Marvel.", "SELECT name FROM hero WHERE publisher = 'Marvel Comics'"),
]


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "data"
    rows = []
    for db in ("alpha", "beta"):
        folder = root / "dev" / "dev_databases" / db
        (folder / "database_description").mkdir(parents=True)
        with sqlite3.connect(folder / f"{db}.sqlite") as conn:
            conn.execute("CREATE TABLE hero (id INTEGER PRIMARY KEY, name TEXT, height REAL, publisher TEXT)")
            conn.executemany("INSERT INTO hero VALUES (?,?,?,?)", [
                (1, "A", 180, "Marvel Comics"), (2, "B", 200, "DC"), (3, "C", 170, "Marvel Comics")])
        conn.close()
        (folder / "database_description" / "hero.csv").write_text(
            "original_column_name,column_name,column_description,data_format,value_description\n"
            "height,,height in cm,real,\n", encoding="utf-8-sig")
        for q, sql in QUESTIONS:
            rows.append({"question_id": len(rows), "db_id": db, "question": q, "evidence": "",
                         "SQL": sql, "difficulty": "simple"})
    (root / "dev" / "dev.json").write_text(json.dumps(rows))
    return root


@pytest.fixture
def model_server():
    """OpenAI-compatible stub. Set server.reply to a function(body) -> message dict."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, payload, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self._send(200, json.dumps({"object": "list", "data": [
                {"id": "stub", "object": "model", "max_model_len": 65536}]}).encode())

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.seen.append(body)
            message = self.server.reply(body)
            if message is None:
                return self._send(500, b"{}")
            message = {"role": "assistant", "content": None, **message}
            finish = "tool_calls" if message.get("tool_calls") else "stop"
            base = {"id": "x", "created": 0, "model": "stub"}
            usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            if not body.get("stream"):
                return self._send(200, json.dumps({**base, "object": "chat.completion", "usage": usage,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}]}).encode())
            for i, call in enumerate(message.get("tool_calls") or []):
                call["index"] = i
            chunks = [
                {**base, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": message, "finish_reason": None}]},
                {**base, "object": "chat.completion.chunk", "usage": usage,
                 "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
            ]
            self._send(200, b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks)
                       + b"data: [DONE]\n\n", "text/event-stream")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.seen = []
    server.url = f"http://127.0.0.1:{server.server_port}/v1"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
