"""End to end through the real Hermes CLI against a stub model; skipped when Hermes is absent."""
import itertools
import json

import pytest

from birdevolve.cli import main, read_records

pytest.importorskip("mcp")
pytest.importorskip("run_agent")

LESSON = "[schema] The table is called hero."
ids = itertools.count()


def call(name, **arguments):
    return {"tool_calls": [{"id": f"c{next(ids)}", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def test_hermes_submits_and_learns(data, tmp_path, model_server):
    selecting = []

    def reply(body):
        if "You prepare the work" in body["messages"][0]["content"]:
            selecting.append(LESSON in body["messages"][0]["content"])
            return {"content": '{"hero": []}'}
        names = {t["function"]["name"] for t in body.get("tools") or []}
        turns = [m["role"] for m in body["messages"]].count("tool")
        submit = next((n for n in names if n.endswith("submit_sql")), None)
        if submit:
            known = LESSON in json.dumps(body["messages"])
            steps = ["hero"] if known else ["heroes", "hero"]
            if turns < len(steps):
                return call(submit, sql=f"SELECT COUNT(*) FROM {steps[turns]}")
        elif "memory" in names and not turns:
            return call("memory", action="add", target="memory", content=LESSON)
        return {"content": "done"}

    model_server.reply = reply
    code = main(["run", "--name", "h", "--agent", "hermes", "--learn", "execution", "--split", "dev",
                 "--db", "alpha", "--limit", "2", "--data", str(data), "--runs", str(tmp_path / "runs"),
                 "--base-url", model_server.url, "--model", "stub", "--agent-timeout", "120", "--temperature", "0", "--schema", "select"])
    records = read_records(tmp_path / "runs" / "h")
    assert code == 0, records
    assert [r["attempts"] for r in records] == [2, 1]
    assert records[0]["correct"]
    assert selecting == [False, True]  # the [schema] note helps the next selection
    offered = {t["function"]["name"] for b in model_server.seen for t in b.get("tools") or []}
    # No tool may reach the file system, where the gold queries are.
    assert not offered & {"terminal", "read_file", "search_files", "execute_code", "process"}, offered
    solving = [b for b in model_server.seen if any("submit_sql" in t["function"]["name"] for t in b.get("tools") or [])]
    assert all(b["temperature"] == 0 and b["max_tokens"] == 16384 for b in solving)


def test_turn_limit_and_frozen_memory(data, tmp_path, model_server):
    def endless(body):
        names = {t["function"]["name"] for t in body.get("tools") or []}
        run_sql = next((n for n in names if n.endswith("run_sql")), None)
        return call(run_sql, sql=f"SELECT {next(ids)}") if run_sql else {"content": "stop"}

    model_server.reply = endless
    assert main(["run", "--name", "off", "--agent", "hermes", "--learn", "off", "--split", "dev",
                 "--db", "beta", "--limit", "1", "--max-turns", "3", "--data", str(data),
                 "--runs", str(tmp_path / "runs"), "--base-url", model_server.url, "--model", "stub"]) == 0
    record, = read_records(tmp_path / "runs" / "off")
    assert record["attempts"] == 3 and not record["infra"] and record["sql"]
    assert "MEMORY (your personal notes)" not in json.dumps(model_server.seen[0]["messages"])
