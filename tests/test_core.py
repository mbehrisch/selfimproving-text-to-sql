import json

import pytest

from birdevolve import db, evaluate
from birdevolve.cli import feedback, main, read_records
from birdevolve.data import db_file, load
from birdevolve.llm import extract_sql


def hero(data):
    return data / "dev" / "dev_databases" / "alpha" / "alpha.sqlite"


def test_database_is_read_only(data, tmp_path):
    for sql in ("DELETE FROM hero", "DROP TABLE hero", f"ATTACH '{tmp_path}/x.db' AS x",
                "PRAGMA writable_schema=1", "SELECT 1; SELECT 2", ""):
        assert not db.execute(hero(data), sql)["ok"], sql
    assert db.execute(hero(data), "SELECT COUNT(*) FROM hero")["rows"] == [["3"]]


def test_runaway_query_times_out(data):
    endless = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT COUNT(*) FROM c"
    assert "timeout" in db.execute(hero(data), endless, timeout=0.3)["error"]
    assert evaluate.score(hero(data), endless, "SELECT 1", 0.3)["why"] == "timeout"


def test_schema_has_descriptions_and_values(data):
    schema = db.render_schema(hero(data))
    assert "height in cm" in schema and "Marvel Comics" in schema


@pytest.mark.parametrize("sql,correct", [
    ("SELECT name FROM hero WHERE publisher LIKE 'Marvel%' ORDER BY name DESC", True),
    ("SELECT name FROM hero WHERE publisher LIKE 'Marvel%' UNION ALL SELECT 'A'", True),  # sets, as in BIRD
    ("SELECT name FROM hero", False),
    ("SELECT name FROM hero WHERE id = 1", False),
    ("SELECT nope FROM hero", False),
    ("", False),
])
def test_score(data, sql, correct):
    gold = "SELECT name FROM hero WHERE publisher = 'Marvel Comics'"
    assert evaluate.score(hero(data), sql, gold)["correct"] is correct


def test_extract_sql():
    assert extract_sql("<think>```sql\nSELECT 0\n```</think>ok ```sql\nSELECT 1\n```") == "SELECT 1"
    assert extract_sql("select 2") == "select 2"
    assert extract_sql("I cannot") == ""


def test_lfs_pointer_is_rejected(data):
    hero(data).write_text("version https://git-lfs.github.com/spec/v1")
    with pytest.raises(ValueError, match="LFS"):
        db_file(load(data, "dev")[1], "alpha")


def test_execution_feedback_never_contains_gold():
    solved = {"sql": "SELECT 1", "trace": [{"ok": False, "empty": False}, {"ok": True, "empty": False}]}
    wrong = {"correct": False, "why": "wrong result"}
    text = feedback("execution", solved, wrong, "SELECT secret")
    assert "secret" not in text and "unknown" in text
    solved["trace"].pop(0)
    # A wrong but executable answer must not be revealed as wrong.
    assert feedback("execution", solved, wrong, "SELECT secret") is None
    assert "SELECT secret" in feedback("gold", solved, wrong, "SELECT secret")


def run(data, tmp_path, server, name, *extra):
    return main(["run", "--name", name, "--agent", "builtin", "--split", "dev", "--data", str(data),
                 "--runs", str(tmp_path / "runs"), "--base-url", server.url, "--model", "stub", *extra])


def test_builtin_repairs_learns_and_resumes(data, tmp_path, model_server):
    def reply(body):
        system, last = body["messages"][0]["content"], body["messages"][-1]["content"]
        if "maintain a playbook" in system:
            return {"content": '[{"op":"add","text":"The table is called hero."}]'}
        table = "hero" if "The table is called hero." in system or "no such table" in last else "heroes"
        return {"content": f"```sql\nSELECT COUNT(*) FROM {table}\n```"}

    model_server.reply = reply
    assert run(data, tmp_path, model_server, "a", "--learn", "execution") == 0
    records = read_records(tmp_path / "runs" / "a")
    assert len(records) == 6 and sum(r["correct"] for r in records) == 2
    # Per database: the first question needs a repair, later ones profit from the lesson.
    assert sorted(r["attempts"] for r in records) == [1, 1, 1, 1, 2, 2]
    predictions = json.loads((tmp_path / "runs/a/predict_dev.json").read_text())
    assert predictions["0"] == "SELECT COUNT(*) FROM hero\t----- bird -----\talpha"

    calls = len(model_server.seen)
    assert run(data, tmp_path, model_server, "a", "--learn", "execution") == 0
    assert len(model_server.seen) == calls  # nothing left to do
    with pytest.raises(SystemExit, match="other settings"):
        run(data, tmp_path, model_server, "a", "--learn", "gold")

    # Frozen transfer: knowledge is used from the first question and does not change.
    assert run(data, tmp_path, model_server, "b", "--learn", "off",
               "--memory-from", str(tmp_path / "runs/a")) == 0
    assert {r["attempts"] for r in read_records(tmp_path / "runs" / "b")} == {1}


def test_dead_server_stops_the_run_and_is_retried_on_resume(data, tmp_path, model_server, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr("birdevolve.cli.MAX_CONSECUTIVE_FAILURES", 2)
    model_server.reply = lambda body: None
    assert run(data, tmp_path, model_server, "c", "--workers", "1") == 1
    assert all(r["infra"] for r in read_records(tmp_path / "runs" / "c"))
    model_server.reply = lambda body: {"content": "```sql\nSELECT COUNT(*) FROM hero\n```"}
    assert run(data, tmp_path, model_server, "c", "--workers", "1") == 0
    records = read_records(tmp_path / "runs" / "c")
    assert len(records) == 6 and not any(r["infra"] for r in records)


def test_check_data(data, capsys):
    assert main(["check-data", "--split", "dev", "--data", str(data)]) == 0
    assert "0 gold queries fail" in capsys.readouterr().out
