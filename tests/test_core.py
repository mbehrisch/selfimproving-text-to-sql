import json

import pytest

from birdevolve import db, evaluate, failures, linking
from birdevolve.builtin_agent import MAX_PER_CATEGORY, Playbook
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
    solved = {"sql": "SELECT 1", "trace": [{"ok": False, "empty": False, "result": "ERROR: no such column: x"}, {"ok": True, "empty": False}]}
    wrong = {"correct": False, "why": "wrong result", "category": "aggregation"}
    text = feedback("execution", solved, wrong, "SELECT secret")
    assert "secret" not in text and "unknown" in text
    # The category derived from gold must not leak either.
    assert "schema" in text and "aggregation" not in text
    solved["trace"].pop(0)
    # A wrong but executable answer must not be revealed as wrong.
    assert feedback("execution", solved, wrong, "SELECT secret") is None
    assert "SELECT secret" in feedback("gold", solved, wrong, "SELECT secret")


@pytest.mark.parametrize("sql,category", [
    ("SELECT name, id FROM hero WHERE height > 175", "output"),
    ("SELECT name FROM hero WHERE publisher = 'Marvel'", "value_filter"),
    ("SELECT name FROM hero WHERE id > 1", "schema"),
    ("SELECT MAX(name) FROM hero WHERE height > 175", "aggregation"),
    ("SELECT UPPER(name) || '!' FROM hero WHERE height > 175 -- note", "calculation"),
    ("SELECT name FROM hero WHERE height > 190", "unclear"),
    ("SELECT nme FROM hero", "schema"),
    ("SELEC name FROM hero", "syntax"),
    ("", "no_answer"),
])
def test_diagnose(data, sql, category):
    gold = "SELECT name FROM hero WHERE height > 175;"
    verdict = evaluate.score(hero(data), sql, gold)
    assert failures.diagnose(hero(data), sql, gold, verdict["why"]) == category


def test_diagnose_division_and_join(data):
    gold = "SELECT CAST(SUM(height > 175) AS REAL) / COUNT(*) FROM hero"
    assert failures.diagnose(hero(data), "SELECT COUNT(CASE WHEN height > 175 THEN 1 END) / COUNT(*) FROM hero",
                             gold, "wrong result") == "calculation"
    assert failures.diagnose(hero(data), "SELECT a.name FROM hero a LEFT JOIN hero b ON a.id = b.id + 1",
                             "SELECT a.name FROM hero a JOIN hero b ON a.id = b.id + 1", "wrong result") == "join"


def test_playbook_is_filed_by_category(tmp_path):
    book = Playbook(tmp_path / "p.json")
    book.apply([{"op": "add", "category": "join", "text": f"j{i}"} for i in range(MAX_PER_CATEGORY + 2)])
    book.apply([{"op": "add", "category": "schema", "text": "s"}, {"op": "add", "category": "nope", "text": "x"},
                {"op": "add", "text": "y"}, {"op": "replace", "id": 1, "text": "better"}, {"op": "remove", "id": 2}])
    book = Playbook(tmp_path / "p.json")
    assert len(book.lessons) == MAX_PER_CATEGORY
    assert book.lessons[1] == {"category": "join", "text": "better"}
    assert book.render().startswith("## schema\n[7] s\n## join\n[1] better")
    assert book.render("schema") == "## schema\n[7] s"


def run(data, tmp_path, server, name, *extra):
    return main(["run", "--name", name, "--agent", "builtin", "--split", "dev", "--data", str(data),
                 "--runs", str(tmp_path / "runs"), "--base-url", server.url, "--model", "stub", *extra])


def test_builtin_repairs_learns_and_resumes(data, tmp_path, model_server):
    def reply(body):
        system, last = body["messages"][0]["content"], body["messages"][-1]["content"]
        if "maintain a playbook" in system:
            return {"content": '[{"op":"add","category":"schema","text":"The table is called hero."}]'}
        table = "hero" if "The table is called hero." in system or "no such table" in last else "heroes"
        return {"content": f"```sql\nSELECT COUNT(*) FROM {table}\n```"}

    model_server.reply = reply
    assert run(data, tmp_path, model_server, "a", "--learn", "execution") == 0
    records = read_records(tmp_path / "runs" / "a")
    assert len(records) == 6 and sum(r["correct"] for r in records) == 2
    assert {r["category"] for r in records if not r["correct"]} <= {*failures.CATEGORIES, "unclear"}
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


def test_schema_selection_keeps_everything_visible(data):
    columns = linking.column_names(hero(data))
    chosen = linking.parse('Sure: {"HERO": ["Name", "invented"], "nope": ["x"]}', columns)
    assert chosen == {"hero": ["name"]}
    text = linking.render(hero(data), chosen)
    assert "'A'" in text and "Marvel" not in text and '"publisher"' in text
    assert linking.render(hero(data), {}).endswith('"hero"("id", "name", "height", "publisher")')
    needed = failures.touches(hero(data), "SELECT name FROM hero WHERE height > 1", 5)["columns"]
    assert linking.missing(chosen, needed) == ["hero.height"]
    assert linking.parse("I cannot", columns) == {}


@pytest.mark.parametrize("learn", ["execution", "gold"])
def test_select_step(data, tmp_path, model_server, learn):
    """The solver sees the selection, a schema error brings the full schema back, and what was
    left out reaches the learner only in gold mode."""
    seen = {"solve": [], "repair": [], "reflect": []}

    def reply(body):
        system, last = body["messages"][0]["content"], body["messages"][-1]["content"]
        if "You prepare the work" in system:
            return {"content": '{"hero": ["name"]}'}
        if "maintain a playbook" in system:
            seen["reflect"].append(last)
            return {"content": "[]"}
        first = len(body["messages"]) == 2
        seen["solve" if first else "repair"].append(last)
        return {"content": f"```sql\nSELECT {'wrong' if first else 'height'} FROM hero\n```"}

    model_server.reply = reply
    assert run(data, tmp_path, model_server, "s", "--schema", "select", "--learn", learn, "--db", "alpha") == 0
    assert all("look relevant" in t and "height in cm" not in t for t in seen["solve"])
    assert all("Full database schema" in t and "height in cm" in t for t in seen["repair"])
    records = {r["qid"]: r for r in read_records(tmp_path / "runs" / "s")}
    assert records["0"]["schema_missing"] == [] and records["1"]["schema_missing"] == ["hero.height"]
    assert records["1"]["schema_chosen"] == {"hero": ["id", "name"]}
    assert any("left out: hero.height" in t for t in seen["reflect"]) == (learn == "gold")
    assert "schema selection has gaps" in (tmp_path / "runs/s/report.txt").read_text()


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


def test_limit_picks_the_same_questions_for_every_seed(data, tmp_path, model_server):
    model_server.reply = lambda body: {"content": "```sql\nSELECT 1\n```"}
    picked = []
    for seed in ("1", "2"):
        run(data, tmp_path, model_server, f"l{seed}", "--learn", "off", "--limit", "3", "--seed", seed)
        picked.append({r["qid"] for r in read_records(tmp_path / "runs" / f"l{seed}")})
    assert len(picked[0]) == 3 and picked[0] == picked[1]


def test_check_data(data, capsys):
    assert main(["check-data", "--split", "dev", "--data", str(data)]) == 0
    assert "0 gold queries fail" in capsys.readouterr().out
