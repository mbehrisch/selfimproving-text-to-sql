import csv
import json

import pytest

from birdevolve import matrix, showcase
from birdevolve.cli import main, read_records


def runs_of(before, after):
    """before/after: {database: list of outcomes}, an outcome being None (correct) or a failure mode."""
    def run(outcomes):
        return {"seed": 1, "records": {f"{db}{i}": {
            "db_id": db, "correct": o is None, "category": o, "position": i, "shard_size": len(some), "trace": []}
            for db, some in outcomes.items() for i, o in enumerate(some)}}
    return [(run(before), run(after))]


def test_a_mode_must_improve_across_databases():
    dbs = [f"d{i:02}" for i in range(11)]
    before = {db: ["schema"] * 4 + ["output"] * 4 + [None] * 12 for db in dbs}
    # schema falls a little everywhere; output falls a lot, but in one database only.
    after = {db: ["schema"] * (1 + i % 2) + [None] * (3 - i % 2) + ["output"] * 4 + [None] * 12
             for i, db in enumerate(dbs)}
    after["d00"] = after["d00"][:4] + [None] * 16
    rows = matrix.failure_matrix(runs_of(before, after))["rows"]
    assert rows["schema"]["verdict"] == "improves" and rows["schema"]["fewer"] == 11
    assert rows["schema"]["base"]["d00"] == 20 and rows["schema"]["new"]["d00"] == 5
    assert rows["output"]["mean"] < 0 and rows["output"]["verdict"] == "not shown"
    assert rows["join"]["verdict"] == "too few"
    flow = matrix.flow(runs_of(before, after))
    assert flow["output", "correct"] == 4 and flow["schema", "schema"] == 16


def test_statistics():
    assert matrix.sign_flip([-1.0] * 11) == pytest.approx(2 / 2**11)
    assert matrix.sign_flip([1, -1]) == 1 and matrix.sign_flip([]) == 1
    assert matrix.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_curve_grows_when_later_questions_improve():
    dbs = [f"d{i:02}" for i in range(10)]
    curve = matrix.curve(runs_of({db: ["schema"] * 10 for db in dbs}, {db: ["schema"] * 5 + [None] * 5 for db in dbs}))
    assert [p["new"] for p in curve["points"]] == [0, 0, 50, 100, 100]
    assert curve["growth"] == 100 and curve["p"] < 0.01
    assert showcase._curve(curve).count("<polyline") == 2


def test_retrieval_and_classification():
    record = {"db_id": "d", "columns_needed": {"a": ["x", "y"], "b": []}, "columns_used": {"a": ["x", "z"]}}
    m = matrix.retrieval([{"records": {"1": record}}], "columns_used")
    assert m["columns"] == {"precision": 50, "recall": 50, "f1": 50}
    assert m["tables"]["precision"] == 100 and m["tables"]["recall"] == 50
    assert matrix.retrieval([{"records": {"1": record}}], "columns_picked") is None
    # schema is ten times as common as join, so its mistakes weigh ten times as much.
    c = matrix.classification([("schema", "schema"), ("schema", "join"), ("join", "join")],
                              {"schema": 10, "join": 1})
    assert c["by_mode"]["schema"]["precision"] == 50
    assert c["by_mode"]["join"]["recall"] == pytest.approx(100 / 11)


def test_report_and_labels_from_real_runs(data, tmp_path, model_server, capsys):
    def reply(body):
        system = body["messages"][0]["content"]
        if "You prepare the work" in system:
            return {"content": '{"hero": ["name", "height"]}'}
        if "maintain a playbook" in system:
            return {"content": '[{"op":"add","category":"output","text":"<b>One</b> column."}]'}
        return {"content": f"```sql\nSELECT {'name' if 'column.' in system else 'name, id'} FROM hero\n```"}

    model_server.reply = reply
    runs = tmp_path / "runs"
    for name, learn in (("off", "off"), ("gold", "gold")):
        assert main(["run", "--name", name, "--agent", "builtin", "--split", "dev", "--data", str(data),
                     "--runs", str(runs), "--base-url", model_server.url, "--model", "stub", "--learn", learn,
                     "--schema", "select"]) == 0
    record = read_records(runs / "gold")[0]
    assert record["columns_picked"] == {"hero": ["name", "height"]} and record["columns_needed"] == {"hero": []}
    assert record["shard_size"] == 3
    labels = tmp_path / "labels.csv"
    assert main(["label-sample", str(runs / "gold"), "--data", str(data), "--out", str(labels)]) == 0
    with pytest.raises(SystemExit, match="not overwritten"):
        main(["label-sample", str(runs / "gold"), "--data", str(data), "--out", str(labels)])
    rows = list(csv.DictReader(labels.open()))
    assert rows and "category" not in rows[0]
    for row in rows:
        row["label"] = "output"
    with labels.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    out = tmp_path / "m.html"
    capsys.readouterr()
    assert main(["matrix", "--base", str(runs / "off"), "--new", str(runs / "gold"), "--labels", str(labels),
                 "--out", str(out), "--title", "A <test>"]) == 0
    text, page = capsys.readouterr().out, out.read_text()
    assert "any failure" in text and "not a leaderboard score" in text and "Only 2 databases" in text
    for part in ("A &lt;test&gt;", "Which failures", "right tables", "failure labels", "schema selection"):
        assert part in page, part
