import json

import pytest

from birdevolve import cli, matrix
from birdevolve.cli import main, read_records


def run(data, tmp_path, server, name, *extra):
    return main(["run", "--name", name, "--agent", "builtin", "--split", "dev", "--data", str(data),
                 "--runs", str(tmp_path / "runs"), "--base-url", server.url, "--model", "stub", *extra])


def counting_reply(body):
    """Answers wrongly until the playbook holds four lessons; every reflection adds one."""
    system, last = body["messages"][0]["content"], body["messages"][-1]["content"]
    if "maintain a playbook" in system:
        number = last.split("Current playbook:")[1].split("Database:")[0].count("lesson")
        return {"content": json.dumps([{"op": "add", "category": "schema", "text": f"lesson {number}"}])}
    good = system.count("lesson ") >= 4
    return {"content": f"```sql\nSELECT COUNT(*) FROM hero{'' if good else ' WHERE 0'}\n```"}


LEARN = ["--learn", "gold", "--memory-scope", "global", "--seed", "1", "--save-at", "0", "2", "4"]


def lessons(root, number):
    path = root / "shards" / "global" / "checkpoints" / str(number) / "playbook.json"
    return len(json.loads(path.read_text())) if path.exists() else 0


def test_checkpoints_are_saved_tested_and_reported(data, tmp_path, model_server, capsys):
    model_server.reply = counting_reply
    runs = tmp_path / "runs"
    assert run(data, tmp_path, model_server, "learn", *LEARN) == 0
    assert [lessons(runs / "learn", n) for n in (0, 2, 4)] == [0, 2, 4]

    for number in (0, 2, 4):
        # One global memory serves both databases, each in its own shard and so in parallel.
        assert run(data, tmp_path, model_server, f"t{number}", "--learn", "off", "--seed", "1",
                   "--memory-from", str(runs / "learn"), "--checkpoint", str(number)) == 0
        assert {p.name for p in (runs / f"t{number}" / "shards").iterdir()} == {"alpha", "beta"}
    right = [sum(r["correct"] for r in read_records(runs / f"t{n}")) for n in (0, 2, 4)]
    assert right[0] == right[1] < right[2]

    out = tmp_path / "g.html"
    capsys.readouterr()
    assert main(["growth", *(str(runs / f"t{n}") for n in (0, 2, 4)), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "NOT UNSEEN" in text  # this test learns and tests on the same databases
    assert "without experience" in text and "Only 1 seed(s)" in text and "<svg" in out.read_text()

    with pytest.raises(SystemExit, match="no learned state"):
        run(data, tmp_path, model_server, "t9", "--learn", "off", "--memory-from", str(runs / "learn"),
            "--checkpoint", "9")
    with pytest.raises(SystemExit, match="memory-scope global"):
        run(data, tmp_path, model_server, "x", "--save-at", "2")
    with pytest.raises(SystemExit, match="more than the 6"):
        run(data, tmp_path, model_server, "x", "--memory-scope", "global", "--save-at", "7")


def test_checkpoint_survives_a_kill_before_it_is_saved(data, tmp_path, model_server, monkeypatch):
    model_server.reply = counting_reply
    original, calls = cli.save_checkpoints, []

    def killed(cls, save_at, shard, answered):
        calls.append(answered)
        if answered == 2:
            raise RuntimeError("killed")
        original(cls, save_at, shard, answered)

    monkeypatch.setattr(cli, "save_checkpoints", killed)
    assert run(data, tmp_path, model_server, "k", *LEARN) == 1
    monkeypatch.setattr(cli, "save_checkpoints", original)
    assert run(data, tmp_path, model_server, "k", *LEARN) == 0
    assert [lessons(tmp_path / "runs" / "k", n) for n in (0, 2, 4)] == [0, 2, 4]


def test_a_failure_stands_after_three_jobs(data, tmp_path, model_server, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    model_server.reply = lambda body: None
    report = tmp_path / "runs" / "f" / "report.txt"
    for job in range(3):
        assert run(data, tmp_path, model_server, "f", "--learn", "off", "--db", "alpha") == 0
        assert ("INCOMPLETE" in report.read_text()) == (job < 2)
    calls = len(model_server.seen)
    run(data, tmp_path, model_server, "f", "--learn", "off", "--db", "alpha")
    assert len(model_server.seen) == calls


def test_growth_finds_a_trend_and_leaves_out_incomplete_seeds():
    def tested(seed, checkpoint, wrong):
        return {"seed": seed, "config": {"checkpoint": checkpoint}, "records": {
            f"{db}-{i}": {"db_id": db, "correct": i >= wrong, "category": None if i >= wrong else "schema"}
            for db in (f"d{n:02}" for n in range(11)) for i in range(10)}}
    grid = [tested(s, c, w) for s in (1, 2) for c, w in ((0, 5), (100, 4), (250, 3), (500, 2))]
    g = matrix.growth([*grid, tested(3, 0, 5)])
    assert g["accuracy"] == [50, 60, 70, 80] and g["seeds"] == 2 and "seed 3" in g["left_out"][0]
    assert g["trend"]["slope"] == pytest.approx(10) and g["trend"]["p"] < 0.01
    assert g["modes"]["schema"]["verdict"] == "improves"
