import json

import pytest

from birdevolve import ablation
from birdevolve.cli import main


def write(root, name, correct, **options):
    config = {"agent": "builtin", "learn": "off", "schema": "full", "memory_scope": "db",
              "no_evidence": False, "seed": 1, "model": "m", "questions": len(correct), **options}
    shard = root / name / "shards" / "x"
    shard.mkdir(parents=True)
    (root / name / "config.json").write_text(json.dumps(config))
    (shard / "results.jsonl").write_text("".join(
        json.dumps({"qid": str(i), "correct": bool(c), "infra": None, "tokens": 10, "seconds": 1}) + "\n"
        for i, c in enumerate(correct)))
    return str(root / name)


def test_effects_use_matched_runs_only(tmp_path, capsys):
    half = [1, 0] * 50
    better = [1, 0, 1, 1] * 25
    runs = [
        write(tmp_path, "a", half), write(tmp_path, "b", better, learn="execution"),
        write(tmp_path, "c", half, agent="hermes"), write(tmp_path, "d", better, agent="hermes", learn="execution"),
        # No partner with learn=off for this one, so it must not count for learning.
        write(tmp_path, "e", [0] * 100, learn="execution", schema="select"),
    ]
    assert main(["ablation", *runs]) == 0
    out = capsys.readouterr().out
    assert "| learn: off → execution | all | 2 | +25.00 |" in out
    assert "| learn: off → execution | hermes | 1 | +25.00 |" in out
    assert "| agent: builtin → hermes | all | 2 | +0.00 | +0.00 to +0.00 |  |" in out
    assert "| schema: full → select | all | 1 | -75.00 |" in out and "| worse |" in out
    assert out.index("learn=execution schema=full") < out.index("learn=off schema=full")
    assert (tmp_path / "ablation.csv").read_text().count("\n") == 6


def test_unfinished_runs_are_left_out_and_unequal_ones_refused(tmp_path, capsys):
    a = write(tmp_path, "a", [1, 0])
    b = write(tmp_path, "b", [1, 0], learn="gold", questions=5)
    assert main(["ablation", a, b, str(tmp_path / "missing")]) == 0
    out = capsys.readouterr().out
    assert "b: 2 of 5 questions done" in out and "missing: not started" in out and "1 runs" in out
    with pytest.raises(SystemExit, match="differ in model"):
        main(["ablation", a, write(tmp_path, "c", [1, 0], learn="gold", model="other")])
    with pytest.raises(SystemExit, match="same options and seed"):
        main(["ablation", a, write(tmp_path, "d", [1, 1])])


def test_interval_covers_zero_for_noise():
    def run(bits):
        return {"records": {str(i): {"correct": b} for i, b in enumerate(bits)}}
    mean, low, high = ablation.effect([(run([1, 0] * 50), run([0, 1] * 50))])
    assert mean == 0 and low < 0 < high
