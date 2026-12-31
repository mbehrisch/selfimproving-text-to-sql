"""Locate and load BIRD splits.

The archives unpack to different, versioned folder names, so files are found by
name below the data root rather than by a fixed path.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SPLITS = {
    "dev": ("dev.json", "dev_databases"),
    "train": ("train.json", "train_databases"),
    # BIRD's own selection of 6,601 training questions with checked gold queries.
    "train-filtered": ("train_filtered.jsonl", "train_databases"),
    # Mini-Dev questions run against the ordinary dev databases.
    "minidev": ("mini_dev_sqlite.jsonl", "dev_databases"),
}


@dataclass(frozen=True)
class Question:
    qid: str
    db_id: str
    question: str
    evidence: str
    gold: str
    difficulty: str


def _find(root: Path, name: str, directory: bool) -> Path:
    hits = [
        p for p in root.rglob(name)
        if p.is_dir() == directory and "__MACOSX" not in p.parts
    ]
    if not hits:
        raise FileNotFoundError(f"{name} not found below {root}; run slurm/download_data.sh first")
    return min(hits, key=lambda p: (len(p.parts), str(p)))


def load(root: str | Path, split: str) -> tuple[list[Question], Path]:
    root = Path(root)
    json_name, db_name = SPLITS[split]
    # Prefer the split's own folder, so dev and minidev copies are not mixed up.
    base = root / split if (root / split).is_dir() else root
    source = _find(base, json_name, False)
    try:
        db_root = _find(base, db_name, True)
    except FileNotFoundError:
        db_root = _find(root, db_name, True)
    text = source.read_text(encoding="utf-8")
    # Split on newlines only: splitlines() would also break inside strings at U+2028.
    rows = ([json.loads(line) for line in text.split("\n") if line.strip()]
            if source.suffix == ".jsonl" else json.loads(text))
    questions = []
    for i, row in enumerate(rows):
        questions.append(Question(
            qid=str(row.get("question_id", i)),
            db_id=row["db_id"],
            question=row["question"],
            evidence=row.get("evidence") or "",
            gold=row["SQL"],
            difficulty=row.get("difficulty") or "unknown",
        ))
    if len({q.qid for q in questions}) != len(questions):
        raise ValueError(f"duplicate question_id in {source}")
    return questions, db_root


def db_file(db_root: Path, db_id: str) -> Path:
    path = db_root / db_id / f"{db_id}.sqlite"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as handle:
        if handle.read(15) != b"SQLite format 3":
            raise ValueError(f"{path} is not a SQLite file (a Git LFS pointer?)")
    return path
