"""BIRD execution accuracy (EX) and paired comparison of runs.

EX follows the official script: a prediction is correct when the *set* of its
rows equals the set of gold rows, with one time limit for both queries.
"""
from __future__ import annotations

import math
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from .db import connect


def score(db_path: str | Path, predicted: str, gold: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    try:
        with closing(connect(db_path, deadline)) as conn:
            expected = set(conn.execute(gold))
    except (sqlite3.Error, sqlite3.Warning) as exc:
        # Counts as wrong, as in the official script, but is worth knowing about.
        return {"correct": False, "why": f"gold query failed: {exc}"}
    if not (predicted or "").strip():
        return {"correct": False, "why": "no SQL"}
    try:
        with closing(connect(db_path, deadline)) as conn:
            seen = set()
            for row in conn.execute(predicted):
                # Equivalent to comparing full sets, without holding a runaway join in memory.
                if row not in expected:
                    return {"correct": False, "why": "wrong result"}
                seen.add(row)
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as exc:
        why = "timeout" if "interrupted" in str(exc) else f"error: {exc}"
        return {"correct": False, "why": why}
    ok = len(seen) == len(expected)
    return {"correct": ok, "why": "ok" if ok else "wrong result"}


MAX_TRIES = 3


def pending(record: dict) -> bool:
    """The agent or server failed on this question, and it will be tried again on resume.

    After MAX_TRIES jobs the failure stands and counts as a wrong answer.
    """
    return bool(record.get("infra")) and record.get("tries", 1) < MAX_TRIES


def _rate(rows: list[dict]) -> str:
    good = sum(r["correct"] for r in rows)
    return f"{good:5d}/{len(rows):<5d} {100 * good / len(rows):6.2f}%"


def summary(records: list[dict], total: int | None = None) -> str:
    if not records:
        return "no finished questions"
    lines = [f"EX overall        {_rate(records)}"]
    for field in ("difficulty", "db_id"):
        groups = defaultdict(list)
        for r in records:
            groups[r[field]].append(r)
        lines += [f"  {name:<27.27} {_rate(rows)}" for name, rows in sorted(groups.items())]
    whys = defaultdict(int)
    for r in records:
        if not r["correct"]:
            whys[r["why"].split(":")[0]] += 1
    lines.append("failures: " + (", ".join(f"{k}={v}" for k, v in sorted(whys.items())) or "none"))
    kinds = _categories(records)
    if kinds:
        lines.append("failure categories (assigned by rules, approximate):")
        lines += [f"  {name:<27} {n:5d}" for name, n in kinds.most_common()]
    judged = [r for r in records if r.get("schema_missing") is not None]
    for label, rows in (("schema selection complete", [r for r in judged if not r["schema_missing"]]),
                        ("schema selection has gaps", [r for r in judged if r["schema_missing"]])):
        if rows:
            lines.append(f"{label:<29} {_rate(rows)}")
    done = sum(not pending(r) for r in records)
    if total is not None and done < total:
        lines.append(f"INCOMPLETE: {done} of {total} questions done; not a benchmark score yet")
    return "\n".join(lines)


def _categories(records: list[dict]) -> Counter:
    return Counter(r["category"] for r in records if not r["correct"] and r.get("category"))


def compare(a: list[dict], b: list[dict]) -> str:
    """Paired comparison with an exact two-sided McNemar test."""
    left = {r["qid"]: r["correct"] for r in a}
    right = {r["qid"]: r["correct"] for r in b}
    shared = left.keys() & right.keys()
    if not shared:
        return "the runs share no questions"
    gained = sum(right[q] and not left[q] for q in shared)
    lost = sum(left[q] and not right[q] for q in shared)
    n = gained + lost
    tail = sum(math.comb(n, k) for k in range(min(gained, lost) + 1))
    p = min(1.0, 2 * tail / 2**n)
    acc = [100 * sum(d[q] for q in shared) / len(shared) for d in (left, right)]
    kinds = [_categories([r for r in run if r["qid"] in shared]) for run in (a, b)]
    table = "".join(f"\n  {name:<16} {kinds[0][name]:5d} {kinds[1][name]:5d} {kinds[1][name] - kinds[0][name]:+5d}"
                    for name in sorted(kinds[0] | kinds[1]))
    return (
        f"shared questions: {len(shared)}\n"
        f"A {acc[0]:.2f}%  B {acc[1]:.2f}%  difference {acc[1] - acc[0]:+.2f} points\n"
        f"B fixed {gained}, B broke {lost}, McNemar exact p = {p:.4f}"
        + (f"\nfailures by category   A     B  change{table}" if table else "")
    )
