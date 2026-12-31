"""Failure categories: the structure of the experience memory and of the reports.

Two labels exist and are kept apart:
- signal():   from the agent's own attempts only, so it is safe to show in every learning mode.
- diagnose(): compares with the gold query. It is stored with the result, and shown to the agent
              only when learning from gold.
Both are rules of thumb. While reflecting, the model may choose another category.
"""
from __future__ import annotations

import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .db import _authorize, connect, execute, tables

CATEGORIES = {
    "schema": "wrong or missing table or column",
    "join": "tables connected the wrong way, or rows duplicated by a join",
    "value_filter": "how values are stored (spelling, case, codes, dates, NULL), wrong conditions",
    "aggregation": "grouping, counting, DISTINCT, wrong aggregate function",
    "calculation": "ratios, casts, units, date arithmetic",
    "output": "wrong columns, column order, sorting, LIMIT or ties",
    "interpretation": "question or evidence misread",
    "syntax": "invalid SQLite",
    "timeout": "query too slow",
    "no_answer": "no query submitted",
}
UNCLEAR = "unclear"  # only used by the rules, never for a stored lesson
_AGGREGATES = {"count", "sum", "avg", "min", "max", "total", "group_concat"}


def overview() -> str:
    return "\n".join(f"- {name}: {text}" for name, text in CATEGORIES.items())


def from_error(error: str) -> str:
    text = error.lower()
    if "timeout" in text or "interrupted" in text:
        return "timeout"
    if any(s in text for s in ("no such column", "no such table", "ambiguous column")):
        return "schema"
    if "misuse of aggregate" in text:
        return "aggregation"
    if "no sql" in text:
        return "no_answer"
    return "syntax"


def signal(trace: list[dict]) -> str | None:
    """Category of the most recent failed or empty attempt."""
    for step in reversed(trace):
        if not step["ok"]:
            return from_error(step["result"])
        if step["empty"]:
            return "value_filter"
    return None if trace else "no_answer"


def touches(db_path: str | Path, sql: str, timeout: float) -> dict:
    """What a query touches, as reported by SQLite's own compiler instead of a SQL parser."""
    known = {t.lower() for t in tables(db_path)}
    columns, functions = set(), set()

    def watch(action, arg1, arg2, dbname, source):
        if action == sqlite3.SQLITE_READ and (arg1 or "").lower() in known:
            columns.add((arg1.lower(), (arg2 or "").lower()))
        elif action == sqlite3.SQLITE_FUNCTION and arg2:
            functions.add(arg2.lower())
        return _authorize(action, arg1, arg2, dbname, source)

    with closing(connect(db_path, time.monotonic() + timeout)) as conn:
        conn.set_authorizer(watch)
        body = sql.strip().rstrip(";")
        width = len(conn.execute(f"SELECT * FROM (\n{body}\n) LIMIT 0").description)
    return {"width": width, "columns": columns, "functions": functions}


def columns_read(db_path: str | Path, sql: str, timeout: float = 5.0) -> dict[str, list[str]] | None:
    """Tables and columns a query reads, or None when it does not compile."""
    try:
        read = touches(db_path, sql, timeout)["columns"] if sql.strip() else None
    except (sqlite3.Error, sqlite3.Warning, ValueError):
        return None
    if read is None:
        return None
    out: dict[str, list[str]] = {}
    for table, column in sorted(read):
        names = out.setdefault(table, [])
        if column not in ("", "rowid"):
            names.append(column)
    return out


def _integer_division(sql: str) -> bool:
    """Divides without any cast or decimal number, so SQLite may drop the fraction."""
    return "/" in sql and not re.search(r"\bcast\s*\(|\d\.\d", sql, re.I)


def _outer_join(sql: str) -> bool:
    return re.search(r"\b(left|right|full)\s+(outer\s+)?join\b", sql, re.I) is not None


def diagnose(db_path: str | Path, predicted: str, gold: str, why: str, timeout: float = 5.0) -> str:
    """Category of a wrong answer. The checks run from the clearest evidence to the weakest."""
    if why.startswith("gold query failed"):
        return UNCLEAR
    if why != "wrong result":
        return "no_answer" if why == "agent failure" else from_error(why)
    try:
        mine, reference = (touches(db_path, sql, timeout) for sql in (predicted, gold))
    except (sqlite3.Error, sqlite3.Warning, ValueError):
        return UNCLEAR
    if mine["width"] != reference["width"]:
        return "output"
    result = execute(db_path, predicted, timeout, max_rows=1)
    if result["ok"] and not result["rows"]:
        return "value_filter"
    if {t for t, _ in mine["columns"]} != {t for t, _ in reference["columns"]}:
        return "schema"
    if _integer_division(predicted) and not _integer_division(gold):
        return "calculation"
    if _outer_join(predicted) != _outer_join(gold):
        return "join"
    if mine["functions"] & _AGGREGATES != reference["functions"] & _AGGREGATES:
        return "aggregation"
    # COUNT(*) reads no named column, so unnamed reads say nothing about the choice of columns.
    if {c for c in mine["columns"] if c[1]} != {c for c in reference["columns"] if c[1]}:
        return "schema"
    if mine["functions"] != reference["functions"]:
        return "calculation"
    return UNCLEAR
