"""Read-only SQLite access with a hard time limit, and schema rendering."""
from __future__ import annotations

import csv
import sqlite3
import time
from contextlib import closing
from pathlib import Path

_ALLOWED = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
_READ_PRAGMAS = {"table_info", "table_xinfo", "foreign_key_list", "index_list", "index_info"}


def _authorize(action, arg1, arg2, dbname, source):
    if action in _ALLOWED:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() in _READ_PRAGMAS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def connect(db_path: str | Path, deadline: float | None = None) -> sqlite3.Connection:
    """Open read-only. Statements are interrupted once time.monotonic() passes deadline."""
    conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    conn.set_authorizer(_authorize)
    if deadline is not None:
        conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    return conn


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _cell(value, limit: int = 120) -> str:
    text = "NULL" if value is None else str(value)
    return text if len(text) <= limit else text[:limit] + "..."


def execute(db_path: str | Path, sql: str, timeout: float = 30.0, max_rows: int = 20) -> dict:
    """Run SQL for an agent. Never raises on bad SQL: the error is part of the result."""
    try:
        with closing(connect(db_path, time.monotonic() + timeout)) as conn:
            conn.text_factory = lambda b: b.decode("utf-8", "replace")
            cur = conn.execute(sql)
            if cur.description is None:
                return {"ok": False, "error": "The statement returned no result set; submit one SELECT."}
            rows = cur.fetchmany(max_rows + 1)
            return {
                "ok": True,
                "columns": [d[0] for d in cur.description],
                "rows": [[_cell(v) for v in row] for row in rows[:max_rows]],
                "truncated": len(rows) > max_rows,
            }
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc):
            return {"ok": False, "error": f"timeout after {timeout:g}s"}
        return {"ok": False, "error": str(exc)}
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as exc:
        return {"ok": False, "error": str(exc)}


def format_result(result: dict) -> str:
    if not result["ok"]:
        return f"ERROR: {result['error']}"
    if not result["rows"]:
        return f"Columns: {result['columns']}\n(0 rows)"
    lines = [" | ".join(result["columns"])] + [" | ".join(r) for r in result["rows"]]
    if result["truncated"]:
        lines.append("... (more rows)")
    return "\n".join(lines)


def tables(db_path: str | Path) -> list[str]:
    with closing(connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
        return [r[0] for r in rows]


def _descriptions(db_path: Path, table: str) -> dict[str, str]:
    """BIRD ships database_description/<table>.csv next to every database."""
    folder = db_path.parent / "database_description"
    match = next(
        (p for p in folder.glob("*.csv") if p.stem.strip().lower() == table.lower()), None
    )
    if match is None:
        return {}
    raw = match.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", "replace")
    out = {}
    for row in csv.DictReader(text.splitlines()):
        name = (row.get("original_column_name") or "").strip()
        parts = [
            " ".join((row.get(key) or "").split())
            for key in ("column_name", "column_description", "value_description")
        ]
        parts = [p for i, p in enumerate(parts) if p and p.lower() != name.lower() and p not in parts[:i]]
        if name and parts:
            out[name.lower()] = "; ".join(parts)[:400]
    return out


def describe_table(db_path: str | Path, table: str, samples: int = 3, only: set[str] | None = None) -> str:
    """With `only`, the remaining columns are listed by name without details."""
    db_path = Path(db_path)
    with closing(connect(db_path, time.monotonic() + 30)) as conn:
        conn.text_factory = lambda b: b.decode("utf-8", "replace")
        columns = conn.execute(f"PRAGMA table_info({quote(table)})").fetchall()
        if not columns:
            return f"No such table: {table}"
        keys = conn.execute(f"PRAGMA foreign_key_list({quote(table)})").fetchall()
        notes = _descriptions(db_path, table)
        lines = [f"TABLE {quote(table)}"]
        for _, name, ctype, _, _, pk in columns:
            if only is not None and name not in only:
                continue
            line = f"  {quote(name)} {ctype}{' PRIMARY KEY' if pk else ''}"
            if note := notes.get(name.strip().lower()):
                line += f" -- {note}"
            if samples:
                # Bounded scan: enough to show the value format without reading a huge table.
                rows = conn.execute(
                    f"SELECT DISTINCT v FROM (SELECT {quote(name)} AS v FROM {quote(table)} LIMIT 500) "
                    f"WHERE v IS NOT NULL LIMIT {int(samples)}"
                ).fetchall()
                if rows:
                    line += " | e.g. " + ", ".join(repr(_cell(r[0], 40)) for r in rows)
            lines.append(line)
        others = [quote(c[1]) for c in columns if only is not None and c[1] not in only]
        if others:
            lines.append("  other columns: " + ", ".join(others))
        for fk in keys:
            target = f"{quote(fk[2])}({quote(fk[4])})" if fk[4] else quote(fk[2])
            lines.append(f"  FOREIGN KEY {quote(fk[3])} -> {target}")
        return "\n".join(lines)


def render_schema(db_path: str | Path, samples: int = 3) -> str:
    return "\n\n".join(describe_table(db_path, t, samples) for t in tables(db_path))
