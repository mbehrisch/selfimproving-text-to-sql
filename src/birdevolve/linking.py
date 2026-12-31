"""Schema selection: a separate model call picks the tables and columns a question needs.

The selection sets the focus and hides nothing. Chosen columns are shown with meaning and example
values, all others by name only. A wrong choice therefore costs detail, not the answer.
The idea comes from the "senior agent" of CROW-SQL.
"""
from __future__ import annotations

import json
import re
from contextlib import closing
from pathlib import Path

from . import prompts
from .db import connect, describe_table, quote, render_schema, tables
from .llm import LLM

INSTRUCTIONS = """You prepare the work of a colleague who writes SQLite queries.
Pick every table and column that the query may need: for output, filters, joins, grouping and sorting.
- Include the key columns that connect the chosen tables, and tables needed only to connect others.
- When several columns could match the question, include all of them.
- When in doubt, include it. A missing column does more harm than a superfluous one.
- Use the exact names from the schema. Do not write the query.
Reply with only a JSON object: {"table name": ["column name", "..."]}"""


def column_names(db_path: str | Path) -> dict[str, list[str]]:
    with closing(connect(db_path)) as conn:
        return {t: [r[1] for r in conn.execute(f"PRAGMA table_info({quote(t)})")] for t in tables(db_path)}


def _keys(db_path: str | Path) -> set[tuple[str, str]]:
    """Primary keys and both ends of declared foreign keys, in lower case."""
    keys = set()
    with closing(connect(db_path)) as conn:
        for table in tables(db_path):
            keys |= {(table.lower(), r[1].lower())
                     for r in conn.execute(f"PRAGMA table_info({quote(table)})") if r[5]}
            for fk in conn.execute(f"PRAGMA foreign_key_list({quote(table)})"):
                keys.add((table.lower(), fk[3].lower()))
                if fk[4]:
                    keys.add((fk[2].lower(), fk[4].lower()))
    return keys


def parse(reply: str, columns: dict[str, list[str]]) -> dict[str, list[str]]:
    """Keep what exists in the database. Empty when the reply is unusable."""
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        raw = json.loads(match.group(0)) if match else {}
    except ValueError:
        return {}
    wanted = {str(t).strip().lower(): {str(c).strip().lower() for c in cols}
              for t, cols in raw.items() if isinstance(cols, list)}
    return {t: [c for c in names if c.lower() in wanted[t.lower()]]
            for t, names in columns.items() if t.lower() in wanted}


def render(db_path: str | Path, chosen: dict[str, list[str]], samples: int = 3) -> str:
    columns = column_names(db_path)
    parts = ["Tables and columns that look relevant:"]
    parts += [describe_table(db_path, t, samples, only=set(cols)) for t, cols in chosen.items()]
    rest = [f"{quote(t)}({', '.join(map(quote, names))})" for t, names in columns.items() if t not in chosen]
    if rest:
        parts.append("Other tables, names only. Use them if the ones above are not enough:\n" + "\n".join(rest))
    return "\n\n".join(parts)


def select(llm: LLM, question: str, evidence: str, db_path: str | Path, lessons: str = "") -> dict:
    """Returns the schema text for the solver, the model's picks, the picks plus keys, and the tokens spent."""
    system = INSTRUCTIONS + (f"\n\nLessons from earlier questions:\n{lessons}" if lessons else "")
    full = render_schema(db_path)
    reply, usage = llm.chat([
        {"role": "system", "content": system},
        {"role": "user", "content": prompts.task(question, evidence, full)}])
    columns = column_names(db_path)
    chosen = parse(reply, columns)
    tokens = usage.get("total_tokens") or 0
    if not chosen:
        return {"text": full, "chosen": None, "picked": None, "tokens": tokens}
    keys, picked = _keys(db_path), chosen
    chosen = {t: [c for c in columns[t] if c in cols or (t.lower(), c.lower()) in keys]
              for t, cols in chosen.items()}
    return {"text": render(db_path, chosen), "chosen": chosen, "picked": picked, "tokens": tokens}


def missing(chosen: dict[str, list[str]], needed: set[tuple[str, str]]) -> list[str]:
    """What the gold query reads and the selection left out. For analysis, and for gold feedback."""
    have = {t.lower(): {c.lower() for c in cols} for t, cols in chosen.items()}
    out = {t for t, _ in needed if t not in have}
    out |= {f"{t}.{c}" for t, c in needed if t in have and c not in ("", "rowid") and c not in have[t]}
    return sorted(out)
