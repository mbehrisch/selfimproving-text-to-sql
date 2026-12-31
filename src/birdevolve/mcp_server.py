"""Database tools for Hermes, served over MCP stdio.

The agent gets these tools instead of a shell. It can therefore not read the
benchmark files, and with them the gold queries, from disk.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .db import describe_table, execute, format_result, tables

server = FastMCP("bird")


def _task() -> dict:
    return json.loads(Path(os.environ["BIRD_TASK"]).read_text("utf-8"))


def _log(task: dict, **event) -> None:
    with open(task["log"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


@server.tool()
def list_tables() -> str:
    """List the tables of the current database."""
    return "\n".join(tables(_task()["db"]))


@server.tool()
def describe(table: str) -> str:
    """Show columns, meanings, example values and foreign keys of one table."""
    return describe_table(_task()["db"], table)


def _run(kind: str, sql: str) -> str:
    task = _task()
    result = execute(task["db"], sql, task["sql_timeout"])
    text = format_result(result)
    _log(task, kind=kind, sql=sql, ok=result["ok"], result=text,
         empty=result["ok"] and not result["rows"])
    return text


@server.tool()
def run_sql(sql: str) -> str:
    """Run a read-only SQLite query and return up to 20 rows or the error."""
    return _run("run", sql)


@server.tool()
def submit_sql(sql: str) -> str:
    """Submit the final query. If it fails, fix it and submit again; the last submission counts."""
    text = _run("submit", sql)
    return text if text.startswith("ERROR") else f"Submitted.\n{text}"


if __name__ == "__main__":
    server.run()
