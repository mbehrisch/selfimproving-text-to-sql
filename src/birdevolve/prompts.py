"""Prompt text shared by both agents, so they differ in machinery and not in wording."""
from __future__ import annotations

from .failures import overview

RULES = """You translate questions into SQLite queries.
- Return exactly the columns the question asks for, in the order asked, and nothing else.
- Follow the evidence literally when it defines a formula, a value or a column.
- Use the real table and column names from the schema; quote names with spaces or symbols.
- Check how values are stored (case, dates, codes) before filtering on them.
- Cast to REAL before dividing integers when a ratio or percentage is wanted.
- The final answer is one read-only SELECT statement."""


def task(question: str, evidence: str, schema: str) -> str:
    parts = [f"Database schema:\n{schema}"] if schema else []
    if evidence:
        parts.append(f"Evidence: {evidence}")
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


def render_trace(trace: list[dict]) -> str:
    if not trace:
        return "(no query was run)"
    return "\n\n".join(
        f"Attempt {i}:\n{step['sql']}\nResult:\n{step['result'][:1500]}"
        for i, step in enumerate(trace[-8:], max(1, len(trace) - 7))
    )


def experience(db_id: str, question: str, evidence: str, final_sql: str,
               trace: list[dict], feedback: str) -> str:
    return (
        f"Database: {db_id}\nQuestion: {question}\nEvidence: {evidence or '(none)'}\n\n"
        f"What was tried:\n{render_trace(trace)}\n\nSubmitted SQL:\n{final_sql or '(none)'}\n\n"
        f"Feedback: {feedback}"
    )


LESSON_RULES = f"""Decide which failure category fits, then look for the cause of the failure and keep only what will help with OTHER questions:
facts about how this database stores its data, schema traps, SQLite pitfalls, or a mistake to avoid.
- Name the database when a lesson holds only for that database.
- Do not store the question, its answer, or a complete query that answers it.
- Do not claim more than the evidence shows. If nothing general can be learned, change nothing.
- Improve or remove an existing note instead of adding a near-duplicate.

Failure categories:
{overview()}"""
