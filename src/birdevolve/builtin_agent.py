"""Self-contained agent: generate, execute, repair, and keep a playbook of lessons."""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import prompts
from .failures import CATEGORIES, signal
from .db import execute, format_result, render_schema
from .llm import LLM, extract_sql

MAX_PER_CATEGORY = 6


class Playbook:
    """Numbered lessons filed by failure category; the model edits them with add/replace/remove."""

    def __init__(self, path: Path):
        self.path = path
        self.lessons: dict[int, dict] = {}  # id -> {"category", "text"}
        if path.exists():
            self.lessons = {int(k): v for k, v in json.loads(path.read_text("utf-8")).items()}

    def render(self, only: str | None = None) -> str:
        parts = []
        for name in [only] if only else CATEGORIES:
            lines = [f"[{k}] {v['text']}" for k, v in self.lessons.items() if v["category"] == name]
            if lines:
                parts.append(f"## {name}\n" + "\n".join(lines))
        return "\n".join(parts)

    def _full(self, category: str) -> bool:
        return sum(v["category"] == category for v in self.lessons.values()) >= MAX_PER_CATEGORY

    def apply(self, ops: list) -> list[str]:
        done = []
        for op in ops if isinstance(ops, list) else []:
            if not isinstance(op, dict):
                continue
            kind, text = op.get("op"), " ".join(str(op.get("text") or "").split())[:500]
            try:
                key = int(op.get("id"))
            except (TypeError, ValueError):
                key = None
            old = self.lessons.get(key)
            category = op.get("category") or (old or {}).get("category")
            if kind == "remove" and old:
                category, text = old["category"], self.lessons.pop(key)["text"]
            elif not text or category not in CATEGORIES:
                continue
            elif kind == "add" and all(text != v["text"] for v in self.lessons.values()):
                if self._full(category):
                    continue  # the model must replace or remove first
                key = max(self.lessons, default=0) + 1
                self.lessons[key] = {"category": category, "text": text}
            elif kind == "replace" and old:
                if category != old["category"] and self._full(category):
                    continue
                self.lessons[key] = {"category": category, "text": text}
            else:
                continue
            done.append(f"{kind} [{key}] {category}: {text}")
        if done:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.lessons, indent=1, ensure_ascii=False), "utf-8")
            tmp.replace(self.path)
        return done


def parse_ops(text: str) -> list:
    match = re.search(r"\[.*\]", text, re.S)
    try:
        return json.loads(match.group(0)) if match else []
    except ValueError:
        return []


class BuiltinAgent:
    state = ("playbook.json",)

    def __init__(self, shard: Path, llm: LLM, attempts: int, sql_timeout: float, use_memory: bool):
        self.llm, self.attempts, self.sql_timeout = llm, attempts, sql_timeout
        self.use_memory = use_memory
        self.playbook = Playbook(shard / "playbook.json")

    def schema_lessons(self) -> str:
        return self.playbook.render("schema") if self.use_memory else ""

    def solve(self, question: str, evidence: str, db_path: Path, schema: str) -> dict:
        system = prompts.RULES + "\nReply with one ```sql block."
        if self.use_memory and self.playbook.lessons:
            system += "\n\nLessons from earlier questions:\n" + self.playbook.render()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompts.task(question, evidence, schema)},
        ]
        trace, tokens, best = [], 0, ""
        for _ in range(self.attempts):
            reply, usage = self.llm.chat(messages)
            tokens += usage.get("total_tokens") or 0
            sql = extract_sql(reply)
            if not sql:
                result = {"ok": False, "error": "No SQL found in the reply."}
            else:
                result = execute(db_path, sql, self.sql_timeout)
            trace.append({"sql": sql, "ok": result["ok"], "result": format_result(result),
                          "empty": result["ok"] and not result["rows"]})
            if result["ok"]:
                repeated = best == sql
                best = sql
                # An empty result may be right, so it is questioned once and then accepted.
                if result["rows"] or repeated:
                    break
            # Repeat the lessons on this kind of failure where they are needed.
            known = self.playbook.render(signal(trace[-1:])) if self.use_memory else ""
            full = ""
            if signal(trace[-1:]) == "schema" and schema != (everything := render_schema(db_path)):
                # The selected part of the schema was not enough, so show all of it once.
                full, schema = f"\n\nFull database schema:\n{everything}", everything
            messages += [
                {"role": "assistant", "content": f"```sql\n{sql}\n```"},
                {"role": "user", "content": (
                    f"{trace[-1]['result']}\n\nFix the query. If you are sure that an empty result "
                    "is right, repeat the same query. Reply with one ```sql block."
                    + (f"\n\nLessons on this kind of failure:\n{known}" if known else "") + full)},
            ]
        return {"sql": best or trace[-1]["sql"], "trace": trace, "tokens": tokens}

    def reflect(self, experience: str) -> list[str]:
        reply, _ = self.llm.chat([
            {"role": "system", "content": (
                "You maintain a playbook for a text-to-SQL agent.\n" + prompts.LESSON_RULES +
                f"\nEach category holds at most {MAX_PER_CATEGORY} lessons. Reply with only a JSON list of edits: "
                '[{"op":"add","category":"schema","text":"..."},{"op":"replace","id":3,"text":"..."},{"op":"remove","id":3}] or [].')},
            {"role": "user", "content": (
                f"Current playbook:\n{self.playbook.render() or '(empty)'}\n\n{experience}")},
        ])
        return self.playbook.apply(parse_ops(reply))
