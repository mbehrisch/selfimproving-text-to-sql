"""Self-contained agent: generate, execute, repair, and keep a playbook of lessons."""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import prompts
from .db import execute, format_result, render_schema
from .llm import LLM, extract_sql

MAX_LESSONS = 40


class Playbook:
    """A short numbered list of lessons that the model edits with add/replace/remove."""

    def __init__(self, path: Path):
        self.path = path
        self.lessons: dict[int, str] = {}
        if path.exists():
            self.lessons = {int(k): v for k, v in json.loads(path.read_text("utf-8")).items()}

    def render(self) -> str:
        return "\n".join(f"[{k}] {v}" for k, v in self.lessons.items())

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
            if kind == "add" and text and text not in self.lessons.values():
                if len(self.lessons) >= MAX_LESSONS:
                    continue  # the model must replace or remove first
                key = max(self.lessons, default=0) + 1
                self.lessons[key] = text
            elif kind == "replace" and key in self.lessons and text:
                self.lessons[key] = text
            elif kind == "remove" and key in self.lessons:
                text = self.lessons.pop(key)
            else:
                continue
            done.append(f"{kind} [{key}] {text}")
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

    def solve(self, question: str, evidence: str, db_path: Path) -> dict:
        system = prompts.RULES + "\nReply with one ```sql block."
        if self.use_memory and self.playbook.lessons:
            system += "\n\nLessons from earlier questions:\n" + self.playbook.render()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompts.task(question, evidence, render_schema(db_path))},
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
            messages += [
                {"role": "assistant", "content": f"```sql\n{sql}\n```"},
                {"role": "user", "content": (
                    f"{trace[-1]['result']}\n\nFix the query. If you are sure that an empty result "
                    "is right, repeat the same query. Reply with one ```sql block.")},
            ]
        return {"sql": best or trace[-1]["sql"], "trace": trace, "tokens": tokens}

    def reflect(self, experience: str) -> list[str]:
        reply, _ = self.llm.chat([
            {"role": "system", "content": (
                "You maintain a playbook for a text-to-SQL agent.\n" + prompts.LESSON_RULES +
                f"\nThe playbook holds at most {MAX_LESSONS} lessons. Reply with only a JSON list of edits: "
                '[{"op":"add","text":"..."},{"op":"replace","id":3,"text":"..."},{"op":"remove","id":3}] or [].')},
            {"role": "user", "content": (
                f"Current playbook:\n{self.playbook.render() or '(empty)'}\n\n{experience}")},
        ])
        return self.playbook.apply(parse_ops(reply))
