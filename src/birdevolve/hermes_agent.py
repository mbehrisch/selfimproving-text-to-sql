"""Drive Nous Research's Hermes Agent as solver and learner.

Every shard has its own HERMES_HOME, so what Hermes learns (memories and skills)
is isolated per run and can be inspected, copied or frozen.
"""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from . import prompts
from .llm import InfraError, extract_sql

# Leaves room for the conversation in a 64k context; larger schemas are explored with tools.
MAX_SCHEMA_CHARS = 60_000
SOURCE = str(Path(__file__).resolve().parents[1])


class HermesAgent:
    state = ("home/memories", "home/skills")

    def __init__(self, shard: Path, base_url: str, model: str, api_key: str, context_length: int,
                 max_turns: int, max_tokens: int, sql_timeout: float, timeout: float,
                 use_memory: bool, temperature: float | None = None):
        if importlib.util.find_spec("run_agent") is None or importlib.util.find_spec("mcp") is None:
            raise SystemExit("Hermes is not installed here; run: pip install -e '.[hermes]'")
        # Absolute: Hermes runs in a different working directory.
        shard = shard.resolve()
        self.home, self.work = shard / "home", shard / "work"
        self.sql_timeout, self.timeout = sql_timeout, timeout
        self.request = {"base_url": base_url, "api_key": api_key, "model": model,
                        "max_turns": max_turns, "max_tokens": max_tokens,
                        "overrides": {} if temperature is None else {"temperature": temperature}}
        self.use_memory = use_memory
        self.home.mkdir(parents=True, exist_ok=True)
        self.work.mkdir(exist_ok=True)
        # Without this marker Hermes copies its general-purpose skills into the prompt.
        (self.home / ".no-bundled-skills").touch()
        config = {
            "model": {"default": model, "provider": "custom", "base_url": base_url,
                      "api_key": api_key, "context_length": context_length},
            "memory": {"memory_enabled": use_memory, "user_profile_enabled": False,
                       "memory_char_limit": 8000, "nudge_interval": 0},
            # No background reviews: learning is triggered by reflect(), so its cost and input are known.
            "skills": {"creation_nudge_interval": 0},
            "curator": {"enabled": False},
            "mcp_servers": {"bird": {
                "command": sys.executable,
                "args": ["-m", "birdevolve.mcp_server"],
                "env": {"BIRD_TASK": str(self.work / "task.json"),
                        "PYTHONPATH": SOURCE},
                "timeout": int(sql_timeout) + 30,
            }},
        }
        # JSON is valid YAML, so no YAML dependency is needed.
        path = self.home / "config.yaml"
        path.write_text(json.dumps(config, indent=2), "utf-8")
        path.chmod(0o600)

    def _hermes(self, prompt: str, toolsets: list[str], need: list[str]) -> dict:
        request, output = self.work / "request.json", self.work / "reply.json"
        output.unlink(missing_ok=True)
        request.write_text(json.dumps({
            **self.request, "prompt": prompt, "toolsets": toolsets, "need": need,
            "output": str(output)}), "utf-8")
        request.chmod(0o600)
        env = dict(os.environ, HERMES_HOME=str(self.home), HERMES_DISABLE_LAZY_INSTALLS="1",
                   PYTHONPATH=SOURCE)
        # The model server is local to the job; keep requests off any cluster proxy.
        env["NO_PROXY"] = env["no_proxy"] = ",".join(
            filter(None, [env.get("NO_PROXY"), "127.0.0.1,localhost"]))
        with (self.work / "hermes.log").open("w+", encoding="utf-8", errors="replace") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "birdevolve.hermes_worker", str(request)],
                cwd=self.work, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                return {"text": "", "tokens": 0, "failed": True, "error": f"exceeded {self.timeout:g}s"}
            finally:
                # Also reaches the MCP server if Hermes died without closing it.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            if code != 0 or not output.exists():
                log.seek(0)
                return {"text": "", "tokens": 0, "failed": True,
                        "error": f"exit {code}: {log.read()[-500:]}"}
        return json.loads(output.read_text("utf-8"))

    def schema_lessons(self) -> str:
        """Memory entries that Hermes marked [schema]; it separates entries with a section sign."""
        path = self.home / "memories" / "MEMORY.md"
        if not self.use_memory or not path.exists():
            return ""
        entries = path.read_text("utf-8", "replace").split("\n§\n")
        return "\n".join(e.strip() for e in entries if e.strip().lower().startswith("[schema]"))

    def solve(self, question: str, evidence: str, db_path: Path, schema: str) -> dict:
        log = self.work / "trace.jsonl"
        log.unlink(missing_ok=True)
        (self.work / "task.json").write_text(json.dumps(
            {"db": str(db_path.resolve()), "log": str(log), "sql_timeout": self.sql_timeout}), "utf-8")
        if len(schema) > MAX_SCHEMA_CHARS:
            schema = "(large: explore it with list_tables and describe)"
        intro = prompts.RULES + (
            "\nUse run_sql to test your query, then call submit_sql with the final one. "
            "Only a submitted query is scored.")
        if self.use_memory:
            intro += ("\nFirst apply your memory; its entries are marked with a failure category. When a query "
                      "fails, view the skill sql-<category> for that kind of failure if you have it.")
        # Memory is already part of the prompt; the tool to change it is only given in reflect().
        reply = self._hermes(f"{intro}\n\n{prompts.task(question, evidence, schema)}",
                             ["bird", "skills"] if self.use_memory else ["bird"], ["submit_sql"])
        trace = []
        if log.exists():
            trace = [json.loads(line) for line in log.read_text("utf-8").splitlines()]
        if reply["failed"] and not trace:
            raise InfraError(f"hermes: {reply['error']}")
        submitted = [t["sql"] for t in trace if t["kind"] == "submit"]
        worked = [t["sql"] for t in trace if t["ok"]]
        sql = (submitted or [extract_sql(reply["text"])])[-1] or (worked or [""])[-1]
        return {"sql": sql, "trace": trace, "tokens": reply["tokens"], "submitted": bool(submitted)}

    def _snapshot(self) -> dict[str, str]:
        files = {}
        for part in self.state:
            for path in sorted((self.home.parent / part).rglob("*.md")):
                files[str(path.relative_to(self.home))] = path.read_text("utf-8", "replace")
        return files

    def reflect(self, experience: str) -> list[str]:
        before = self._snapshot()
        reply = self._hermes(
            "You just worked on the text-to-SQL task below. Update what you know so that you do better "
            "next time.\n" + prompts.LESSON_RULES +
            "\n\nPut short facts in memory and start each entry with its category in brackets, for example "
            "'[value_filter] ...'. Put longer notes on a category in the skill named sql-<category> with "
            "hyphens, for example sql-value-filter: create it if it is missing, otherwise patch it.\n\n" + experience,
            ["memory", "skills"], ["memory"])
        if reply["failed"]:
            raise InfraError(f"hermes reflect: {reply['error']}")
        after = self._snapshot()
        return [f"{name}:\n{text}" for name, text in after.items() if before.get(name) != text] + [
            f"removed {name}" for name in before.keys() - after.keys()]
