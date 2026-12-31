"""bird run | report | compare | ablation | lessons | check-data"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sqlite3
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import ablation, evaluate, failures, linking, prompts
from .builtin_agent import BuiltinAgent, Playbook
from .data import SPLITS, db_file, load
from .db import render_schema
from .hermes_agent import HermesAgent
from .llm import LLM, InfraError

MAX_CONSECUTIVE_FAILURES = 5
_print_lock = threading.Lock()


def say(text: str) -> None:
    with _print_lock:
        print(text, flush=True)


def append(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_records(run: Path) -> list[dict]:
    """Last record per question wins, because retried questions are appended again."""
    records = {}
    for path in sorted(run.glob("shards/*/results.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue  # a line cut short when a job was killed
            records[record["qid"]] = record
    return list(records.values())


def copy_state(agent_cls, source: Path, target: Path) -> None:
    for part in agent_cls.state:
        src, dst = source / part, target / part
        if dst.is_dir():
            shutil.rmtree(dst)
        elif dst.exists():
            dst.unlink()
        if src.is_dir():
            shutil.copytree(src, dst)
        elif src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def feedback(learn: str, solved: dict, verdict: dict, gold: str, left_out: list[str] | None = None) -> str | None:
    """What the agent may learn from, or None when there is nothing to learn."""
    failed = sum(not t["ok"] for t in solved["trace"])
    hint = failures.signal(solved["trace"])
    hint = f" Likely category: {hint}." if hint else ""
    empty = bool(solved["trace"]) and solved["trace"][-1]["empty"]
    if learn == "execution":
        # Uses only what the database itself said, never the gold answer.
        if failed or empty or not solved["sql"]:
            return (f"{failed} attempt(s) failed to execute"
                    + ("; the last query returned no rows" if empty else "")
                    + ". Whether the submitted query is correct is unknown." + hint)
    elif learn == "gold":
        if not verdict["correct"]:
            return (f"The submitted query is WRONG ({verdict['why']}). Likely category: "
                    f"{verdict['category']}. The reference query is:\n{gold}"
                    + (f"\nThe schema selection before the query left out: {', '.join(left_out)}."
                       if left_out else ""))
        if failed:
            return f"The submitted query is correct, but {failed} attempt(s) failed on the way." + hint
    return None


def left_out(path: Path, selection: dict | None, gold: str) -> list[str] | None:
    """What the gold query needs and the selection missed; None when that is unknown."""
    if not selection or selection["chosen"] is None:
        return None
    try:
        return linking.missing(selection["chosen"], failures.touches(path, gold, 5)["columns"])
    except (sqlite3.Error, sqlite3.Warning):
        return None


def make_agent(args, shard: Path):
    use_memory = args.learn != "off" or args.memory_from is not None
    if args.agent == "hermes":
        return HermesAgent(shard, args.base_url, args.model, args.api_key, args.context_length,
                           args.max_turns, args.max_tokens, args.sql_timeout, args.agent_timeout,
                           use_memory, args.temperature)
    return BuiltinAgent(shard, make_llm(args), args.attempts, args.sql_timeout, use_memory)


def make_llm(args) -> LLM:
    return LLM(args.base_url, args.model, args.api_key, args.temperature, args.max_tokens)


def run_shard(args, run: Path, key: str, questions: list, db_root: Path, stop: threading.Event) -> None:
    shard = run / "shards" / key
    results = shard / "results.jsonl"
    cls = HermesAgent if args.agent == "hermes" else BuiltinAgent
    fresh = not shard.exists()
    shard.mkdir(parents=True, exist_ok=True)
    frozen = None
    if args.memory_from:
        frozen = Path(args.memory_from) / "shards" / ("global" if args.memory_scope == "global" else key)
        if not frozen.is_dir():
            raise SystemExit(f"no learned state at {frozen}; --memory-scope must match the source run")
        if fresh or args.learn == "off":
            copy_state(cls, frozen, shard)
    done = {r["qid"] for r in read_records(run) if not r.get("infra")}
    agent = make_agent(args, shard)
    selector = make_llm(args) if args.schema == "select" else None
    failures_in_a_row = 0
    for q in questions:
        if stop.is_set():
            return
        if q.qid in done:
            continue
        path = db_file(db_root, q.db_id)
        evidence = "" if args.no_evidence else q.evidence
        started, infra, selection = time.monotonic(), None, None
        for _ in range(2):
            try:
                if selector and selection is None:
                    selection = linking.select(selector, q.question, evidence, path, agent.schema_lessons())
                schema = selection["text"] if selection else render_schema(path)
                solved, infra = agent.solve(q.question, evidence, path, schema), None
                break
            except InfraError as exc:
                infra = str(exc)
                solved = {"sql": "", "trace": [], "tokens": 0}
        verdict = evaluate.score(path, solved["sql"], q.gold, args.eval_timeout)
        if infra:
            verdict = {"correct": False, "why": "agent failure"}
        verdict["category"] = None if verdict["correct"] else failures.diagnose(
            path, solved["sql"], q.gold, verdict["why"])
        gaps = left_out(path, selection, q.gold)
        # Stored before learning: a crash must never let a question be answered again
        # by an agent that has already seen its feedback.
        append(results, {
            "qid": q.qid, "db_id": q.db_id, "difficulty": q.difficulty, "sql": solved["sql"],
            **verdict, "infra": infra, "attempts": len(solved["trace"]), "tokens": solved["tokens"] + (selection["tokens"] if selection else 0),
            "schema_chosen": selection and selection["chosen"], "schema_missing": gaps,
            "seconds": round(time.monotonic() - started, 1), "trace": solved["trace"],
        })
        say(f"[{key}] {q.qid} {'OK' if verdict['correct'] else verdict['why'][:100]}")
        if frozen and args.learn == "off":
            copy_state(cls, frozen, shard)  # undo anything the agent saved while solving
        if infra:
            failures_in_a_row += 1
            say(f"[{key}] {q.qid} {infra[:300]}")
            if failures_in_a_row >= MAX_CONSECUTIVE_FAILURES:
                stop.set()
                raise RuntimeError(f"{failures_in_a_row} agent failures in a row in {key}; last: {infra}")
            continue
        failures_in_a_row = 0
        text = feedback(args.learn, solved, verdict, q.gold, gaps)
        if text:
            try:
                learned = agent.reflect(prompts.experience(
                    q.db_id, q.question, evidence, solved["sql"], solved["trace"], text))
                append(shard / "learning.jsonl", {
                    "after": q.qid, "signal": failures.signal(solved["trace"]), "changes": learned})
            except InfraError as exc:
                append(shard / "learning.jsonl", {"after": q.qid, "error": str(exc)})


def cmd_run(args) -> int:
    questions, db_root = load(args.data, args.split)
    if args.db:
        questions = [q for q in questions if q.db_id in args.db]
    if args.limit is not None and args.limit < len(questions):
        # A fixed sample across databases, the same for every seed, so that runs stay comparable.
        picked = random.Random(0).sample(range(len(questions)), max(args.limit, 0))
        questions = [questions[i] for i in sorted(picked)]
    if args.seed is not None:
        random.Random(args.seed).shuffle(questions)
    if not questions:
        raise SystemExit("no questions selected")
    if args.db_root:
        db_root = Path(args.db_root)
    for db_id in {q.db_id for q in questions}:
        db_file(db_root, db_id)

    run = Path(args.runs) / args.name
    # Everything that changes the result must stay fixed when a run is resumed.
    volatile = {"func", "command", "workers", "base_url", "api_key", "runs", "name", "data",
                "db_root"}
    config = {k: v for k, v in vars(args).items() if k not in volatile} | {"questions": len(questions)}
    run.mkdir(parents=True, exist_ok=True)
    config_file = run / "config.json"
    if config_file.exists():
        if json.loads(config_file.read_text("utf-8")) != config:
            raise SystemExit(f"{run} was started with other settings (see config.json); choose a new --name")
        say(f"resuming {run}")
    else:
        config_file.write_text(json.dumps(config, indent=2), "utf-8")

    shards = defaultdict(list)
    for q in questions:
        shards["global" if args.memory_scope == "global" else q.db_id].append(q)
    stop, failed = threading.Event(), False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_shard, args, run, key, group, db_root, stop): key
                   for key, group in shards.items()}
        for future in as_completed(futures):
            try:
                future.result()
            except (Exception, SystemExit) as exc:
                failed = True
                stop.set()
                say(f"shard {futures[future]} stopped: {exc}")
    text = write_report(run, len(questions))
    say(text)
    return 1 if failed else 0


def write_report(run: Path, total: int) -> str:
    records = read_records(run)
    text = evaluate.summary(records, total)
    config = json.loads((run / "config.json").read_text("utf-8"))
    if config["learn"] == "gold" and config["split"] != "train":
        text += ("\nNOTE: gold feedback was used on this split. This is an online-learning score, "
                 "not comparable with BIRD leaderboard numbers.")
    (run / "report.txt").write_text(text + "\n", "utf-8")
    # The prediction format that the official BIRD evaluation scripts read.
    predictions = {r["qid"]: f"{r['sql']}\t----- bird -----\t{r['db_id']}"
                   for r in sorted(records, key=lambda r: (len(r["qid"]), r["qid"]))}
    (run / f"predict_{config['split']}.json").write_text(
        json.dumps(predictions, indent=2, ensure_ascii=False), "utf-8")
    return text


def cmd_report(args) -> int:
    run = Path(args.run)
    print(write_report(run, json.loads((run / "config.json").read_text("utf-8"))["questions"]))
    return 0


def cmd_compare(args) -> int:
    print(evaluate.compare(read_records(Path(args.a)), read_records(Path(args.b))))
    return 0


def cmd_lessons(args) -> int:
    """What a run has learned, per memory and failure category."""
    for shard in sorted(Path(args.run).glob("shards/*")):
        playbook = Playbook(shard / "playbook.json").render()
        notes = [f"# {p.relative_to(shard)}\n{p.read_text('utf-8', 'replace').strip()}"
                 for part in HermesAgent.state for p in sorted((shard / part).rglob("*.md"))]
        print(f"=== {shard.name}\n" + ("\n\n".join(filter(None, [playbook, *notes])) or "(nothing learned)") + "\n")
    return 0


def cmd_ablation(args) -> int:
    paths = [Path(p) for p in args.run]
    runs, remarks = ablation.load(paths, read_records)
    out = paths[0].parent
    text = ablation.report(runs, remarks, out / "ablation.csv")
    (out / "ablation.md").write_text(text + "\n", "utf-8")
    print(text)
    print(f"\nWritten to {out / 'ablation.md'} and {out / 'ablation.csv'}")
    return 0


def cmd_check(args) -> int:
    """Gold scored against gold: finds missing databases and gold queries that cannot pass."""
    questions, db_root = load(args.data, args.split)
    bad = 0
    with ThreadPoolExecutor(args.workers) as pool:
        checks = pool.map(
            lambda q: (q, evaluate.score(db_file(db_root, q.db_id), q.gold, q.gold, 60)), questions)
        for q, verdict in checks:
            if not verdict["correct"]:
                bad += 1
                print(f"{q.qid} {q.db_id}: {verdict['why']}")
    print(f"{args.split}: {len(questions)} questions, {len({q.db_id for q in questions})} databases, "
          f"{bad} gold queries fail; databases in {db_root}")
    return 0


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="bird", description=__doc__)
    sub = top.add_subparsers(dest="command", required=True)
    root = os.environ.get("BIRD_DATA", "data")

    p = sub.add_parser("run", help="solve a split, learning on the way; rerun the command to resume",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--name", required=True, help="run directory name")
    p.add_argument("--agent", choices=["builtin", "hermes"], default="hermes")
    p.add_argument("--learn", choices=["off", "execution", "gold"], default="execution",
                   help="off: fixed agent; execution: learn from SQL errors and empty results only; "
                        "gold: after answering, also learn from the reference query")
    p.add_argument("--schema", choices=["full", "select"], default="full",
                   help="select: an extra model call first picks the relevant tables and columns; "
                        "the rest is then shown by name only")
    p.add_argument("--memory-scope", choices=["db", "global"], default="db",
                   help="db: one memory per database, solved in parallel; global: one memory, sequential")
    p.add_argument("--memory-from", metavar="RUN", help="start from what an earlier run learned; "
                   "with --learn off that knowledge stays frozen")
    p.add_argument("--split", choices=list(SPLITS), default="minidev")
    p.add_argument("--db", action="append", help="only this database (repeatable)")
    p.add_argument("--limit", type=int, help="only N questions: a fixed random sample")
    p.add_argument("--seed", type=int, help="shuffle the question order")
    p.add_argument("--no-evidence", action="store_true", help="hide BIRD's external knowledge")
    p.add_argument("--data", default=root)
    p.add_argument("--db-root", help="read databases from this copy, e.g. node-local scratch")
    p.add_argument("--runs", default="runs")
    p.add_argument("--workers", type=int, default=11, help="databases solved in parallel")
    p.add_argument("--base-url", default=os.environ.get("BIRD_BASE_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--model", default=os.environ.get("BIRD_MODEL"), required="BIRD_MODEL" not in os.environ)
    p.add_argument("--api-key", default=os.environ.get("BIRD_API_KEY", "EMPTY"), help=argparse.SUPPRESS)
    p.add_argument("--attempts", type=int, default=4, help="builtin: queries tried per question")
    p.add_argument("--max-tokens", type=int, default=16384, help="tokens per model reply")
    p.add_argument("--temperature", type=float, help="default: what the model's authors recommend, "
                   "as served by vLLM from generation_config.json")
    p.add_argument("--max-turns", type=int, default=20, help="hermes: tool-calling turns per question")
    p.add_argument("--context-length", type=int, default=65536, help="hermes: needs at least 64000")
    p.add_argument("--agent-timeout", type=float, default=600, help="hermes: seconds per question")
    p.add_argument("--sql-timeout", type=float, default=30, help="seconds per query the agent runs")
    p.add_argument("--eval-timeout", type=float, default=30, help="seconds for predicted plus gold query")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="score of a finished or running run")
    p.add_argument("run")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("compare", help="paired comparison of two runs")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("ablation", help="rank many runs and estimate the effect of each option")
    p.add_argument("run", nargs="+")
    p.set_defaults(func=cmd_ablation)

    p = sub.add_parser("lessons", help="show what a run has learned, by failure category")
    p.add_argument("run")
    p.set_defaults(func=cmd_lessons)

    p = sub.add_parser("check-data", help="verify databases and gold queries")
    p.add_argument("--split", choices=list(SPLITS), default="minidev")
    p.add_argument("--data", default=root)
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=cmd_check)
    return top


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
