"""bird run | report | compare | ablation | matrix | growth | label-sample | lessons | check-data"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sqlite3
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import ablation, evaluate, failures, linking, matrix, prompts, showcase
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
    """Results of a run. Retried questions occur twice, the last one counts."""
    records = {}
    for path in sorted(run.glob("shards/*/results.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue  # job was killed while writing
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
    """Feedback for the reflection step, None if there is nothing to learn from."""
    failed = sum(not t["ok"] for t in solved["trace"])
    hint = failures.signal(solved["trace"])
    hint = f" Likely category: {hint}." if hint else ""
    empty = bool(solved["trace"]) and solved["trace"][-1]["empty"]
    if learn == "execution":
        # Must not depend on the gold query.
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
    """Tables and columns of the gold query that were not selected, None if unknown."""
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


def learned_state(args, key: str) -> Path:
    """Memory directory of the run given by --memory-from."""
    source = Path(args.memory_from)
    try:
        scope = json.loads((source / "config.json").read_text("utf-8"))["memory_scope"]
    except FileNotFoundError:
        raise SystemExit(f"{source} is not a run") from None
    state = source / "shards" / ("global" if scope == "global" else key)
    if args.checkpoint is not None:
        state = state / "checkpoints" / str(args.checkpoint)
    if not state.is_dir():
        raise SystemExit(f"no learned state at {state}")
    return state


def save_checkpoints(agent_cls, save_at: list[int] | None, shard: Path, answered: int) -> None:
    """Copy the memory for every checkpoint that has been reached.

    Runs before each question, so a checkpoint missed by a killed job is made on resume.
    """
    for number in save_at or []:
        target = shard / "checkpoints" / str(number)
        if number <= answered and not target.exists():
            partial = target.with_name(f"{number}.partial")
            shutil.rmtree(partial, ignore_errors=True)
            partial.mkdir(parents=True)
            copy_state(agent_cls, shard, partial)
            partial.rename(target)


def run_shard(args, run: Path, key: str, questions: list, db_root: Path, stop: threading.Event) -> None:
    shard = run / "shards" / key
    results = shard / "results.jsonl"
    cls = HermesAgent if args.agent == "hermes" else BuiltinAgent
    fresh = not shard.exists()
    shard.mkdir(parents=True, exist_ok=True)
    frozen = None
    if args.memory_from:
        frozen = learned_state(args, key)
        if fresh or args.learn == "off":
            copy_state(cls, frozen, shard)
    earlier = {r["qid"]: r for r in read_records(run)}
    done = {qid for qid, r in earlier.items() if not evaluate.pending(r)}
    agent = make_agent(args, shard)
    selector = make_llm(args) if args.schema == "select" else None
    failures_in_a_row = 0
    for position, q in enumerate(questions):
        if stop.is_set():
            return
        if q.qid in done:
            continue
        save_checkpoints(cls, args.save_at, shard, position)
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
        # Write the result before reflecting. Otherwise a crash in between would make the agent
        # answer the question again after seeing its feedback.
        append(results, {
            "qid": q.qid, "db_id": q.db_id, "difficulty": q.difficulty, "sql": solved["sql"],
            **verdict, "infra": infra, "tries": earlier.get(q.qid, {}).get("tries", 0) + 1, "attempts": len(solved["trace"]), "tokens": solved["tokens"] + (selection["tokens"] if selection else 0),
            "schema_chosen": selection and selection["chosen"], "schema_missing": gaps,
            # used by the matrix report
            "position": position, "shard_size": len(questions),
            "columns_needed": failures.columns_read(path, q.gold),
            "columns_used": failures.columns_read(path, solved["sql"]),
            "columns_picked": selection and selection["picked"],
            "seconds": round(time.monotonic() - started, 1), "trace": solved["trace"],
        })
        say(f"[{key}] {q.qid} {'OK' if verdict['correct'] else verdict['why'][:100]}")
        if frozen and args.learn == "off":
            copy_state(cls, frozen, shard)  # Hermes can edit skills while solving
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
    save_checkpoints(cls, args.save_at, shard, len(questions))


def cmd_run(args) -> int:
    if args.save_at and args.memory_scope != "global":
        raise SystemExit("--save-at needs --memory-scope global")
    if args.checkpoint is not None and not args.memory_from:
        raise SystemExit("--checkpoint needs --memory-from")
    questions, db_root = load(args.data, args.split)
    if args.db:
        questions = [q for q in questions if q.db_id in args.db]
    if args.limit is not None and args.limit < len(questions):
        # Same sample for every seed.
        picked = random.Random(0).sample(range(len(questions)), max(args.limit, 0))
        questions = [questions[i] for i in sorted(picked)]
    if args.seed is not None:
        random.Random(args.seed).shuffle(questions)
    if not questions:
        raise SystemExit("no questions selected")
    if args.save_at and max(args.save_at) > len(questions):
        raise SystemExit(f"--save-at {max(args.save_at)} is more than the {len(questions)} questions of this run")
    if args.db_root:
        db_root = Path(args.db_root)
    for db_id in {q.db_id for q in questions}:
        db_file(db_root, db_id)

    shards = defaultdict(list)
    for q in questions:
        shards["global" if args.memory_scope == "global" else q.db_id].append(q)
    if args.memory_from:
        for key in shards:
            learned_state(args, key)  # fail early

    run = Path(args.runs) / args.name
    # A resumed run must use the same options, apart from these.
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
    if config["learn"] == "gold" and not config["split"].startswith("train"):
        text += ("\nNOTE: gold feedback was used on this split. This is an online-learning score, "
                 "not comparable with BIRD leaderboard numbers.")
    (run / "report.txt").write_text(text + "\n", "utf-8")
    # format of the BIRD evaluation scripts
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
    """Print the notes of a run."""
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


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def cmd_matrix(args) -> int:
    """Write the failure matrix report."""
    sides, notes = [], []
    base, new = [Path(p) for p in args.base], [Path(p) for p in args.new]
    runs, remarks = ablation.load(base + new, read_records, free=("memory_from", "checkpoint"), unique=False)
    for paths in (base, new):
        sides.append([r for r in runs if r["path"] in paths])
    pairs = matrix.pair(*sides)
    learned = [b for _, b in pairs]
    if any(b["config"]["learn"] == "gold" and not b["config"]["split"].startswith("train") for b in learned):
        notes.append("The agent saw the gold queries of earlier questions, so these scores cannot be compared with "
                     "the BIRD leaderboard.")
    if len(pairs) < 3:
        notes.append(f"{_count(len(pairs), 'run')} per side. In simulations, a failure type that was halved was detected "
                     "in 87% of cases with three runs and in 49% with one.")
    databases = {r["db_id"] for r in pairs[0][0]["records"].values()}
    if len(databases) < 9:
        notes.append(f"{_count(len(databases), 'database')} are too few to say whether a change holds across databases.")
    notes += [f"Left out: {r}" for r in remarks]
    describe = [", ".join(f"{k} {sides[i][0]['config'][k]}" for k in ("agent", "learn", "schema", "checkpoint")
                         if sides[i][0]["config"].get(k) is not None) for i in (0, 1)]
    result = {
        "failures": matrix.failure_matrix(pairs), "flow": matrix.flow(pairs),
        # no curve for frozen memory
        "curve": matrix.curve(pairs) if learned[0]["config"]["learn"] != "off" else None,
        "retrieval": {arm: {f: matrix.retrieval([p[i] for p in pairs], f) for f in ("columns_picked", "columns_used")}
                      for i, arm in enumerate(("base", "new"))},
        "noticing": matrix.noticing(learned), "notes": notes,
        "summary": f"{_count(len(pairs), 'run')} with learning and as many without, on the same "
                   f"{len(pairs[0][0]['records'])} BIRD questions from {len(databases)} databases. "
                   f"Model {learned[0]['config']['model']}. Options without learning: {describe[0]}; "
                   f"with learning: {describe[1]}.",
    }
    if args.labels:
        result["labels"] = score_labels(Path(args.labels))
    out = Path(args.out)
    out.write_text(showcase.html(result, args.title), "utf-8")
    print(showcase.text(result))
    print(f"\nFull report: {out}")
    return 0


def cmd_growth(args) -> int:
    """Write the checkpoint report."""
    paths = [Path(p) for p in args.run]
    runs, remarks = ablation.load(paths, read_records, free=("memory_from", "checkpoint"), unique=False)
    if any(r["config"].get("checkpoint") is None or r["config"]["learn"] != "off" for r in runs):
        raise SystemExit("growth needs runs with --checkpoint and --learn off")
    if len({r["setup"] for r in runs}) > 1:
        raise SystemExit("give runs of one setup; compare agents with separate reports")
    result = matrix.growth(runs)
    first = runs[0]["config"]
    notes = [f"Left out: {r}" for r in [*remarks, *result["left_out"]]]
    trained = {r["db_id"] for source in {r["config"]["memory_from"] for r in runs} for r in read_records(Path(source))}
    if shared := sorted(trained & set(result["databases"])):
        notes.insert(0, f"The agent also learned on {', '.join(shared)}, so this does not show transfer to new databases.")
    elif not trained:
        notes.insert(0, "The learning runs were not found, so it is unchecked whether the test databases are unseen.")
    if result["seeds"] < 3:
        notes.append(f"{_count(result['seeds'], 'learning run')}. The order of questions differs between runs, so use at least three.")
    summary = (f"{_count(result['seeds'], 'learning run')} on BIRD training questions. At each step the memory was frozen "
               f"and tested on the same {result['questions']} questions from {len(result['databases'])} databases. "
               f"Model {first['model']}, agent {first['agent']}, schema {first['schema']}.")
    out = Path(args.out)
    out.write_text(showcase.growth_html(result, args.title, summary, notes), "utf-8")
    print(showcase.growth_text(result, summary, notes))
    print(f"\nFull report: {out}")
    return 0


LABEL_FIELDS = ["run", "qid", "db_id", "question", "evidence", "predicted", "gold", "result", "label"]


def cmd_label_sample(args) -> int:
    """Export wrong answers for manual labelling, without the assigned category."""
    groups = defaultdict(list)
    for run in args.run:
        for r in read_records(Path(run)):
            if not r["correct"] and not r.get("infra"):
                groups[r["category"]].append((run, r))
    questions = {}
    for run in args.run:
        split = json.loads((Path(run) / "config.json").read_text("utf-8"))["split"]
        questions[run] = {q.qid: q for q in load(args.data, split)[0]}
    rng, picked = random.Random(0), []
    for _, some in sorted(groups.items()):
        picked += rng.sample(some, min(args.per_mode, len(some)))
    rng.shuffle(picked)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists and may contain labels, not overwritten")
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(LABEL_FIELDS)
        for run, r in picked:
            q = questions[run][r["qid"]]
            last = r["trace"][-1]["result"][:300] if r["trace"] else ""
            writer.writerow([run, r["qid"], r["db_id"], q.question, q.evidence, r["sql"], q.gold, last, ""])
    print(f"{len(picked)} wrong answers in {out}. Fill the column 'label' with one of:\n{failures.overview()}\n"
          "- unclear: none of these\n- gold_wrong: the gold query is wrong")
    return 0


def score_labels(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [r for r in csv.DictReader(handle) if (r["label"] or "").strip()]
    allowed = {*failures.CATEGORIES, failures.UNCLEAR, "gold_wrong"}
    if not rows or (unknown := {r["label"].strip() for r in rows} - allowed):
        raise SystemExit(f"unknown labels {sorted(unknown)} in {path}" if rows else f"no labels in {path}")
    rules, population = {}, Counter()
    for run in {r["run"] for r in rows}:
        for r in read_records(Path(run)):
            if not r["correct"] and not r.get("infra"):
                rules[run, r["qid"]] = r["category"]
                population[r["category"]] += 1
    pairs = [(rules[r["run"], r["qid"]], r["label"].strip()) for r in rows]
    sampled = Counter(rule for rule, _ in pairs)
    return matrix.classification(pairs, {rule: population[rule] / n for rule, n in sampled.items()})


def cmd_check(args) -> int:
    """Score the gold queries against themselves."""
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

    p = sub.add_parser("run", help="answer the questions of a split (run again to resume)",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--name", required=True, help="run directory name")
    p.add_argument("--agent", choices=["builtin", "hermes"], default="hermes")
    p.add_argument("--learn", choices=["off", "execution", "gold"], default="execution",
                   help="feedback after each question: none, SQL errors and empty results, or also the gold query")
    p.add_argument("--schema", choices=["full", "select"], default="full",
                   help="select: let the model pick tables and columns first")
    p.add_argument("--memory-scope", choices=["db", "global"], default="db",
                   help="one memory per database (parallel) or one for all (sequential)")
    p.add_argument("--memory-from", metavar="RUN", help="start with the memory of another run")
    p.add_argument("--checkpoint", type=int, metavar="N",
                   help="use the memory that --memory-from had after N questions")
    p.add_argument("--save-at", type=int, nargs="+", metavar="N",
                   help="copy the memory after N questions (needs --memory-scope global)")
    p.add_argument("--split", choices=list(SPLITS), default="minidev")
    p.add_argument("--db", action="append", help="only this database (repeatable)")
    p.add_argument("--limit", type=int, help="random sample of N questions, same for every seed")
    p.add_argument("--seed", type=int, help="shuffle the question order")
    p.add_argument("--no-evidence", action="store_true", help="hide BIRD's external knowledge")
    p.add_argument("--data", default=root)
    p.add_argument("--db-root", help="read the databases from here, e.g. local scratch")
    p.add_argument("--runs", default="runs")
    p.add_argument("--workers", type=int, default=11, help="databases solved in parallel")
    p.add_argument("--base-url", default=os.environ.get("BIRD_BASE_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--model", default=os.environ.get("BIRD_MODEL"), required="BIRD_MODEL" not in os.environ)
    p.add_argument("--api-key", default=os.environ.get("BIRD_API_KEY", "EMPTY"), help=argparse.SUPPRESS)
    p.add_argument("--attempts", type=int, default=4, help="builtin: queries tried per question")
    p.add_argument("--max-tokens", type=int, default=16384, help="tokens per model reply")
    p.add_argument("--temperature", type=float, help="default: from the model's generation_config.json")
    p.add_argument("--max-turns", type=int, default=20, help="hermes: tool-calling turns per question")
    p.add_argument("--context-length", type=int, default=65536, help="hermes: at least 64000")
    p.add_argument("--agent-timeout", type=float, default=600, help="hermes: seconds per question")
    p.add_argument("--sql-timeout", type=float, default=30, help="seconds per query the agent runs")
    p.add_argument("--eval-timeout", type=float, default=30, help="seconds for predicted plus gold query")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="score a run")
    p.add_argument("run")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("compare", help="compare two runs")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("ablation", help="rank runs and estimate the effect of each option")
    p.add_argument("run", nargs="+")
    p.set_defaults(func=cmd_ablation)

    p = sub.add_parser("matrix", help="failures per type and database, without and with learning (HTML)",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--base", nargs="+", required=True, metavar="RUN", help="runs without learning, one per seed")
    p.add_argument("--new", nargs="+", required=True, metavar="RUN", help="runs with learning, same seeds")
    p.add_argument("--labels", help="CSV from label-sample with your labels filled in")
    p.add_argument("--title", help="default: the main result")
    p.add_argument("--out", default="runs/matrix.html")
    p.set_defaults(func=cmd_matrix)

    p = sub.add_parser("growth", help="accuracy by number of training questions (HTML)",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("run", nargs="+", help="test runs made with --memory-from RUN --checkpoint N --learn off")
    p.add_argument("--title", help="default: the main result")
    p.add_argument("--out", default="runs/growth.html")
    p.set_defaults(func=cmd_growth)

    p = sub.add_parser("label-sample", help="export wrong answers for manual labelling",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("run", nargs="+")
    p.add_argument("--per-mode", type=int, default=15)
    p.add_argument("--data", default=root)
    p.add_argument("--out", default="runs/labels.csv")
    p.set_defaults(func=cmd_label_sample)

    p = sub.add_parser("lessons", help="print the notes of a run")
    p.add_argument("run")
    p.set_defaults(func=cmd_lessons)

    p = sub.add_parser("check-data", help="check databases and gold queries")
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
