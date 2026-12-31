"""Score many runs against each other: a ranking, and the effect of each single option."""
from __future__ import annotations

import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .evaluate import pending

# Option -> its values; the first is the reference the others are compared with.
FACTORS = {
    "agent": ["builtin", "hermes"],
    "learn": ["off", "execution", "gold"],
    "schema": ["full", "select"],
    "memory_scope": ["db", "global"],
    "no_evidence": [False, True],
}
LABELS = {("memory_scope", "global"): "global memory", ("no_evidence", True): "no evidence"}


def _label(setup: tuple) -> str:
    named = dict(zip(FACTORS, setup))
    parts = [named["agent"], f"learn={named['learn']}", f"schema={named['schema']}"]
    return " ".join(parts + [text for (key, value), text in LABELS.items() if named[key] == value])


def load(paths: list[Path], read_records, free: tuple = (), unique: bool = True) -> tuple[list[dict], list[str]]:
    """Finished runs, and a remark for each run that is left out. `free` names options that may differ too."""
    runs, remarks, common, first = [], [], None, None
    for path in paths:
        if not (path / "config.json").exists():
            remarks.append(f"{path.name}: not started")
            continue
        config = json.loads((path / "config.json").read_text("utf-8"))
        records = {r["qid"]: r for r in read_records(path)}
        done = sum(not pending(r) for r in records.values())
        if done < config["questions"]:
            remarks.append(f"{path.name}: {done} of {config['questions']} questions done")
            continue
        # Runs may differ in the options under study and in the seed, and in nothing else.
        fixed = {k: v for k, v in config.items() if k not in FACTORS and k not in ("seed", *free)}
        if common is None:
            common, first = fixed, path.name
        different = sorted(k for k in fixed.keys() | common.keys() if fixed.get(k) != common.get(k))
        if different or (runs and records.keys() != runs[0]["records"].keys()):
            raise SystemExit(f"{path.name} and {first} are not comparable; they differ in "
                             f"{', '.join(different) or 'their questions'}")
        runs.append({"name": path.name, "path": path, "config": config, "setup": tuple(config[f] for f in FACTORS),
                     "seed": config["seed"], "records": records})
    seen = {}
    for run in runs if unique else []:
        key = (run["setup"], run["seed"])
        if key in seen:
            raise SystemExit(f"{seen[key]} and {run['name']} have the same options and seed")
        seen[key] = run["name"]
    return runs, remarks


def _accuracy(run: dict) -> float:
    return 100 * statistics.mean(r["correct"] for r in run["records"].values())


def effect(pairs: list[tuple[dict, dict]], draws: int = 2000) -> tuple[float, float, float]:
    """Mean change in points over matched runs, with a 95% bootstrap interval over questions.

    Questions are resampled and not single answers, because the answers that different runs
    give to one question are not independent.
    """
    deltas = [100 * statistics.mean(b["records"][q]["correct"] - a["records"][q]["correct"] for a, b in pairs)
              for q in pairs[0][0]["records"]]
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(deltas, k=len(deltas))) for _ in range(draws))
    return statistics.fmean(deltas), means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def matched(runs: list[dict], factor: str, value) -> list[tuple[dict, dict]]:
    """Pairs of runs that are equal in everything, seed included, except for one option."""
    at = list(FACTORS).index(factor)
    index = {(r["setup"], r["seed"]): r for r in runs}
    pairs = []
    for (setup, seed), run in index.items():
        if setup[at] == value:
            other = setup[:at] + (FACTORS[factor][0],) + setup[at + 1:]
            if (other, seed) in index:
                pairs.append((index[other, seed], run))
    return pairs


def report(runs: list[dict], remarks: list[str], csv_path: Path | None = None) -> str:
    if not runs:
        return "\n".join(["no finished runs", *remarks])
    groups = defaultdict(list)
    for run in runs:
        groups[run["setup"]].append(run)
    rows = []
    for setup, group in groups.items():
        scores = [_accuracy(r) for r in group]
        answers = [r for run in group for r in run["records"].values()]
        rows.append({
            "setup": _label(setup), "runs": len(group), "ex": statistics.mean(scores),
            "sd": statistics.stdev(scores) if len(scores) > 1 else None,
            "tokens": statistics.mean(r["tokens"] for r in answers),
            "seconds": statistics.mean(r["seconds"] for r in answers),
        })
    rows.sort(key=lambda r: -r["ex"])
    questions = len(runs[0]["records"])
    lines = [f"# Ablation: {len(runs)} runs, {questions} questions each", "",
             "## Ranking", "",
             "| Setup | Runs | EX % | SD | Tokens/question | Seconds/question |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        spread = "-" if r["sd"] is None else f"{r['sd']:.2f}"
        lines.append(f"| {r['setup']} | {r['runs']} | {r['ex']:.2f} | {spread} "
                     f"| {r['tokens']:.0f} | {r['seconds']:.1f} |")
    lines += ["", "## Effect of each option", "",
              "Change in EX points when only this option changes, averaged over matched runs.", "",
              "| Change | Within | Pairs | Points | 95% interval | |",
              "| --- | --- | ---: | ---: | --- | --- |"]
    for factor, values in FACTORS.items():
        for value in values[1:]:
            pairs = matched(runs, factor, value)
            parts = [("all", pairs)]
            if factor != "agent" and len({a["setup"][0] for a, _ in pairs}) > 1:
                parts += [(agent, [p for p in pairs if p[0]["setup"][0] == agent]) for agent in FACTORS["agent"]]
            for within, some in parts:
                if some:
                    mean, low, high = effect(some)
                    clear = "" if low <= 0 <= high else ("better" if mean > 0 else "worse")
                    lines.append(f"| {factor}: {values[0]} → {value} | {within} | {len(some)} "
                                 f"| {mean:+.2f} | {low:+.2f} to {high:+.2f} | {clear} |")
    lines += ["", "\"better\" and \"worse\" mean that the interval excludes zero. With many comparisons, about one in "
              "twenty does so by chance. The interval covers the choice of questions; the SD column shows how much "
              "repeated runs differ."]
    if min(len(g) for g in groups.values()) < 3:
        lines.append("Some setups have fewer than 3 runs, so run-to-run variation is poorly known.")
    if any(r["setup"][1] == "gold" for r in runs):
        lines.append("learn=gold sees reference queries after answering: an upper bound, not a leaderboard score.")
    if remarks:
        lines += ["", "Left out:", *(f"- {r}" for r in remarks)]
    if csv_path:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["run", *FACTORS, "seed", "ex"])
            for run in sorted(runs, key=lambda r: r["name"]):
                writer.writerow([run["name"], *run["setup"], run["seed"], round(_accuracy(run), 4)])
    return "\n".join(lines)
