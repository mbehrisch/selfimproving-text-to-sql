"""Statistics for the matrix and growth reports.

`base` are runs without learning, `new` runs with learning, on the same questions. The tests treat
databases as the units, so a large change in a single database is not significant.
"""
from __future__ import annotations

import itertools
import random
import statistics
from collections import Counter

from .failures import CATEGORIES, UNCLEAR, signal

MODES = [*CATEGORIES, UNCLEAR]
ANY = "any failure"
BINS = 5
MIN_EVENTS = 10  # do not test failure modes with fewer cases


def sign_flip(values: list[float]) -> float:
    """Two-sided sign-flip test for a mean of zero."""
    values = [v for v in values if abs(v) > 1e-12]
    if not values:
        return 1.0
    target = abs(sum(values)) - 1e-9
    if len(values) <= 14:
        draws = itertools.product((1, -1), repeat=len(values))
        hits, n = sum(abs(sum(s * v for s, v in zip(signs, values))) >= target for signs in draws), 2 ** len(values)
        return hits / n
    rng, n = random.Random(0), 20000
    hits = sum(abs(sum(v if rng.random() < 0.5 else -v for v in values)) >= target for _ in range(n))
    return (hits + 1) / (n + 1)


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values."""
    out, worst = {}, 0.0
    for i, (key, value) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        worst = max(worst, min(1.0, value * (len(p) - i)))
        out[key] = worst
    return out


def pair(base: list[dict], new: list[dict]) -> list[tuple[dict, dict]]:
    """Pair runs by seed. The seed sets the question order."""
    by_seed = {r["seed"]: r for r in base}
    if len(by_seed) != len(base) or len({r["seed"] for r in new}) != len(new):
        raise SystemExit("give one run per seed on each side")
    pairs = [(by_seed[r["seed"]], r) for r in new if r["seed"] in by_seed]
    if not pairs:
        raise SystemExit("no finished base and new run share a seed")
    return pairs


def _mode(record: dict) -> str | None:
    return None if record["correct"] else (record.get("category") or UNCLEAR)


def failure_matrix(pairs: list[tuple[dict, dict]]) -> dict:
    """Failures per 100 questions, by mode and database."""
    size, counts = Counter(), [Counter(), Counter()]
    for arms in pairs:
        for arm, run in enumerate(arms):
            for r in run["records"].values():
                size[arm, r["db_id"]] += 1
                if mode := _mode(r):
                    counts[arm][mode, r["db_id"]] += 1
                    counts[arm][ANY, r["db_id"]] += 1
    databases = sorted({db for _, db in size})
    rows = {}
    for mode in [ANY, *MODES]:
        base, new = ({db: 100 * counts[arm][mode, db] / size[arm, db] for db in databases} for arm in (0, 1))
        events = sum(counts[arm][mode, db] for arm in (0, 1) for db in databases)
        change = {db: new[db] - base[db] for db in databases}
        rows[mode] = {
            "base": base, "new": new, "change": change, "events": events,
            "mean_base": statistics.fmean(base.values()), "mean_new": statistics.fmean(new.values()),
            "mean": statistics.fmean(change.values()),
            "fewer": sum(v < 0 for v in change.values()), "more": sum(v > 0 for v in change.values()),
            "p": sign_flip(list(change.values())),
        }
    tested = holm({m: r["p"] for m, r in rows.items() if m != ANY and r["events"] >= MIN_EVENTS})
    tested[ANY] = rows[ANY]["p"]
    for mode, row in rows.items():
        row["p_adjusted"] = tested.get(mode)
        if mode not in tested:
            row["verdict"] = "too few"
        elif tested[mode] >= 0.05:
            row["verdict"] = "not shown"
        else:
            row["verdict"] = "improves" if row["mean"] < 0 else "worsens"
    return {"databases": databases, "questions": {db: size[0, db] // len(pairs) for db in databases}, "rows": rows}


def flow(pairs: list[tuple[dict, dict]]) -> Counter:
    """Count (outcome in base, outcome in new) per question."""
    out = Counter()
    for a, b in pairs:
        for q, r in a["records"].items():
            out[_mode(r) or "correct", _mode(b["records"][q]) or "correct"] += 1
    return out


def curve(pairs: list[tuple[dict, dict]]) -> dict | None:
    """Accuracy by share of questions seen, None if there are too few questions."""
    if any("position" not in r for _, b in pairs for r in b["records"].values()):
        return None
    cells, halves = [[[], []] for _ in range(BINS)], {}
    for a, b in pairs:
        for q, r in b["records"].items():
            at = r["position"] / r["shard_size"]
            base = a["records"][q]["correct"]
            for arm, value in enumerate((base, r["correct"])):
                cells[int(at * BINS)][arm].append(value)
            halves.setdefault(r["db_id"], ([], []))[at >= 0.5].append(r["correct"] - base)
    if any(not cell for bin_ in cells for cell in bin_):
        return None
    points = [{"base": 100 * statistics.fmean(c[0]), "new": 100 * statistics.fmean(c[1]), "answers": len(c[0])}
              for c in cells]
    growth = [100 * (statistics.fmean(late) - statistics.fmean(early))
              for early, late in halves.values() if early and late]
    return {"points": points, "growth": statistics.fmean(growth) if growth else 0.0, "p": sign_flip(growth)}


def growth(runs: list[dict]) -> dict:
    """Accuracy and failure modes by checkpoint.

    The trend is the slope per database over the rank of the checkpoints (0, 1, 2, ...), since the
    steps between them are uneven.
    """
    grid = {(r["seed"], r["config"]["checkpoint"]): r for r in runs}
    if len(grid) != len(runs):
        raise SystemExit("two runs share a seed and a checkpoint")
    steps = sorted({c for _, c in grid})
    seeds = [s for s in dict.fromkeys(s for s, _ in grid) if all((s, c) in grid for c in steps)]
    left_out = [f"seed {s}: not all checkpoints are tested" for s in dict.fromkeys(s for s, _ in grid)
                if s not in seeds]
    if len(steps) < 2 or not seeds:
        raise SystemExit("needs at least two checkpoints and one seed that has all of them")
    databases = sorted({r["db_id"] for r in grid[seeds[0], steps[0]]["records"].values()})
    middle = (len(steps) - 1) / 2
    spread = sum((i - middle) ** 2 for i in range(len(steps)))

    def rates(hit) -> tuple[dict, list[float], int]:
        """Percent of records with hit(record), per database and checkpoint."""
        by_db = {db: [] for db in databases}
        overall, events = [], 0
        for c in steps:
            records = [r for s in seeds for r in grid[s, c]["records"].values()]
            events += sum(map(hit, records))
            overall.append(100 * statistics.fmean(map(hit, records)))
            for db in databases:
                by_db[db].append(100 * statistics.fmean(hit(r) for r in records if r["db_id"] == db))
        return by_db, overall, events

    def trend(by_db: dict) -> dict:
        slopes = [sum((i - middle) * v for i, v in enumerate(values)) / spread for values in by_db.values()]
        return {"slope": statistics.fmean(slopes), "p": sign_flip(slopes),
                "up": sum(v > 1e-9 for v in slopes), "down": sum(v < -1e-9 for v in slopes)}

    by_db, overall, _ = rates(lambda r: bool(r["correct"]))
    per_seed = {s: [100 * statistics.fmean(bool(r["correct"]) for r in grid[s, c]["records"].values())
                    for c in steps] for s in seeds}
    modes = {}
    for mode in MODES:
        mode_db, rate, events = rates(lambda r, mode=mode: _mode(r) == mode)
        if events:
            modes[mode] = {"rates": rate, "events": events, **trend(mode_db)}
    adjusted = holm({m: r["p"] for m, r in modes.items() if r["events"] >= MIN_EVENTS})
    for mode, r in modes.items():
        r["p_adjusted"] = adjusted.get(mode)
        r["verdict"] = ("too few" if mode not in adjusted else "not shown" if adjusted[mode] >= 0.05
                        else "improves" if r["slope"] < 0 else "worsens")
    return {"steps": steps, "seeds": len(seeds), "databases": databases, "left_out": left_out,
            "questions": len(grid[seeds[0], steps[0]]["records"]), "accuracy": overall,
            "per_seed": per_seed, "by_db": by_db, "trend": trend(by_db), "modes": modes}


def _items(columns: dict | None, level: str) -> set:
    columns = columns or {}
    if level == "tables":
        return {t.lower() for t in columns}
    return {(t.lower(), c.lower()) for t, names in columns.items() for c in names}


def scores(tp: float, predicted: float, actual: float) -> dict:
    precision, recall = tp / predicted if predicted else 0.0, tp / actual if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": 100 * precision, "recall": 100 * recall, "f1": 100 * f1}


def retrieval(runs: list[dict], field: str) -> dict | None:
    """Precision and recall of tables and columns, compared with the gold query.

    field: columns_picked (schema selection) or columns_used (final query).
    """
    records = [r for run in runs for r in run["records"].values() if r.get("columns_needed") is not None]
    if field == "columns_picked":
        records = [r for r in records if r.get(field) is not None]
    if not records:
        return None
    out = {"questions": len(records), "by_db": {}}

    def measure(some: list[dict], level: str) -> dict:
        sets = [(_items(r.get(field), level), _items(r["columns_needed"], level)) for r in some]
        return scores(sum(len(a & b) for a, b in sets), sum(len(a) for a, _ in sets), sum(len(b) for _, b in sets))

    for level in ("tables", "columns"):
        out[level] = measure(records, level)
    for db in sorted({r["db_id"] for r in records}):
        out["by_db"][db] = measure([r for r in records if r["db_id"] == db], "columns")["f1"]
    return out


def noticing(runs: list[dict]) -> dict:
    """Errors and empty results as a detector for wrong answers."""
    records = [r for run in runs for r in run["records"].values()]
    noticed = [r for r in records if signal(r["trace"][-1:]) is not None]
    wrong = [r for r in records if not r["correct"]]
    hits = [r for r in noticed if not r["correct"]]
    by_mode = {}
    for mode in MODES:
        some = [r for r in wrong if _mode(r) == mode]
        if some:
            by_mode[mode] = (sum(signal(r["trace"][-1:]) is not None for r in some), len(some))
    return {**scores(len(hits), len(noticed), len(wrong)), "wrong": len(wrong), "noticed": len(hits),
            "by_mode": by_mode}


def classification(pairs: list[tuple[str, str]], weights: dict[str, float]) -> dict:
    """Compare (rule label, manual label) pairs.

    The sample is stratified by rule label, the weights correct for that.
    """
    matrix = Counter()
    for rule, person in pairs:
        matrix[rule, person] += weights[rule]
    total, labels = sum(matrix.values()), sorted({x for key in matrix for x in key})
    by_rule = {x: sum(matrix[x, y] for y in labels) for x in labels}
    by_person = {x: sum(matrix[y, x] for y in labels) for x in labels}
    agree = sum(matrix[x, x] for x in labels) / total
    chance = sum(by_rule[x] * by_person[x] for x in labels) / total ** 2
    return {
        "answers": len(pairs), "accuracy": 100 * agree, "labels": labels, "matrix": Counter(pairs),
        "kappa": (agree - chance) / (1 - chance) if chance < 1 else 1.0,
        "by_mode": {x: scores(matrix[x, x], by_rule[x], by_person[x]) for x in labels},
    }
