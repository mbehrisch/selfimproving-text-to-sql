"""HTML and text output of the matrix and growth reports."""
from __future__ import annotations

from html import escape

from .matrix import ANY, BINS, MODES

NAMES = {
    ANY: "all failures", "schema": "wrong table or column", "join": "wrong join",
    "value_filter": "wrong value or condition", "aggregation": "wrong aggregation",
    "calculation": "wrong calculation", "output": "wrong output columns or order",
    "interpretation": "question misread", "syntax": "invalid SQL", "timeout": "too slow",
    "no_answer": "no answer", "unclear": "other", "gold_wrong": "gold query is wrong", "correct": "correct",
}
VERDICTS = {"improves": "fewer", "worsens": "more", "not shown": "no clear change", "too few": "too few cases"}

# teal/brown is readable for colour-blind people
STYLE = """
:root { --ink:#1c1c1c; --soft:#5f5f5f; --rule:#c9c9c9; --hair:#e6e6e6; --less:#1f7a78; --more:#a8642a; }
body { margin:0; background:#fff; color:var(--ink); font:16px/1.5 "Source Sans 3","Segoe UI",Helvetica,Arial,sans-serif; }
main { max-width:960px; margin:0 auto; padding:56px 28px 80px; }
h1 { font-size:30px; line-height:1.2; font-weight:600; margin:0 0 10px; max-width:24em; }
h2 { font-size:19px; line-height:1.3; font-weight:600; margin:56px 0 14px; max-width:36em; }
p { margin:0; max-width:44em; } .caption { color:var(--soft); font-size:14px; margin-top:10px; }
.notes { margin-top:56px; padding-top:14px; border-top:1px solid var(--rule); }
.wide { overflow-x:auto; } .wide + .wide { margin-top:22px; }
table { border-collapse:collapse; font-size:14px; border-bottom:1px solid var(--ink); }
th { font-weight:400; color:var(--soft); text-align:right; padding:5px 10px; vertical-align:bottom; }
tr:first-child th { border-bottom:1px solid var(--ink); }
td { padding:5px 10px; text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
th.left, td.left { text-align:left; padding-left:0; color:var(--ink); white-space:nowrap; }
td.last { text-align:left; } .heat td.cell { width:36px; padding:5px 4px; text-align:center; } .heat td.end { padding-left:18px; }
.heat th.db { writing-mode:vertical-rl; transform:rotate(180deg); text-align:left; padding:6px 0; height:185px; white-space:nowrap; }
.heat tr.all td, .heat tr.all th { border-bottom:1px solid var(--rule); font-weight:600; }
[data-tip]:hover, [data-tip]:focus-visible { outline:1.5px solid var(--ink); outline-offset:-1px; }
svg text { fill:var(--soft); font-size:13px; } svg text.name { fill:var(--ink); }
#tip { position:fixed; display:none; background:#fff; border:1px solid var(--ink); padding:5px 9px;
  font-size:13px; line-height:1.4; pointer-events:none; white-space:pre-line; max-width:280px; }
"""

SCRIPT = """
const tip = document.getElementById('tip');
function show(el, x, y) { tip.textContent = el.dataset.tip; tip.style.display = 'block';
  tip.style.left = Math.min(x + 12, innerWidth - tip.offsetWidth - 8) + 'px';
  tip.style.top = Math.max(8, y - tip.offsetHeight - 12) + 'px'; }
document.addEventListener('mousemove', e => { const el = e.target.closest('[data-tip]');
  el ? show(el, e.clientX, e.clientY) : tip.style.display = 'none'; });
document.addEventListener('focusin', e => { const el = e.target.closest('[data-tip]');
  if (el) { const r = el.getBoundingClientRect(); show(el, r.left, r.top); } });
document.addEventListener('focusout', () => tip.style.display = 'none');
"""

Part = tuple[str, str, str]  # heading, figure, caption


def _p(value: float | None) -> str:
    return "" if value is None else ("<0.001" if value < 0.001 else f"{value:.3f}")


def _is(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _db(name: str) -> str:
    return name.replace("_", " ")


def _list(modes: list[str]) -> str:
    names = [NAMES[m] for m in modes]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


class Words(str):
    """Table cell with text, aligned left."""


def _table(head: list[str], rows: list[list], left: int = 1) -> str:
    def line(tag: str, cells: list) -> str:
        return "<tr>" + "".join(f"<{tag}{' class=left' if i < left else ' class=last' if isinstance(c, Words) else ''}>{escape(str(c))}</{tag}>"
                                for i, c in enumerate(cells)) + "</tr>"
    return f"<div class=wide><table>{line('th', head)}{''.join(line('td', r) for r in rows)}</table></div>"


def _heat(data: dict) -> str:
    rows = data["rows"]
    databases = sorted(data["databases"], key=lambda db: -data["questions"][db])
    shown = [ANY, *sorted((m for m in MODES if rows[m]["events"]), key=lambda m: -rows[m]["mean_base"])]
    top = max((abs(v) for m in shown for v in rows[m]["change"].values()), default=1) or 1

    def cell(value: float, tip: str) -> str:
        share = round(60 * min(1, abs(value) / top))
        shown_value = f"{value:+.0f}".replace("-", "\u2212") if round(value) else "0"
        return (f'<td class=cell tabindex=0 data-tip="{escape(tip)}" style="background:color-mix(in srgb,'
                f'var(--{"less" if value < 0 else "more"}) {share}%,#fff)">{shown_value}</td>')

    out = ["<div class=wide><table class=heat><tr><th class=left></th>"]
    out += [f"<th class=db>{escape(_db(db))} ({data['questions'][db]})</th>" for db in databases]
    out += ["<th class=db>mean</th><th>databases<br>down / up</th><th>p</th><th class=left></th></tr>"]
    for mode in shown:
        r = rows[mode]
        out.append(f"<tr{' class=all' if mode == ANY else ''}><td class=left>{NAMES[mode]}</td>")
        for db in databases:
            out.append(cell(r["change"][db], f"{NAMES[mode]}, {_db(db)}\n{r['base'][db]:.1f} per 100 without learning\n"
                                             f"{r['new'][db]:.1f} per 100 with learning"))
        out.append(cell(r["mean"], f"{NAMES[mode]}, mean of databases\n{r['mean_base']:.1f} per 100 without learning\n"
                                   f"{r['mean_new']:.1f} per 100 with learning"))
        out.append(f"<td class=end>{r['fewer']} / {r['more']}</td><td>{_p(r['p_adjusted'])}</td>"
                   f"<td class=left>{VERDICTS[r['verdict']]}</td></tr>")
    return "".join(out) + "</table></div>"


def _axis(low: float, high: float, left: int, width: int, y) -> list[str]:
    step, out, tick = (5 if high - low <= 25 else 10), [], int(low)
    while tick <= high:
        out.append(f'<line x1={left} x2={left + width} y1={y(tick):.1f} y2={y(tick):.1f} stroke="var(--hair)"/>'
                   f'<text x={left - 8} y={y(tick) + 4:.1f} text-anchor=end>{tick}</text>')
        tick += step
    return out


def _line(points: list[tuple[float, float]], colour: str, width: float) -> str:
    return ('<polyline points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in points)
            + f'" fill=none stroke="{colour}" stroke-width={width} />')


def _curve(data: dict) -> str:
    points = data["points"]
    values = [p[k] for p in points for k in ("base", "new")]
    low, high = 10 * (min(values) // 10), 10 * (max(values) // 10 + 1)
    width, height, left, top = 640, 250, 34, 34
    x = [left + (i + 0.5) * width / BINS for i in range(BINS)]

    def y(v: float) -> float:
        return top + height * (high - v) / (high - low)

    out = [f'<div class=wide><svg width={left + width + 130} height={top + height + 46} role=img '
           'aria-label="Accuracy with and without learning, by share of questions seen">'
           "<text x=0 y=12>Correct answers, %</text>", *_axis(low, high, left, width, y)]
    # keep the labels from overlapping
    ends = {k: y(points[-1][k]) for k in ("base", "new")}
    gap = ends["base"] - ends["new"]
    if abs(gap) < 16:
        push = (16 - abs(gap)) / 2 * (1 if gap >= 0 else -1)
        ends = {"base": ends["base"] + push, "new": ends["new"] - push}
    for key, name, colour in (("base", "without learning", "#8c8c8c"), ("new", "with learning", "var(--less)")):
        line = [(a, y(p[key])) for a, p in zip(x, points)]
        out.append(_line(line, colour, 2))
        out += [f'<circle cx={a:.1f} cy={b:.1f} r=4 fill="{colour}"/>' for a, b in line]
        out.append(f'<text class=name x={x[-1] + 12:.1f} y={ends[key] + 4:.1f}>{name}</text>')
    for i, p in enumerate(points):
        label = f"{100 * i // BINS} to {100 * (i + 1) // BINS}%"
        out.append(f'<text x={x[i]:.1f} y={top + height + 20} text-anchor=middle>{label}</text>'
                   f'<rect x={x[i] - width / BINS / 2:.1f} y={top} width={width / BINS} height={height} '
                   f'fill=transparent tabindex=0 data-tip="{p["new"]:.1f}% with learning\n{p["base"]:.1f}% without\n'
                   f'{p["answers"]} answers each" />')
    out.append(f'<text x={left + width / 2} y={top + height + 41} text-anchor=middle>'
               "Share of the questions seen so far</text></svg></div>")
    return "".join(out)


def _matrix_heading(data: dict) -> str:
    rows = data["rows"]
    good = [m for m in MODES if rows[m]["verdict"] == "improves"]
    bad = [m for m in MODES if rows[m]["verdict"] == "worsens"]
    if not good and not bad:
        return "No failure type changes clearly across databases"
    parts = ([f"Fewer failures with learning: {_list(good)}"] if good else []) + (
        [f"{'more' if good else 'More failures with learning'}: {_list(bad)}"] if bad else [])
    return "; ".join(parts)


def _title(r: dict) -> str:
    answers = sum(r["flow"].values())
    before = 100 * sum(n for (a, _), n in r["flow"].items() if a == "correct") / answers
    after = 100 * sum(n for (_, b), n in r["flow"].items() if b == "correct") / answers
    if r["failures"]["rows"][ANY]["verdict"] == "not shown":
        return f"Learning makes no clear difference: {after:.0f}% correct, against {before:.0f}% without it"
    return f"With learning, {after:.0f}% of answers are correct, {'up' if after > before else 'down'} from {before:.0f}%"


def sections(r: dict) -> list[Part]:
    """Heading, figure and caption of each part."""
    out = [(_matrix_heading(r["failures"]), _heat(r["failures"]),
            "Change in failures per 100 questions. Teal cells have fewer failures with learning, brown cells more. "
            "Number of questions in brackets. The p-values test whether the change holds across databases "
            "(sign-flip test); those for single failure types are corrected for testing several.")]
    if r["curve"]:
        c = r["curve"]
        grows = c["p"] < 0.05 and c["growth"] > 0
        heading = (f"The gain grows by {c['growth']:.0f} points between the first and second half" if grows
                   else "The gain does not clearly grow with the number of questions seen")
        out.append((heading, _curve(c), "Both lines are for the same questions. Change of the gap from the first to "
                    f"the second half: {c['growth']:+.1f} points, {_is(c['p'])}."))
    flow = r["flow"]
    failed = sum(n for (a, _), n in flow.items() if a != "correct")
    solved = sum(n for (a, b), n in flow.items() if a != "correct" and b == "correct")
    broken = sum(n for (a, b), n in flow.items() if a == "correct" and b != "correct")
    names = ["correct", *[m for m in MODES if any(m in key for key in flow)]]
    out.append((f"Of {failed} failures, {solved} are solved with learning; {broken} correct answers break",
                _table(["without learning", *(NAMES[n] for n in names)],
                       [[NAMES[a], *[flow[a, b] or "" for b in names]] for a in names]),
                "Rows give the result without learning, columns the result for the same question with learning. "
                "Some of these changes are chance, since the model varies between runs."))
    found, used = [], [r["retrieval"][arm]["columns_used"] for arm in ("base", "new")]
    for field, stage in (("columns_picked", "schema selection"), ("columns_used", "final query")):
        for label, arm in (("without", "base"), ("with", "new")):
            m = r["retrieval"][arm][field]
            if m:
                found += [[stage, level, label, *(f"{m[level][k]:.1f}" for k in ("precision", "recall", "f1"))]
                          for level in ("tables", "columns")]
    if found:
        figure = _table(["", "", "learning", "precision", "recall", "F1"], found, 3)
        heading = "Tables and columns found"
        if all(used):
            a, b = (u["columns"]["recall"] for u in used)
            heading = f"Queries read {b:.0f}% of the columns they need with learning, {a:.0f}% without"
            figure += _table(["column F1 by database", "without", "with", "change"],
                             [[_db(db), f"{f:.1f}", f"{used[1]['by_db'][db]:.1f}", f"{used[1]['by_db'][db] - f:+.1f}"]
                              for db, f in used[0]["by_db"].items() if db in used[1]["by_db"]])
        out.append((heading, figure, "In percent, measured against the tables and columns in the gold query. A correct "
                    "query can use different ones."))
    n = r["noticing"]
    out.append((f"{n['noticed']} of {n['wrong']} wrong answers end in an error or an empty result",
                _table(["", "error or empty", "all", "share"],
                       [[NAMES[m], a, b, f"{100 * a / b:.0f}%"] for m, (a, b) in n["by_mode"].items()]),
                "Without the gold query, the agent can notice only these. Used as a warning sign, an error or empty "
                f"result has a precision of {n['precision']:.0f}% and a recall of {n['recall']:.0f}%."))
    if r.get("labels"):
        c = r["labels"]
        out.append((f"The failure labels match a person's judgement for {c['accuracy']:.0f}% of wrong answers",
                    _table(["", "precision", "recall", "F1"],
                           [[NAMES[m], *(f"{s[k]:.1f}" for k in ("precision", "recall", "f1"))]
                            for m, s in c["by_mode"].items()])
                    + _table(["rule, by person's label", *(NAMES[x] for x in c["labels"])],
                             [[NAMES[a], *[c["matrix"][a, b] or "" for b in c["labels"]]] for a in c["labels"]]),
                    f"{c['answers']} answers labelled by hand, Cohen's kappa {c['kappa']:.2f}. Percentages are weighted "
                    "to all wrong answers; the lower table has plain counts."))
    return out


def _growth_title(g: dict) -> str:
    t, first, last = g["trend"], g["accuracy"][0], g["accuracy"][-1]
    if t["p"] >= 0.05:
        return f"No clear effect of experience: {first:.0f}% correct at the start, {last:.0f}% after {g['steps'][-1]} questions"
    return (f"After learning from {g['steps'][-1]} questions, accuracy {'rises' if t['slope'] > 0 else 'falls'} "
            f"from {first:.0f}% to {last:.0f}%")


def _growth_chart(g: dict) -> str:
    steps, mean = g["steps"], g["accuracy"]
    values = [v for line in g["per_seed"].values() for v in line]
    low, high = 5 * (min(values) // 5), 5 * (max(values) // 5 + 1)
    width, height, left, top = 680, 270, 34, 34

    def x(step: int) -> float:
        return left + 20 + (width - 40) * (step - steps[0]) / (steps[-1] - steps[0])

    def y(v: float) -> float:
        return top + height * (high - v) / (high - low)

    out = [f'<div class=wide><svg width={left + width + 60} height={top + height + 46} role=img '
           'aria-label="Accuracy by number of training questions"><text x=0 y=12>Correct answers, %</text>',
           *_axis(low, high, left, width, y)]
    if len(g["per_seed"]) > 1:
        out += [_line([(x(s), y(v)) for s, v in zip(steps, line)], "#bdbdbd", 1.2) for line in g["per_seed"].values()]
    out.append(_line([(x(s), y(v)) for s, v in zip(steps, mean)], "var(--less)", 2.5))
    for i, (s, v) in enumerate(zip(steps, mean)):
        runs = "\n".join(f"seed {k}: {line[i]:.1f}%" for k, line in g["per_seed"].items())
        out.append(f'<circle cx={x(s):.1f} cy={y(v):.1f} r=4.5 fill="var(--less)"/>'
                   f'<rect x={x(s) - 16:.1f} y={top} width=32 height={height} fill=transparent tabindex=0 '
                   f'data-tip="mean {v:.1f}%\n{escape(runs)}" />'
                   f'<text x={x(s):.1f} y={top + height + 20} text-anchor=middle>{s}</text>')
    out.append(f'<text class=name x={x(steps[-1]) + 12:.1f} y={y(mean[-1]) + 4:.1f}>{mean[-1]:.1f}</text>'
               f'<text x={left + width / 2} y={top + height + 41} text-anchor=middle>'
               "Training questions learned from</text></svg></div>")
    return "".join(out)


def growth_html(g: dict, title: str | None, summary: str, notes: list[str]) -> str:
    steps, t, modes = [str(s) for s in g["steps"]], g["trend"], g["modes"]
    good = [m for m, r in modes.items() if r["verdict"] == "improves"]
    order = sorted(modes, key=lambda m: -modes[m]["rates"][0])
    parts = [
        (f"Accuracy goes up in {t['up']} of {len(g['by_db'])} databases and down in {t['down']}", _growth_chart(g),
         f"Every point is measured on the same test questions. {'Grey lines are single learning runs. ' if g['seeds'] > 1 else ''}"
         f"Trend across databases: {_is(t['p'])}."),
        (f"Fewer failures with more experience: {_list(good)}" if good
         else "No failure type clearly decreases",
         _table(["", *steps, "databases down / up", "p", ""],
                [[NAMES[m], *(f"{v:.1f}" for v in modes[m]["rates"]), f"{modes[m]['down']} / {modes[m]['up']}",
                  _p(modes[m]["p_adjusted"]), Words(VERDICTS[modes[m]["verdict"]])] for m in order]),
         "Failures per 100 test questions, by number of training questions. The p-values test the trend across "
         "databases and are corrected for testing several types."),
        ("Accuracy per database",
         _table(["", *steps, "change"], [[_db(db), *(f"{v:.1f}" for v in line), f"{line[-1] - line[0]:+.1f}"]
                                         for db, line in g["by_db"].items()]),
         "In percent, by number of training questions."),
    ]
    return page(title or _growth_title(g), summary, parts, notes)


def growth_text(g: dict, summary: str, notes: list[str]) -> str:
    lines = [_growth_title(g), summary, "", f"{'questions learned':<30}" + "".join(f"{s:>8}" for s in g["steps"]),
             f"{'correct, %':<30}" + "".join(f"{v:8.1f}" for v in g["accuracy"]), "", "failures per 100"]
    for mode, r in g["modes"].items():
        lines.append(f"{NAMES[mode]:<30}" + "".join(f"{v:8.1f}" for v in r["rates"]) + f"  {VERDICTS[r['verdict']]}")
    return "\n".join([*lines, "", *notes])


def html(r: dict, title: str | None) -> str:
    return page(title or _title(r), r["summary"], sections(r), r["notes"])


def page(title: str, summary: str, parts: list[Part], remarks: list[str]) -> str:
    body = "".join(f"<h2>{escape(heading)}</h2>{figure}<p class=caption>{escape(caption)}</p>"
                   for heading, figure, caption in parts)
    notes = "".join(f"<p class=caption>{escape(n)}</p>" for n in remarks)
    return ("<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'>"
            f"<title>{escape(title)}</title><style>{STYLE}</style><body><main><h1>{escape(title)}</h1>"
            f"<p>{escape(summary)}</p>{body}{f'<div class=notes>{notes}</div>' if notes else ''}</main>"
            f"<div id=tip role=status></div><script>{SCRIPT}</script></body></html>")


def text(r: dict) -> str:
    """Terminal output."""
    lines = [_title(r), _matrix_heading(r["failures"]), r["summary"], "",
             f"{'failures per 100 questions':<30}{'without':>9}{'with':>8}{'change':>8}{'down/up':>10}{'p':>8}"]
    for mode in [ANY, *MODES]:
        m = r["failures"]["rows"][mode]
        if m["events"]:
            count = f"{m['fewer']}/{m['more']}"
            lines.append(f"{NAMES[mode]:<30}{m['mean_base']:9.1f}{m['mean_new']:8.1f}{m['mean']:+8.1f}{count:>10}"
                         f"{_p(m['p_adjusted']):>8}  {VERDICTS[m['verdict']]}")
    return "\n".join(lines + ["", *r["notes"]])
