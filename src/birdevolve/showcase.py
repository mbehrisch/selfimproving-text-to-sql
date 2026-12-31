"""The failure matrix and the growth report, as self-contained HTML pages and as text."""
from __future__ import annotations

from html import escape

from .matrix import ANY, BINS, MODES

VERDICTS = {"improves": "▼ reliably fewer", "worsens": "▲ reliably more", "not shown": "– not shown",
            "too few": "· too few cases"}

STYLE = """
.viz { color-scheme: light; --surface:#fff; --plane:#f9f9f9; --ink:#191919; --ink2:#666; --grid:#e7e7e7;
  --axis:#c2c2c2; --mid:#efefef; --less:#257de0; --more:#dc3c3d; --new:#257de0; --base:#8a8a8a; }
@media (prefers-color-scheme: dark) { .viz { color-scheme: dark; --surface:#191919; --plane:#0b0b0b;
  --ink:#efefef; --ink2:#9c9c9c; --grid:#303030; --axis:#474747; --mid:#383838; --less:#338ced;
  --more:#dc3c3d; --new:#338ced; --base:#8f8f8f; } }
body { margin:0; } .viz { background:var(--plane); color:var(--ink); padding:32px 24px; min-height:100vh;
  box-sizing:border-box; font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1180px; margin:auto; } h1 { font-size:26px; line-height:1.25; margin:0 0 6px; }
h2 { font-size:18px; margin:0 0 4px; } p { margin:0 0 14px; max-width:75ch; } .sub { color:var(--ink2); }
section { background:var(--surface); border-radius:10px; padding:20px; margin:20px 0; }
.scroll { overflow-x:auto; } table { border-collapse:separate; border-spacing:2px; font-size:13px; }
th { font-weight:500; color:var(--ink2); text-align:left; padding:4px 8px; vertical-align:bottom; }
td { padding:6px 8px; text-align:right; font-variant-numeric:tabular-nums; border-radius:3px; white-space:nowrap; }
td.text { text-align:left; } th.num { text-align:right; } tr.total td, tr.total th { font-weight:650; color:var(--ink); }
.heat th.db { writing-mode:vertical-rl; transform:rotate(180deg); padding:8px 4px; white-space:nowrap; }
.heat td { min-width:38px; box-sizing:border-box; } .heat td.text { background:none; }
.key { display:flex; gap:18px; flex-wrap:wrap; align-items:center; color:var(--ink2); font-size:13px; margin:10px 0 0; }
.key i { display:inline-block; width:14px; height:14px; border-radius:3px; vertical-align:-2px; margin-right:6px; }
[data-tip]:hover, [data-tip]:focus-visible { outline:2px solid var(--ink); outline-offset:-1px; }
svg text { fill:var(--ink2); font-size:12px; } svg .name { fill:var(--ink); }
#tip { position:fixed; display:none; background:var(--ink); color:var(--surface); padding:6px 10px;
  border-radius:6px; font-size:13px; pointer-events:none; white-space:pre-line; max-width:280px; z-index:2; }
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


def _p(value: float | None) -> str:
    return "" if value is None else ("<0.001" if value < 0.001 else f"{value:.3f}")


def _table(head: list[str], rows: list[list], text_columns: int = 1) -> str:
    body = "".join("<tr>" + "".join(
        f"<td{' class=text' if i < text_columns else ''}>{escape(str(c))}</td>" for i, c in enumerate(row)) + "</tr>"
        for row in rows)
    return ("<div class=scroll><table><tr>" + "".join(
                f"<th{'' if i < text_columns else ' class=num'}>{escape(h)}</th>" for i, h in enumerate(head))
            + f"</tr>{body}</table></div>")


def _heat(data: dict) -> str:
    rows, databases = data["rows"], data["databases"]
    shown = [m for m in [ANY, *MODES] if rows[m]["events"]]
    top = max((abs(v) for m in shown for v in rows[m]["change"].values()), default=1) or 1

    def cell(value: float, tip: str) -> str:
        share = round(65 * min(1, abs(value) / top))
        pole = "less" if value < 0 else "more"
        return (f'<td tabindex=0 data-tip="{escape(tip)}" style="background:color-mix(in oklab,var(--{pole}) '
                f'{share}%,var(--mid))">{f"{value:+.0f}" if round(value) else 0}</td>')

    out = ["<div class=scroll><table class=heat><tr><th>Failure mode</th>"]
    out += [f"<th class=db>{escape(db)} ({data['questions'][db]})</th>" for db in databases]
    out += ["<th class=db>mean of databases</th><th>Databases<br>fewer / more</th><th>p</th><th>Verdict</th></tr>"]
    for mode in shown:
        r = rows[mode]
        out.append(f"<tr{' class=total' if mode == ANY else ''}><th>{escape(mode)}</th>")
        for db in databases:
            out.append(cell(r["change"][db], f"{mode}, {db}\nwithout learning: {r['base'][db]:.1f} per 100\n"
                                             f"with learning: {r['new'][db]:.1f} per 100"))
        out.append(cell(r["mean"], f"{mode}, mean of databases\nwithout learning: {r['mean_base']:.1f} per 100\n"
                                   f"with learning: {r['mean_new']:.1f} per 100"))
        out.append(f"<td>{r['fewer']} / {r['more']}</td><td>{_p(r['p_adjusted'])}</td>"
                   f"<td class=text>{VERDICTS[r['verdict']]}</td></tr>")
    out.append("</table></div><div class=key>"
               f'<span><i style="background:color-mix(in oklab,var(--less) 65%,var(--mid))"></i>{top:.0f} fewer per 100</span>'
               '<span><i style="background:var(--mid)"></i>no change</span>'
               f'<span><i style="background:color-mix(in oklab,var(--more) 65%,var(--mid))"></i>{top:.0f} more per 100</span></div>')
    return "".join(out)


def _curve(data: dict) -> str:
    points = data["points"]
    values = [p[k] for p in points for k in ("base", "new")]
    low, high = 10 * (min(values) // 10), 10 * (max(values) // 10 + 1)
    width, height, left, top = 720, 260, 44, 14
    x = [left + (i + 0.5) * width / BINS for i in range(BINS)]

    def y(v: float) -> float:
        return top + height * (high - v) / (high - low)

    out = [f'<div class=scroll><svg width={left + width + 130} height={top + height + 48} role=img '
           'aria-label="Accuracy with and without learning, by share of questions seen">']
    step = 10 if high - low > 20 else 5
    for tick in range(int(low), int(high) + 1, step):
        out.append(f'<line x1={left} x2={left + width} y1={y(tick):.1f} y2={y(tick):.1f} stroke="var(--grid)"/>'
                   f'<text x={left - 8} y={y(tick) + 4:.1f} text-anchor=end>{tick}%</text>')
    # Keep the two end labels apart when the lines finish close together.
    ends = {k: y(points[-1][k]) for k in ("base", "new")}
    gap = ends["base"] - ends["new"]
    if abs(gap) < 16:
        push = (16 - abs(gap)) / 2 * (1 if gap >= 0 else -1)
        ends = {"base": ends["base"] + push, "new": ends["new"] - push}
    for key, name in (("base", "without learning"), ("new", "with learning")):
        path = " ".join(f"{a:.1f},{y(p[key]):.1f}" for a, p in zip(x, points))
        out.append(f'<polyline points="{path}" fill=none stroke="var(--{key})" stroke-width=2 />')
        out += [f'<circle cx={a:.1f} cy={y(p[key]):.1f} r=4.5 fill="var(--{key})" stroke="var(--surface)" '
                'stroke-width=2 />' for a, p in zip(x, points)]
        out.append(f'<text class=name x={x[-1] + 12:.1f} y={ends[key] + 4:.1f}>{name}</text>')
    for i, p in enumerate(points):
        label = f"{100 * i // BINS}–{100 * (i + 1) // BINS}%"
        out.append(f'<text x={x[i]:.1f} y={top + height + 20} text-anchor=middle>{label}</text>'
                   f'<rect x={x[i] - width / BINS / 2:.1f} y={top} width={width / BINS} height={height} '
                   f'fill=transparent tabindex=0 data-tip="{label} of questions seen\nwith learning: {p["new"]:.1f}%\n'
                   f'without learning: {p["base"]:.1f}%\ndifference: {p["new"] - p["base"]:+.1f} points" />')
    out.append(f'<text x={left + width / 2} y={top + height + 42} text-anchor=middle>'
               "Share of its questions the memory has seen</text></svg></div>")
    return "".join(out) + _table(
        ["Questions seen", "Without learning", "With learning", "Difference", "Answers"],
        [[f"{100 * i // BINS}–{100 * (i + 1) // BINS}%", f"{p['base']:.1f}%", f"{p['new']:.1f}%",
          f"{p['new'] - p['base']:+.1f}", p["answers"]] for i, p in enumerate(points)])


def _headline(data: dict) -> str:
    rows = data["rows"]
    good = [m for m in MODES if rows[m]["verdict"] == "improves"]
    bad = [m for m in MODES if rows[m]["verdict"] == "worsens"]
    text = (f"Reliably fewer failures across databases: {', '.join(good)}." if good
            else "No failure mode improves reliably across databases yet.")
    return text + (f" Reliably more: {', '.join(bad)}." if bad else "")


def sections(r: dict) -> list[tuple[str, str, str]]:
    """(heading, explanation, HTML) for each part of the report that has data."""
    out = [("Which failures does learning reduce?",
            "Change in failures per 100 questions, with learning minus without. Columns are databases with their "
            "number of questions. The verdict asks whether the change holds across databases (sign-flip test, "
            "corrected for the number of failure modes).", _heat(r["failures"]))]
    if r["curve"]:
        c = r["curve"]
        out.append(("Does the advantage grow with experience?",
                    "Both arms answer the same questions, so the gap between the lines is the effect of learning. "
                    f"From the first to the second half it changes by {c['growth']:+.1f} points "
                    f"(mean of databases, p = {_p(c['p'])}).", _curve(c)))
    names = ["correct", *[m for m in MODES if any(m in key for key in r["flow"])]]
    out.append(("Are failures fixed, or replaced by others?",
                "Rows: outcome without learning. Columns: outcome of the same question with learning. "
                "Repeated runs also differ by chance.",
                _table(["Without \\ with", *names], [[a, *[r["flow"][a, b] or "" for b in names]] for a in names])))
    found = []
    for label, arm in (("without learning", "base"), ("with learning", "new")):
        for field, stage in (("columns_picked", "schema selection"), ("columns_used", "final query")):
            m = r["retrieval"][arm][field]
            if m:
                found += [[f"{stage}, {label}", level, *(f"{m[level][k]:.1f}" for k in ("precision", "recall", "f1")),
                           m["questions"]] for level in ("tables", "columns")]
    if found:
        out.append(("Does it find the right tables and columns?",
                    "Compared with the tables and columns the gold query reads, in percent. A correct query may use "
                    "others, so a value below 100 is not always a mistake.",
                    _table(["Stage", "Level", "Precision", "Recall", "F1", "Answers"], found, 2)))
        fields = [f for f in ("columns_picked", "columns_used") if r["retrieval"]["base"][f] and r["retrieval"]["new"][f]]
        if fields:
            a, b = (r["retrieval"][arm][fields[-1]]["by_db"] for arm in ("base", "new"))
            out.append(("Column F1 of the final query, by database", "In percent.",
                        _table(["Database", "Without learning", "With learning", "Change"],
                               [[db, f"{a[db]:.1f}", f"{b[db]:.1f}", f"{b[db] - a[db]:+.1f}"] for db in a if db in b])))
    n = r["noticing"]
    out.append(("Can the agent notice its mistakes without the gold query?",
                f"With learning, {n['noticed']} of {n['wrong']} wrong answers ended in an error or an empty result. "
                f"Taken as a detector of wrong answers: precision {n['precision']:.1f}%, recall {n['recall']:.1f}%.",
                _table(["Failure mode", "Noticeable", "All", "Share"],
                       [[m, a, b, f"{100 * a / b:.0f}%"] for m, (a, b) in n["by_mode"].items()])))
    if r.get("labels"):
        c = r["labels"]
        out.append(("How good are the failure labels themselves?",
                    f"Rules against a person's labels for {c['answers']} wrong answers, weighted to the full set of "
                    f"wrong answers: accuracy {c['accuracy']:.1f}%, Cohen's kappa {c['kappa']:.2f}.",
                    _table(["Failure mode", "Precision", "Recall", "F1"],
                           [[m, *(f"{s[k]:.1f}" for k in ("precision", "recall", "f1"))] for m, s in c["by_mode"].items()])
                    + "<p class=sub>Rows: rule. Columns: person. Unweighted counts.</p>"
                    + _table(["Rule \\ person", *c["labels"]],
                             [[a, *[c["matrix"][a, b] or "" for b in c["labels"]]] for a in c["labels"]])))
    return out


def _growth_headline(g: dict) -> str:
    t, first, last = g["trend"], g["accuracy"][0], g["accuracy"][-1]
    change = (f"Accuracy goes from {first:.1f}% without experience" if g["steps"][0] == 0 else
              f"Accuracy goes from {first:.1f}% after {g['steps'][0]} questions")
    change += f" to {last:.1f}% after {g['steps'][-1]}. "
    if t["p"] >= 0.05:
        return change + f"A trend across databases is not shown (p = {_p(t['p'])})."
    return change + (f"It {'rises' if t['slope'] > 0 else 'falls'} with experience across databases "
                     f"({t['up']} up, {t['down']} down, p {'' if t['p'] < 0.001 else '= '}{_p(t['p'])}).")


def _growth_chart(g: dict) -> str:
    steps, mean = g["steps"], g["accuracy"]
    values = [v for line in g["per_seed"].values() for v in line]
    low, high = 5 * (min(values) // 5), 5 * (max(values) // 5 + 1)
    width, height, left, top = 720, 260, 44, 14

    def x(step: int) -> float:
        return left + 20 + (width - 40) * (step - steps[0]) / (steps[-1] - steps[0])

    def y(v: float) -> float:
        return top + height * (high - v) / (high - low)

    out = [f'<div class=scroll><svg width={left + width + 60} height={top + height + 48} role=img '
           'aria-label="Accuracy by number of training questions">']
    tick = int(low)
    while tick <= high:
        out.append(f'<line x1={left} x2={left + width} y1={y(tick):.1f} y2={y(tick):.1f} stroke="var(--grid)"/>'
                   f'<text x={left - 8} y={y(tick) + 4:.1f} text-anchor=end>{tick}%</text>')
        tick += 5 if high - low <= 25 else 10
    if len(g["per_seed"]) > 1:
        for line in g["per_seed"].values():
            out.append('<polyline points="' + " ".join(f"{x(s):.1f},{y(v):.1f}" for s, v in zip(steps, line))
                       + '" fill=none stroke="var(--axis)" stroke-width=1.5 />')
    out.append('<polyline points="' + " ".join(f"{x(s):.1f},{y(v):.1f}" for s, v in zip(steps, mean))
               + '" fill=none stroke="var(--new)" stroke-width=2.5 />')
    for i, (s, v) in enumerate(zip(steps, mean)):
        seeds = "\n".join(f"seed {k}: {line[i]:.1f}%" for k, line in g["per_seed"].items())
        out.append(f'<circle cx={x(s):.1f} cy={y(v):.1f} r=5 fill="var(--new)" stroke="var(--surface)" stroke-width=2 />'
                   f'<rect x={x(s) - 16:.1f} y={top} width=32 height={height} fill=transparent tabindex=0 '
                   f'data-tip="after {s} questions: {v:.1f}%\n{escape(seeds)}" />'
                   f'<text x={x(s):.1f} y={top + height + 20} text-anchor=middle>{s}</text>')
    out.append(f'<text x={left + width / 2} y={top + height + 42} text-anchor=middle>'
               "Training questions learned from</text></svg></div>"
               '<div class=key><span><i style="background:var(--new)"></i>mean</span>')
    if len(g["per_seed"]) > 1:
        out.append('<span><i style="background:var(--axis)"></i>single learning runs</span>')
    return "".join(out) + "</div>"


def growth_html(g: dict, title: str, summary: str, notes: list[str]) -> str:
    steps = [str(s) for s in g["steps"]]
    failures = [[m, *(f"{v:.1f}" for v in r["rates"]), f"{r['down']} / {r['up']}", _p(r["p_adjusted"]),
                 VERDICTS[r["verdict"]]] for m, r in g["modes"].items()]
    parts = [
        ("Accuracy by experience",
         "The memory is frozen after a number of training questions and then tested. Every point uses the same "
         "test questions.", _growth_chart(g)),
        ("Which failures fade with experience?",
         "Failures per 100 test questions after learning from the given number of training questions. The verdict "
         "tests the trend across databases, corrected for the number of failure modes.",
         _table(["Failure mode", *steps, "Databases fewer / more", "p", "Verdict"], failures)),
        ("Accuracy by database", "In percent, by number of training questions.",
         _table(["Database", *steps, "Last minus first"],
                [[db, *(f"{v:.1f}" for v in line), f"{line[-1] - line[0]:+.1f}"] for db, line in g["by_db"].items()])),
    ]
    return page(title, _growth_headline(g), summary, parts, notes)


def growth_text(g: dict, summary: str, notes: list[str]) -> str:
    lines = [_growth_headline(g), summary, "", f"{'questions learned':<18}" + "".join(f"{s:>8}" for s in g["steps"]),
             f"{'accuracy %':<18}" + "".join(f"{v:8.1f}" for v in g["accuracy"]), "", "failures per 100:"]
    for mode, r in g["modes"].items():
        lines.append(f"{mode:<18}" + "".join(f"{v:8.1f}" for v in r["rates"]) + f"  {VERDICTS[r['verdict']]}")
    return "\n".join([*lines, "", *notes])


def html(r: dict, title: str) -> str:
    return page(title, _headline(r["failures"]), r["summary"], sections(r), r["notes"])


def page(title: str, headline: str, summary: str, parts: list[tuple[str, str, str]], remarks: list[str]) -> str:
    body = "".join(f"<section><h2>{escape(h)}</h2><p class=sub>{escape(t)}</p>{content}</section>"
                   for h, t, content in parts)
    notes = "".join(f"<p class=sub>{escape(n)}</p>" for n in remarks)
    return (f"<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'>"
            f"<title>{escape(title)}</title><style>{STYLE}</style><body class=viz><main><h1>{escape(title)}</h1>"
            f"<p>{escape(headline)}</p><p class=sub>{escape(summary)}</p>{body}{notes}</main>"
            f"<div id=tip role=status></div><script>{SCRIPT}</script></body></html>")


def text(r: dict) -> str:
    """Short version for the terminal."""
    lines = [_headline(r["failures"]), r["summary"], "",
             f"{'failure mode':<16}{'without':>9}{'with':>8}{'change':>8}{'fewer/more':>12}{'p':>8}  verdict",
             "(per 100 questions, mean of databases)"]
    for mode in [ANY, *MODES]:
        m = r["failures"]["rows"][mode]
        if m["events"]:
            count = f"{m['fewer']}/{m['more']}"
            lines.append(f"{mode:<16}{m['mean_base']:9.1f}{m['mean_new']:8.1f}{m['mean']:+8.1f}{count:>12}"
                         f"{_p(m['p_adjusted']):>8}  {VERDICTS[m['verdict']]}")
    return "\n".join(lines + ["", *r["notes"]])
