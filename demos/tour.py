"""All demos one after the other, and one page with what they found.

    python3 demos/tour.py                                    # on the board: a few minutes
    python3 demos/tour.py --simulate                         # on a PC, frames of 320 x 320: about five minutes
    python3 demos/tour.py --only race gate

First come the steps of the smoke test that need no weights, then the demos. Every demo states what must hold and checks it;
the program ends with 0 only if everything does. The page, build/demos/tour.html, holds its pictures and can be passed on.
"""
import base64
import html
import json
import os
import sys
import time

import gate
import live
import race
import smoke
import what_and_where
from common import Result, arguments, open_board

DEMOS = {                                                                         # name: (function, photograph)
    "race": (race.run, "desk"), "what_and_where": (what_and_where.run, "airport"), "gate": (gate.run, "desk"), "live": (live.run, "street")}

STYLE = """:root { --ink: #191919; --soft: #5c5c5c; --line: #dedede; --back: #ffffff; --ok: #007a5e; --bad: #b3261e; }
@media (prefers-color-scheme: dark) { :root { --ink: #ececec; --soft: #a5a5a5; --line: #3a3a3a; --back: #171717; --ok: #35c79b; --bad: #ff8a7a; } }
body { background: var(--back); color: var(--ink); font: 16px/1.5 system-ui, "Segoe UI", Roboto, "Liberation Sans", Arial, sans-serif; margin: 0; }
main { max-width: 960px; margin: 0 auto; padding: 32px 20px 60px; }
h1 { font-size: 26px; margin: 0 0 6px; } h2 { font-size: 19px; margin: 44px 0 4px; }
p { margin: 4px 0 12px; } .soft { color: var(--soft); }
img { max-width: 100%; margin-top: 12px; border-radius: 4px; background: white; }
table { border-collapse: collapse; margin: 12px 0; font-size: 15px; } .wide { overflow-x: auto; }
th, td { border-bottom: 1px solid var(--line); padding: 5px 14px 5px 0; text-align: left; vertical-align: top; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
ul { list-style: none; padding: 0; margin: 8px 0; } li { padding-left: 52px; text-indent: -52px; margin: 3px 0; }
b.ok, b.bad { display: inline-block; width: 52px; text-indent: 0; font-weight: 600; } .ok { color: var(--ok); } .bad { color: var(--bad); }"""


def attempt(name, board, size, out):
    """One demo; an exception is a failed check, and the others still run."""
    function, photo = DEMOS[name]
    t = time.perf_counter()
    try:
        result = function(board, photo, size, out)
    except Exception as problem:
        result = Result(name)
        result.check(f"runs to its end ({type(problem).__name__}: {problem})", False)
    result.name, result.seconds = name, time.perf_counter() - t
    return result


def verdict(ok):
    return f'<b class="{"ok" if ok else "bad"}">{"ok" if ok else "FAIL"}</b>'


def page(steps, results, facts):
    cell = lambda v, tag, k: f'<{tag}{"" if k == 0 else " class=n"}>{html.escape(str(v))}</{tag}>'
    checks = [ok for _, ok, *_ in steps] + [ok for r in results for _, ok in r.checks]
    where = "simulated overlay: Verilog in Verilator" if facts["simulated"] else "PYNQ-Z2"
    out = [f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'><title>Tour of the YOLOv8n accelerator</title><style>{STYLE}</style><main>",
           "<h1>Tour of the YOLOv8n accelerator</h1>",
           f'<p>{verdict(all(checks))} {sum(checks)} of {len(checks)} checks passed. <span class=soft>{where}, frames of {facts["size"]} x {facts["size"]}, {facts["date"].replace("T", " ")}</span></p>',
           "<h2>The hardware, step by step</h2><ul>", *(f"<li>{verdict(ok)} {html.escape(name)}: {html.escape(text)}</li>" for name, ok, text, _ in steps), "</ul>"]
    for r in results:
        out += [f"<h2>{html.escape(r.title)}</h2><p class=soft>{html.escape(r.text)}</p>"]
        if r.table:
            out += ["<div class=wide><table><tr>", *(cell(v, "th", k) for k, v in enumerate(r.table[0])), "</tr>",
                    *("<tr>" + "".join(cell(v, "td", k) for k, v in enumerate(row)) + "</tr>" for row in r.table[1:]), "</table></div>"]
        out += ["<ul>", *(f"<li>{verdict(ok)} {html.escape(text)}</li>" for text, ok in r.checks), "</ul>"]
        for p in r.pictures:
            kind = "jpeg" if p.suffix == ".jpg" else "png"
            out.append(f'<img alt="{html.escape(r.title)}" src="data:image/{kind};base64,{base64.b64encode(p.read_bytes()).decode()}">')
    out.append("<h2>Versions</h2><table>" + "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>" for k, v in facts.items()) + "</table></main></html>")
    return "\n".join(out)


def main():
    a = arguments(__doc__, only=dict(nargs="+", choices=list(DEMOS), help="some of the demos"))
    board = open_board()
    session = smoke.Session(board=board, hardware=True, size=a.size)
    steps = smoke.run(session)
    results = []
    if all(ok for _, ok, *_ in steps):
        for name in a.only or DEMOS:
            results.append(attempt(name, board, a.size, a.out))
            results[-1].show()
    facts = smoke.surroundings(session)
    checks = [ok for _, ok, *_ in steps] + [ok for r in results for _, ok in r.checks]
    (a.out / "tour.html").write_text(page(steps, results, facts))
    (a.out / "tour.json").write_text(json.dumps(dict(surroundings=facts, passed=all(checks), steps=[dict(name=n, passed=ok, text=t) for n, ok, t, _ in steps], demos=[
        dict(name=r.name, seconds=round(r.seconds, 1), checks=[dict(text=t, passed=ok) for t, ok in r.checks], table=r.table) for r in results]), indent=1) + "\n")
    print(f"\n{sum(checks)} of {len(checks)} checks passed -> {os.path.relpath(a.out / 'tour.html')}")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
