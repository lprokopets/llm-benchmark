#!/usr/bin/env python3
"""Score-vs-wall-clock scatter → self-contained HTML (inline SVG, no deps).

Reads benchmark results and plots score % (y) vs total wall-clock (x, REVERSED
so the FASTEST models land on the RIGHT), one numbered point per model, with
median quadrant lines (the 2x2) and a numbered model list below the chart.

Filters: only models that (a) have results and (b) have a run on/after --since
(default 2026-06-28) are plotted.

Usage:
  .venv/bin/python plot_results.py [--results results] [--since 2026-06-28] [--out results_scatter.html]
"""
import argparse
import math
import statistics
from html import escape

import yaml

from llmbench.reporter import load_all_results

_DELETED_COLOR = "#9aa3ad"  # grey for models removed from the current config
CLOUD_COLOR = "#ea580c"     # orange for cloud (OpenRouter) models — matches plot_cloud_vs_local.py


def _active_names(config_path: str = "config.yaml"):
    """Names of models in the current config, or None if config can't be read
    (→ all points render as active, no differentiation)."""
    try:
        c = yaml.safe_load(open(config_path))
        return {m["name"] for m in c.get("models", [])}
    except Exception:
        return None


def _cloud_names(config_path: str = "config.yaml"):
    """Names of cloud (OpenRouter) models in the current config."""
    try:
        c = yaml.safe_load(open(config_path))
        return {m["name"] for m in c.get("models", []) if m.get("type") == "cloud"}
    except Exception:
        return set()


def legend_badge(n: int, color: str, kind: str) -> str:
    """Numbered HTML legend badge.
    kind: 'local' (circle), 'cloud' (orange diamond), 'removed' (grey square).
    The diamond keeps its number upright — only the background is rotated."""
    if kind == "cloud":
        return (f"<span style='display:inline-block;position:relative;width:20px;height:20px;vertical-align:middle'>"
                f"<span style='position:absolute;top:3px;left:3px;width:14px;height:14px;"
                f"transform:rotate(45deg);background:{color};border-radius:2px'></span>"
                f"<span style='position:absolute;top:0;left:0;width:20px;height:20px;display:flex;"
                f"align-items:center;justify-content:center;color:#fff;font-size:11px;"
                f"font-weight:bold'>{n}</span></span>")
    radius = "50%" if kind == "local" else "3px"
    return (f"<span style='display:inline-block;width:20px;height:20px;border-radius:{radius};"
            f"background:{color};color:#fff;text-align:center;line-height:20px;font-size:11px;"
            f"font-weight:bold;vertical-align:middle'>{n}</span>")


def collect(results_dir: str, since: str):
    """One row per model with results and a latest run on/after `since`."""
    data = load_all_results(results_dir)
    active = _active_names()
    cloud = _cloud_names()
    rows = []
    for name, prompts in data.items():
        total = len(prompts)  # ALL attempted (valid + errored); errored score 0
        valid = [d for d in prompts.values()
                 if d.get("elapsed", 0) > 0 and not d.get("error")]
        if not valid and not prompts:
            continue
        score = sum(d.get("score", 0) for d in prompts.values())
        maxs = total * 10  # denominator includes errored prompts (= 0 score)
        wall = sum(d.get("elapsed", 0) for d in valid)
        dates = [d.get("_run", "") for d in prompts.values() if d.get("_run")]
        latest = max(dates) if dates else ""
        if latest < since:
            continue
        rows.append({
            "name": name,
            "score_pct": (100.0 * score / maxs) if maxs else 0.0,
            "wall_min": wall / 60.0,
            "latest": latest,
            "active": True if active is None else (name in active),
            "cloud": name in cloud,
        })
    # rank: highest score first, ties broken by faster (lower) wall-clock
    rows.sort(key=lambda r: (-r["score_pct"], r["wall_min"]))
    for i, r in enumerate(rows, 1):
        r["n"] = i
    return rows


def _nice_ticks(lo, hi, n=5):
    if hi <= lo:
        return [lo]
    span = hi - lo
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    for mult in (1, 2, 5, 10):
        step = mag * mult
        if span / step <= n:
            break
    start = math.ceil(lo / step) * step
    out, t = [], start
    while t <= hi + 1e-9:
        out.append(round(t, 6))
        t += step
    return out


def build_html(rows, since):
    W, H = 1040, 600
    L, R, T, B = 66, 34, 46, 54
    pw, ph = W - L - R, H - T - B

    if not rows:
        body = (f'<p style="font-family:sans-serif">No models to plot '
                f'(need results with a run on/after {since}).</p>')
        return f"<!doctype html><html><head><meta charset='utf-8'>" \
               f"<title>score vs wall</title></head><body>{body}</body></html>"

    walls = [r["wall_min"] for r in rows]
    scores = [r["score_pct"] for r in rows]
    xmin, xmax = 0.0, max(walls) * 1.05
    ymin = max(0, (min(scores) // 5) * 5 - 5)
    ymax = 100.0
    med_w, med_s = statistics.median(walls), statistics.median(scores)

    def sx(w):  # reversed: low wall -> right (fastest on right)
        return L + (1 - (w - xmin) / (xmax - xmin)) * pw

    def sy(s):
        return T + (1 - (s - ymin) / (ymax - ymin)) * ph

    def color(s):
        t = max(0.0, min(1.0, (s - ymin) / (ymax - ymin)))
        return f"hsl({int(120 * t)},65%,42%)"

    svg = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' "
           f"font-family='sans-serif' style='width:100%;max-width:{W}px;height:auto'>"]
    svg.append(f"<rect width='{W}' height='{H}' fill='#ffffff'/>")

    # title + axis labels
    svg.append(f"<text x='{W/2:.0f}' y='20' text-anchor='middle' font-size='15' "
               f"font-weight='bold'>Score vs wall-clock "
               f"<tspan fill='#888' font-weight='normal'>({len(rows)} models, runs ≥ {since}; fastest on the right)</tspan></text>")
    svg.append(f"<text x='{L+pw/2:.0f}' y='{H-12:.0f}' text-anchor='middle' font-size='12' "
               f"fill='#444'>Wall-clock (min)  —  fastest →</text>")
    svg.append(f"<text transform='translate(16,{T+ph/2:.0f}) rotate(-90)' text-anchor='middle' "
               f"font-size='12' fill='#444'>Score (%)</text>")

    # y gridlines + ticks
    for s in _nice_ticks(ymin, ymax, 5):
        y = sy(s)
        svg.append(f"<line x1='{L}' y1='{y:.1f}' x2='{L+pw}' y2='{y:.1f}' stroke='#eee'/>")
        svg.append(f"<text x='{L-8}' y='{y+4:.1f}' text-anchor='end' font-size='11' fill='#666'>{s:.0f}</text>")

    # x gridlines + ticks
    for w in _nice_ticks(xmin, xmax, 6):
        if w == 0:
            continue
        x = sx(w)
        svg.append(f"<line x1='{x:.1f}' y1='{T}' x2='{x:.1f}' y2='{T+ph}' stroke='#f2f2f2'/>")
        svg.append(f"<text x='{x:.1f}' y='{T+ph+18:.0f}' text-anchor='middle' font-size='11' fill='#666'>{w:.0f}</text>")

    # axes
    svg.append(f"<line x1='{L}' y1='{T}' x2='{L}' y2='{T+ph}' stroke='#999'/>")
    svg.append(f"<line x1='{L}' y1='{T+ph}' x2='{L+pw}' y2='{T+ph}' stroke='#999'/>")

    # 2x2 quadrant lines (median wall vertical, median score horizontal)
    svg.append(f"<line x1='{sx(med_w):.1f}' y1='{T}' x2='{sx(med_w):.1f}' y2='{T+ph}' "
               f"stroke='#bbb' stroke-dasharray='5 4'/>")
    svg.append(f"<line x1='{L}' y1='{sy(med_s):.1f}' x2='{L+pw}' y2='{sy(med_s):.1f}' "
               f"stroke='#bbb' stroke-dasharray='5 4'/>")
    svg.append(f"<text x='{L+pw-6:.0f}' y='{T+15:.0f}' text-anchor='end' font-size='11' "
               f"font-weight='bold' fill='#2a7'>fast + accurate</text>")

    # points: local=circle(green, score-shaded), cloud=diamond(orange), removed=square(grey)
    for r in rows:
        x, y = sx(r["wall_min"]), sy(r["score_pct"])
        tip = f"{r['name']}\\n{r['score_pct']:.1f}%  ·  {r['wall_min']:.1f}m  ·  {r['latest']}\\n{'cloud (OpenRouter)' if r.get('cloud') else 'local'}"
        if not r["active"]:
            c = _DELETED_COLOR
            marker = (f"<rect x='{x-12:.1f}' y='{y-12:.1f}' width='24' height='24' rx='3' "
                      f"fill='{c}' stroke='#fff' stroke-width='1.5'><title>{escape(tip)}</title></rect>")
        elif r.get("cloud"):
            c = CLOUD_COLOR
            marker = (f"<polygon points='{x:.1f},{y-15:.1f} {x+15:.1f},{y:.1f} "
                      f"{x:.1f},{y+15:.1f} {x-15:.1f},{y:.1f}' fill='{c}' stroke='#fff' "
                      f"stroke-width='1.5'><title>{escape(tip)}</title></polygon>")
        else:
            c = color(r["score_pct"])
            marker = (f"<circle cx='{x:.1f}' cy='{y:.1f}' r='13' fill='{c}' "
                      f"stroke='#fff' stroke-width='1.5'><title>{escape(tip)}</title></circle>")
        svg.append(f"<g>{marker}<text x='{x:.1f}' y='{y+4:.1f}' text-anchor='middle' font-size='11' "
                   f"font-weight='bold' fill='#fff'>{r['n']}</text></g>")
    svg.append("</svg>")

    # legend: local=circle(green), cloud=diamond(orange)+(☁), removed=square(grey)+(removed)
    items = []
    for r in rows:
        if not r["active"]:
            c, kind = _DELETED_COLOR, "removed"
            name_style = "color:#888;font-style:italic;"
            suffix = " <span style='color:#b0b0b0'>(removed)</span>"
        elif r.get("cloud"):
            c, kind = CLOUD_COLOR, "cloud"
            name_style = ""
            suffix = " <span style='color:#ea580c'>☁</span>"
        else:
            c, kind = color(r["score_pct"]), "local"
            name_style = ""
            suffix = ""
        items.append(
            f"<span style='display:inline-flex;align-items:center;gap:6px;white-space:nowrap'>"
            f"{legend_badge(r['n'], c, kind)}"
            f"<span style='{name_style}'>{escape(r['name'])} — {r['score_pct']:.0f}% · "
            f"{r['wall_min']:.1f}m · {r['latest']}{suffix}</span></span>"
        )
    note = ("<div style='font-family:sans-serif;font-size:11px;color:#666;margin:10px 0 0 0'>"
            "&#9679; circle = local (on-device) &nbsp;&nbsp; ◆ diamond = cloud (OpenRouter) "
            "&nbsp;&nbsp;&nbsp; &#9643; square = removed from config (historical only)</div>")
    legend = (f"{note}<div style='display:flex;flex-wrap:wrap;gap:6px 22px;font-family:sans-serif;"
              f"font-size:12px;margin-top:8px;max-width:{W}px'>"
              + "".join(items) + "</div>")

    return ("<!doctype html><html><head><meta charset='utf-8'>"
            "<title>Score vs Wall-clock</title></head><body "
            "style='margin:18px;font-family:sans-serif'>"
            + "".join(svg) + legend + "</body></html>")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--since", default="2026-06-28",
                    help="only models whose latest run is on/after this date (YYYY-MM-DD)")
    ap.add_argument("--out", default="results_scatter.html")
    ap.add_argument("--top", type=int, default=0,
                    help="plot only the top N models (by score then speed); 0 = all")
    args = ap.parse_args()

    rows = collect(args.results, args.since)
    if args.top > 0:
        rows = [r for r in rows if r["active"]]   # top-N excludes removed models
        rows = rows[:args.top]
        for i, r in enumerate(rows, 1):
            r["n"] = i                              # re-number cleanly (1..N)
    html_doc = build_html(rows, args.since)
    with open(args.out, "w") as f:
        f.write(html_doc)
    scope = f"top {args.top}" if args.top else "all"
    print(f"wrote {args.out} — {len(rows)} models plotted ({scope}, "
          f"runs on/after {args.since}); ranked best→worst by score then speed.")


if __name__ == "__main__":
    main()
