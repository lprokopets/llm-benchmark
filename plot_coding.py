#!/usr/bin/env python3
"""Coding-score vs wall-clock scatter → self-contained HTML (inline SVG, no deps).

Coding quality % (y) vs total wall-clock (x, REVERSED so the FASTEST models land
on the RIGHT), one numbered point per model, with median quadrant lines and a
numbered legend. Coding % = sum of the 14 `coding*` prompts / 140.

Filters: only models with a full (>= --min-prompts) run on/after --since are
plotted (so wall-clock is comparable across models). Local = green circle,
cloud = orange diamond, removed-from-config = grey square.

Usage:
  .venv/bin/python plot_coding.py [--results results] [--since 2026-06-28] [--out results_coding.html]
"""
import argparse
import glob
import json
import os
import statistics
from html import escape

from plot_results import _nice_ticks, legend_badge, CLOUD_COLOR, _active_names, _cloud_names

LOCAL_HUE = 130


def _local_color(pct, ymin, ymax):
    t = max(0.0, min(1.0, (pct - ymin) / (ymax - ymin))) if ymax > ymin else 1.0
    return f"hsl({LOCAL_HUE},55%,{int(38 + 16 * t)}%)"


def collect(results_dir, since, min_prompts=75):
    """One row per model with a full latest run on/after `since`."""
    since_compact = since.replace("-", "")
    latest = {}
    for d in sorted(glob.glob(f"{results_dir}/quality_*")):
        date = os.path.basename(d).replace("quality_", "")[:8]
        for md in glob.glob(d + "/*"):
            latest[os.path.basename(md)] = (md, date)   # sorted → latest wins
    active = _active_names()
    cloud = _cloud_names()
    rows = []
    for m, (md, date) in latest.items():
        datas = {}
        for f in glob.glob(md + "/*.json"):
            j = json.load(open(f))
            pname = j.get("prompt") or os.path.basename(f)[:-5]   # filename is the prompt name
            datas[pname] = j
        if len(datas) < min_prompts:
            continue
        cod = [v for k, v in datas.items() if k.startswith("coding")]
        if not cod:
            continue
        cs = sum(v.get("score", 0) for v in cod)
        cm = len(cod) * 10
        wall = sum(v.get("elapsed", 0) for v in datas.values()) / 60.0
        if date < since_compact:
            continue
        rows.append({
            "name": m,
            "coding_pct": 100.0 * cs / cm if cm else 0.0,
            "wall_min": wall,
            "latest": date,
            "active": True if active is None else (m in active),
            "cloud": m in cloud,
        })
    # rank: highest coding first, ties broken by faster (lower) wall-clock
    rows.sort(key=lambda r: (-r["coding_pct"], r["wall_min"]))
    for i, r in enumerate(rows, 1):
        r["n"] = i
    return rows


def build_html(rows, since):
    W, H = 1040, 600
    L, R, T, B = 66, 34, 46, 54
    pw, ph = W - L - R, H - T - B

    if not rows:
        body = (f'<p style="font-family:sans-serif">No models to plot '
                f'(need full runs on/after {since}).</p>')
        return ("<!doctype html><html><head><meta charset='utf-8'>"
                "<title>coding vs wall</title></head>"
                f"<body>{body}</body></html>")

    walls = [r["wall_min"] for r in rows]
    codes = [r["coding_pct"] for r in rows]
    xmin, xmax = 0.0, max(walls) * 1.05
    ymin = max(85, (int(min(codes)) // 5) * 5)   # zoom: coding is high (94-100)
    ymax = 100.0
    med_w, med_c = statistics.median(walls), statistics.median(codes)

    def sx(w):
        return L + (1 - (w - xmin) / (xmax - xmin)) * pw

    def sy(c):
        return T + (1 - (c - ymin) / (ymax - ymin)) * ph

    svg = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' "
           f"font-family='sans-serif' style='width:100%;max-width:{W}px;height:auto'>"]
    svg.append(f"<rect width='{W}' height='{H}' fill='#ffffff'/>")
    svg.append(f"<text x='{W/2:.0f}' y='20' text-anchor='middle' font-size='15' "
               f"font-weight='bold'>Coding score vs wall-clock "
               f"<tspan fill='#888' font-weight='normal'>({len(rows)} models, runs ≥ {since}; "
               f"fastest on the right; coding = 14 prompts / 140)</tspan></text>")
    svg.append(f"<text x='{L+pw/2:.0f}' y='{H-12:.0f}' text-anchor='middle' font-size='12' "
               f"fill='#444'>Wall-clock (min)  —  fastest →</text>")
    svg.append(f"<text transform='translate(16,{T+ph/2:.0f}) rotate(-90)' text-anchor='middle' "
               f"font-size='12' fill='#444'>Coding (%)</text>")

    for c in _nice_ticks(ymin, ymax, 5):
        y = sy(c)
        svg.append(f"<line x1='{L}' y1='{y:.1f}' x2='{L+pw}' y2='{y:.1f}' stroke='#eee'/>")
        svg.append(f"<text x='{L-8}' y='{y+4:.1f}' text-anchor='end' font-size='11' fill='#666'>{c:.0f}</text>")
    for w in _nice_ticks(xmin, xmax, 6):
        if w == 0:
            continue
        x = sx(w)
        svg.append(f"<line x1='{x:.1f}' y1='{T}' x2='{x:.1f}' y2='{T+ph}' stroke='#f2f2f2'/>")
        svg.append(f"<text x='{x:.1f}' y='{T+ph+18:.0f}' text-anchor='middle' font-size='11' fill='#666'>{w:.0f}</text>")

    svg.append(f"<line x1='{L}' y1='{T}' x2='{L}' y2='{T+ph}' stroke='#999'/>")
    svg.append(f"<line x1='{L}' y1='{T+ph}' x2='{L+pw}' y2='{T+ph}' stroke='#999'/>")
    svg.append(f"<line x1='{sx(med_w):.1f}' y1='{T}' x2='{sx(med_w):.1f}' y2='{T+ph}' "
               f"stroke='#bbb' stroke-dasharray='5 4'/>")
    svg.append(f"<line x1='{L}' y1='{sy(med_c):.1f}' x2='{L+pw}' y2='{sy(med_c):.1f}' "
               f"stroke='#bbb' stroke-dasharray='5 4'/>")
    svg.append(f"<text x='{L+pw-6:.0f}' y='{T+15:.0f}' text-anchor='end' font-size='11' "
               f"font-weight='bold' fill='#2a7'>fast + flawless coding</text>")

    for r in rows:
        x, y = sx(r["wall_min"]), sy(r["coding_pct"])
        tip = (f"{r['name']}\\n{r['coding_pct']:.1f}% coding  ·  {r['wall_min']:.1f}m  ·  "
               f"{r['latest']}\\n{'cloud (OpenRouter)' if r['cloud'] else 'local (on-device)'}")
        if not r["active"]:
            svg.append(f"<g><rect x='{x-12:.1f}' y='{y-12:.1f}' width='24' height='24' rx='3' "
                       f"fill='#9aa3ad' stroke='#fff' stroke-width='1.5'><title>{escape(tip)}</title></rect>"
                       f"<text x='{x:.1f}' y='{y+4:.1f}' text-anchor='middle' font-size='11' "
                       f"font-weight='bold' fill='#fff'>{r['n']}</text></g>")
        elif r["cloud"]:
            svg.append(f"<g><polygon points='{x:.1f},{y-15:.1f} {x+15:.1f},{y:.1f} "
                       f"{x:.1f},{y+15:.1f} {x-15:.1f},{y:.1f}' fill='{CLOUD_COLOR}' stroke='#fff' "
                       f"stroke-width='1.5'><title>{escape(tip)}</title></polygon>"
                       f"<text x='{x:.1f}' y='{y+4:.1f}' text-anchor='middle' font-size='11' "
                       f"font-weight='bold' fill='#fff'>{r['n']}</text></g>")
        else:
            c = _local_color(r["coding_pct"], ymin, ymax)
            svg.append(f"<g><circle cx='{x:.1f}' cy='{y:.1f}' r='13' fill='{c}' "
                       f"stroke='#fff' stroke-width='1.5'><title>{escape(tip)}</title></circle>"
                       f"<text x='{x:.1f}' y='{y+4:.1f}' text-anchor='middle' font-size='11' "
                       f"font-weight='bold' fill='#fff'>{r['n']}</text></g>")
    svg.append("</svg>")

    items = []
    for r in rows:
        if not r["active"]:
            kind = "removed"
        elif r["cloud"]:
            kind = "cloud"
        else:
            kind = "local"
        c = ("#9aa3ad" if kind == "removed"
             else (CLOUD_COLOR if kind == "cloud" else _local_color(r["coding_pct"], ymin, ymax)))
        items.append(
            f"<span style='display:inline-flex;align-items:center;gap:6px;white-space:nowrap'>"
            f"{legend_badge(r['n'], c, kind)}"
            f"<span>{escape(r['name'])} — {r['coding_pct']:.0f}% · "
            f"{r['wall_min']:.1f}m · {r['latest']}</span></span>"
        )
    note = ("<div style='font-family:sans-serif;font-size:11px;color:#666;margin:10px 0 0 0'>"
            "● local &nbsp;&nbsp; ◆ cloud (OpenRouter) &nbsp;&nbsp; ▢ removed from config "
            "&nbsp;&nbsp;&nbsp; (y = coding % over 14 coding prompts; top-right = fast + flawless)</div>")
    legend = (f"{note}<div style='display:flex;flex-wrap:wrap;gap:6px 22px;font-family:sans-serif;"
              f"font-size:12px;margin-top:8px;max-width:{W}px'>"
              + "".join(items) + "</div>")

    return ("<!doctype html><html><head><meta charset='utf-8'>"
            "<title>Coding vs Wall-clock</title></head><body "
            "style='margin:18px;font-family:sans-serif'>"
            + "".join(svg) + legend + "</body></html>")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--since", default="2026-06-28",
                    help="only models whose latest run is on/after this date (YYYY-MM-DD)")
    ap.add_argument("--min-prompts", type=int, default=75,
                    help="minimum prompt count for a run to be plotted (wall comparability)")
    ap.add_argument("--out", default="results_coding.html")
    args = ap.parse_args()

    rows = collect(args.results, args.since, args.min_prompts)
    html_doc = build_html(rows, args.since)
    with open(args.out, "w") as f:
        f.write(html_doc)
    print(f"wrote {args.out} — {len(rows)} models plotted (coding % vs wall, "
          f"runs ≥ {args.since}, ≥ {args.min_prompts} prompts); ranked by coding then speed.")


if __name__ == "__main__":
    main()
