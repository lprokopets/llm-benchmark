#!/usr/bin/env python3
"""Cloud-vs-local scatter → self-contained HTML (inline SVG, no deps).

Plots the top cloud (OpenRouter) models against the top local (Mac Studio)
models: score % (y) vs total wall-clock (x, REVERSED so fastest is on the
right), one numbered point per model, with median quadrant lines and a grouped
numbered legend. Cloud = orange diamond, local = green circle.

Usage:
  .venv/bin/python plot_cloud_vs_local.py [--results results] [--since 2026-06-28]
      [--top-local 8] [--cloud deepseek-v4-flash,gemini-3.1-flash-lite,nemotron-3-nano-omni]
      [--out results_cloud_vs_local.html]
"""
import argparse
import math
import statistics
from html import escape

from plot_results import collect, _nice_ticks, legend_badge

CLOUD_COLOR = "#ea580c"   # orange — cloud (OpenRouter)
LOCAL_HUE = 130           # green — local (Mac Studio), lightened by score


def _local_color(score_pct, ymin, ymax):
    t = max(0.0, min(1.0, (score_pct - ymin) / (ymax - ymin))) if ymax > ymin else 1.0
    return f"hsl({LOCAL_HUE},55%,{int(38 + 16 * t)}%)"


def build_html(rows, since, n_cloud, n_local):
    W, H = 1040, 600
    L, R, T, B = 66, 34, 46, 54
    pw, ph = W - L - R, H - T - B

    if not rows:
        body = (f'<p style="font-family:sans-serif">No models to plot '
                f'(need results with a run on/after {since}).</p>')
        return ("<!doctype html><html><head><meta charset='utf-8'>"
                "<title>cloud vs local</title></head>"
                f"<body>{body}</body></html>")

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

    svg = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' "
           f"font-family='sans-serif' style='width:100%;max-width:{W}px;height:auto'>"]
    svg.append(f"<rect width='{W}' height='{H}' fill='#ffffff'/>")

    svg.append(f"<text x='{W/2:.0f}' y='20' text-anchor='middle' font-size='15' "
               f"font-weight='bold'>Cloud vs Local — score vs wall-clock "
               f"<tspan fill='#888' font-weight='normal'>({n_cloud} cloud · {n_local} local; "
               f"runs ≥ {since}; fastest on the right)</tspan></text>")
    svg.append(f"<text x='{L+pw/2:.0f}' y='{H-12:.0f}' text-anchor='middle' font-size='12' "
               f"fill='#444'>Wall-clock (min)  —  fastest →</text>")
    svg.append(f"<text transform='translate(16,{T+ph/2:.0f}) rotate(-90)' text-anchor='middle' "
               f"font-size='12' fill='#444'>Score (%)</text>")

    for s in _nice_ticks(ymin, ymax, 5):
        y = sy(s)
        svg.append(f"<line x1='{L}' y1='{y:.1f}' x2='{L+pw}' y2='{y:.1f}' stroke='#eee'/>")
        svg.append(f"<text x='{L-8}' y='{y+4:.1f}' text-anchor='end' font-size='11' fill='#666'>{s:.0f}</text>")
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
    svg.append(f"<line x1='{L}' y1='{sy(med_s):.1f}' x2='{L+pw}' y2='{sy(med_s):.1f}' "
               f"stroke='#bbb' stroke-dasharray='5 4'/>")
    svg.append(f"<text x='{L+pw-6:.0f}' y='{T+15:.0f}' text-anchor='end' font-size='11' "
               f"font-weight='bold' fill='#2a7'>fast + accurate</text>")

    # cloud = diamond (orange), local = circle (green, score-shaded)
    for r in rows:
        x, y = sx(r["wall_min"]), sy(r["score_pct"])
        tip = f"{r['name']}\\n{r['score_pct']:.1f}%  ·  {r['wall_min']:.1f}m  ·  {r['latest']}\\n{'cloud (OpenRouter)' if r['cloud'] else 'local (Mac Studio)'}"
        if r["cloud"]:
            svg.append(f"<g><polygon points='{x:.1f},{y-15:.1f} {x+15:.1f},{y:.1f} "
                       f"{x:.1f},{y+15:.1f} {x-15:.1f},{y:.1f}' fill='{CLOUD_COLOR}' "
                       f"stroke='#fff' stroke-width='1.5'><title>{escape(tip)}</title></polygon>"
                       f"<text x='{x:.1f}' y='{y+4:.1f}' text-anchor='middle' font-size='11' "
                       f"font-weight='bold' fill='#fff'>{r['n']}</text></g>")
        else:
            c = _local_color(r["score_pct"], ymin, ymax)
            svg.append(f"<g><circle cx='{x:.1f}' cy='{y:.1f}' r='13' fill='{c}' "
                       f"stroke='#fff' stroke-width='1.5'><title>{escape(tip)}</title></circle>"
                       f"<text x='{x:.1f}' y='{y+4:.1f}' text-anchor='middle' font-size='11' "
                       f"font-weight='bold' fill='#fff'>{r['n']}</text></g>")
    svg.append("</svg>")

    def badge(r):
        if r["cloud"]:
            c, kind = CLOUD_COLOR, "cloud"
        else:
            c, kind = _local_color(r["score_pct"], ymin, ymax), "local"
        return (f"<span style='display:inline-flex;align-items:center;gap:6px;white-space:nowrap'>"
                f"{legend_badge(r['n'], c, kind)}"
                f"<span>{escape(r['name'])} — {r['score_pct']:.0f}% · "
                f"{r['wall_min']:.1f}m · {r['latest']}</span></span>")

    cloud_rows = [r for r in rows if r["cloud"]]
    local_rows = [r for r in rows if not r["cloud"]]
    legend = (f"<div style='font-family:sans-serif;font-size:12px;margin-top:10px;max-width:{W}px'>"
              f"<div style='font-weight:bold;color:#ea580c;margin:8px 0 4px'>☁ Cloud (OpenRouter)</div>"
              f"<div style='display:flex;flex-wrap:wrap;gap:6px 22px;'>{ ''.join(badge(r) for r in cloud_rows) }</div>"
              f"<div style='font-weight:bold;color:#2f8f46;margin:12px 0 4px'>🖥 Local (Mac Studio)</div>"
              f"<div style='display:flex;flex-wrap:wrap;gap:6px 22px;'>{ ''.join(badge(r) for r in local_rows) }</div>"
              f"<div style='font-size:11px;color:#666;margin-top:10px'>"
              f"◆ diamond = cloud &nbsp;&nbsp; ● circle = local (green darkens with lower score)</div></div>")

    return ("<!doctype html><html><head><meta charset='utf-8'>"
            "<title>Cloud vs Local</title></head><body "
            "style='margin:18px;font-family:sans-serif'>"
            + "".join(svg) + legend + "</body></html>")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--since", default="2026-06-28")
    ap.add_argument("--top-local", type=int, default=8,
                    help="how many top local models (by score then speed) to include")
    ap.add_argument("--cloud", default="gemini-3.5-flash,deepseek-v4-flash,glm-5.2,gemini-3.1-flash-lite,nemotron-3-nano-omni",
                    help="comma-separated cloud model names to include")
    ap.add_argument("--out", default="results_cloud_vs_local.html")
    args = ap.parse_args()

    cloud_names = {c.strip() for c in args.cloud.split(",") if c.strip()}
    all_rows = collect(args.results, args.since)

    local = [r for r in all_rows if r["name"] not in cloud_names][:args.top_local]
    cloud = [r for r in all_rows if r["name"] in cloud_names]
    missing = cloud_names - {r["name"] for r in cloud}
    if missing:
        print(f"[warn] cloud models with no results (ignored): {sorted(missing)}")

    # merge + re-rank by score then speed; tag cloud/local
    merged = local + cloud
    merged.sort(key=lambda r: (-r["score_pct"], r["wall_min"]))
    for i, r in enumerate(merged, 1):
        r["n"] = i
        r["cloud"] = r["name"] in cloud_names

    html_doc = build_html(merged, args.since, len(cloud), len(local))
    with open(args.out, "w") as f:
        f.write(html_doc)
    print(f"wrote {args.out} — {len(cloud)} cloud + {len(local)} local models "
          f"(runs on/after {args.since}); ranked best→worst by score then speed.")


if __name__ == "__main__":
    main()
