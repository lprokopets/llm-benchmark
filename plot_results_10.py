#!/usr/bin/env python3
"""Top-10 variant of plot_results.py — plots only the 10 best models (by score,
then speed) so the crowded top-right cluster is legible.

Passes through --results / --since / --out; defaults --out to results_scatter_10.html
(so it won't overwrite the full plot).

Usage: .venv/bin/python plot_results_10.py
"""
import sys

from plot_results import main

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--out" not in args and "-o" not in args:
        args += ["--out", "results_scatter_10.html"]
    sys.argv = [sys.argv[0], "--top", "10"] + args
    main()
