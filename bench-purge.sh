#!/usr/bin/env bash
# bench-purge.sh — llm-benchmark wrapper that purges memory (sudo) FIRST, so
# accumulated swap from prior model loads doesn't silently halve tok/s.
# (Measured: qwen36-35b-vlm 70 -> 35 tok/s under ~10 GB swap + <0.1 GB free.)
#
# Same args as `python -m llmbench`. The bench itself also prints a warning if
# pressure is high when it starts, but this purge prevents it outright.
#
# Usage:
#   ./bench-purge.sh test -m 2 -p all
#   ./bench-purge.sh test -m 41,42 -p all      # ThinkingCap twins
#   ./bench-purge.sh models
set -e
cd "$(dirname "$0")"
echo "Purging memory (sudo)…"
sudo purge
exec .venv/bin/python -m llmbench "$@"
