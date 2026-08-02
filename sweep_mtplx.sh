#!/usr/bin/env bash
# mtplx native-MTP sweep on the #1 leader's base (Qwen3.6-35B-A3B), untested until now.
# Clean A/B/C WITHIN mtplx: --no-mtp (plain-AR) vs depth-3 (default) vs depth-5 (tuned).
# Long gens (where MTP acceptance compounds). Wall-clock primary.
set -u
cd "$(dirname "$0")"
LOG=/tmp/sweep_mtplx.log
: > "$LOG"
M="Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed-FP16"

run() { local label="$1" port="$2"; shift 2
  echo "===== $label =====" | tee -a "$LOG"
  python3 micro_bench.py --backend mtplx --label "$label" --target "$M" --port "$port" \
    --long --max-tokens 2048 "$@" 2>&1 | tee -a "$LOG"
  echo | tee -a "$LOG"
}

run "35b-mtplx-nomtp"  8241 --no-mtp        # plain-AR baseline within mtplx
run "35b-mtplx-d3"     8242                  # default MTP depth 3
run "35b-mtplx-d5"     8243 --depth 5        # tuned: deeper speculation

echo "MTPLX SWEEP DONE" | tee -a "$LOG"
