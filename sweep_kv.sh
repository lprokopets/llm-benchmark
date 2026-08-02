#!/usr/bin/env bash
# kv-bits sweep on a non-QAT leader (gemma-4-12b-it-4bit) — the one mlx_vlm param with real
# decode-speed potential (lower KV bits = less memory traffic as the cache grows on long gens).
# Plain-AR (no drafter) to isolate the kv effect on target decode. Inert on QAT targets.
set -u
cd "$(dirname "$0")"
LOG=/tmp/sweep_kv.log
: > "$LOG"
T=mlx-community/gemma-4-12B-it-4bit

run() {  # label port kv-bits
  local label="$1" port="$2" kvb="$3"
  echo "===== $label (kv-bits $kvb) =====" | tee -a "$LOG"
  python3 micro_bench.py --label "$label" --target "$T" --port "$port" \
    --long --max-tokens 2048 --kv-bits "$kvb" --kv-quant-scheme turboquant 2>&1 | tee -a "$LOG"
  echo | tee -a "$LOG"
}

run "12b-kv35-baseline" 8201 3.5
run "12b-kv25"           8202 2.5
run "12b-kv40"           8203 4.0

echo "KV SWEEP DONE" | tee -a "$LOG"
