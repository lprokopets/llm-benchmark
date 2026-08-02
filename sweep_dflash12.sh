#!/usr/bin/env bash
# gemma-4-12B-it + DFlash (z-lab/gemma4-12B-it-DFlash) — the open question: non-QAT MTP did NOT
# help the 12B; does DFlash? plain-AR vs dflash, same target, long gens. Wall-clock primary.
set -u
cd "$(dirname "$0")"
LOG=/tmp/sweep_dflash12.log
: > "$LOG"
T=mlx-community/gemma-4-12B-it-4bit
D=z-lab/gemma4-12B-it-DFlash

run() { local label="$1" port="$2"; shift 2
  echo "===== $label =====" | tee -a "$LOG"
  python3 micro_bench.py --label "$label" --port "$port" --long --max-tokens 2048 "$@" 2>&1 | tee -a "$LOG"
  echo | tee -a "$LOG"
}

run "12b-plain"  8251 --backend mlx_vlm --target "$T"
run "12b-dflash" 8252 --backend dflash --target "$T" --draft-model "$D"

echo "DFLASH12 SWEEP DONE" | tee -a "$LOG"
