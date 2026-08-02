#!/usr/bin/env bash
# gemma-4-31B-it + RedHatAI dflash variant (last untested item). plain-AR vs RedHatAI-dflash.
# (z-lab 31B dflash already exists in serve.sh; this tests the alternative RedHatAI drafter.)
set -u
cd "$(dirname "$0")"
LOG=/tmp/sweep_dflash31.log
: > "$LOG"
T=mlx-community/gemma-4-31b-it-4bit
D=RedHatAI/gemma-4-31B-it-speculator.dflash

run() { local label="$1" port="$2"; shift 2
  echo "===== $label =====" | tee -a "$LOG"
  python3 micro_bench.py --label "$label" --port "$port" --long --max-tokens 2048 "$@" 2>&1 | tee -a "$LOG"
  echo | tee -a "$LOG"
}

run "31b-plain"          8261 --backend mlx_vlm --target "$T"
run "31b-dflash-redhat"  8262 --backend dflash --target "$T" --draft-model "$D"

echo "DFLASH31 SWEEP DONE" | tee -a "$LOG"
