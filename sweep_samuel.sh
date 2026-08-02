#!/usr/bin/env bash
# THE decisive test: samuelfaj 4-bit Qwen3.6-35B-A3B with built-in native MTP head (MoE).
# MoE is where MTP works (+7% on FP16 version). At 4-bit: does native MTP beat plain-AR
# (~70 tok/s) by the MTP margin → ~75 tok/s? mtplx --no-mtp vs --mtp, long gens, wall-clock.
set -u
cd "$(dirname "$0")"
LOG=/tmp/sweep_samuel.log
: > "$LOG"
T="$HOME/.cache/huggingface/hub/models--samuelfaj--Qwen3.6-35B-A3B-4bit-MTPLX-Optimized-Speed/snapshots/b01bccea504ebc2d7a8834258020740ac5659d1e"

run() { local label="$1" port="$2"; shift 2
  echo "===== $label =====" | tee -a "$LOG"
  python3 micro_bench.py --backend mtplx --label "$label" --target "$T" --port "$port" \
    --long --max-tokens 2048 "$@" 2>&1 | tee -a "$LOG"
  echo | tee -a "$LOG"
}

run "35b-a3b-4bit-nomtp" 8281 --force --no-mtp
run "35b-a3b-4bit-mtp"   8282 --force

echo "SAMUEL SWEEP DONE" | tee -a "$LOG"
