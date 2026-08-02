#!/usr/bin/env bash
# THE BUILD TEST: grafted TurboQuant + samuelfaj MTP head (Qwen3.6-35B-A3B).
# mtplx --no-mtp (TurboQuant plain baseline) vs MTP-on, long gens. Wall-clock primary.
# Compare to: serve-qwopus plain TurboQuant leader (70 tok/s) and samuelfaj-4bit (52).
set -u
cd "$(dirname "$0")"
LOG=/tmp/sweep_tq_mtp.log
: > "$LOG"
BUILD="$PWD/models/majentik/Qwen3.6-35B-A3B-TurboQuant-MTP"

run() { local label="$1" port="$2"; shift 2
  echo "===== $label =====" | tee -a "$LOG"
  python3 micro_bench.py --backend mtplx --label "$label" --target "$BUILD" --port "$port" \
    --long --max-tokens 2048 "$@" 2>&1 | tee -a "$LOG"
  echo | tee -a "$LOG"
}

run "tq-mtp-nomtp" 8301 --force --no-mtp
run "tq-mtp-mtp"   8302 --force

echo "TQ-MTP BUILD DONE" | tee -a "$LOG"
