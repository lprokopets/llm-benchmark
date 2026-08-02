#!/usr/bin/env bash
# gemma-4-31B-it native MTP via mtplx (Youssofal/Gemma4-MTPLX-Optimized-Speed pair).
# Model card claims 98% acceptance, ~44 tok/s vs ~19 plain → potential 2.3x. Test it.
# mtplx --no-mtp (plain 31B) vs default native MTP, long gens. Wall-clock primary.
set -u
cd "$(dirname "$0")"
LOG=/tmp/sweep_gemma31_mtplx.log
: > "$LOG"
T="$HOME/.cache/huggingface/hub/models--Youssofal--Gemma4-MTPLX-Optimized-Speed/snapshots/c7704195c147459f22a297f6caa7a29a4f37c915"

run() { local label="$1" port="$2"; shift 2
  echo "===== $label =====" | tee -a "$LOG"
  python3 micro_bench.py --backend mtplx --label "$label" --target "$T" --port "$port" \
    --long --max-tokens 2048 "$@" 2>&1 | tee -a "$LOG"
  echo | tee -a "$LOG"
}

run "31b-mtplx-nomtp" 8271 --no-mtp
run "31b-mtplx-mtp"   8272

echo "GEMMA31 MTPLX DONE" | tee -a "$LOG"
