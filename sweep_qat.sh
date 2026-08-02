#!/usr/bin/env bash
# QAT-pair spec sweep: gemma-4-26B-QAT plain vs QAT-MTP (default / block-size 4 / 8).
# QAT-trained assistant has high acceptance, so block-size tuning MAY help here
# (unlike the non-QAT pairs, where acceptance was too low). Wall-clock primary.
set -u
cd "$(dirname "$0")"
LOG=/tmp/sweep_qat.log
: > "$LOG"
T="$PWD/models/mlx-community/gemma-4-26B-A4B-it-qat-4bit"
D="$PWD/models/mlx-community/gemma-4-26B-A4B-it-qat-assistant-4bit"

run() {  # label port [extra-args...]
  local label="$1" port="$2"; shift 2
  echo "===== $label =====" | tee -a "$LOG"
  python3 micro_bench.py --label "$label" --target "$T" --port "$port" --long --max-tokens 2048 "$@" 2>&1 | tee -a "$LOG"
  echo | tee -a "$LOG"
}

run "qat-plain"    8181
run "qat-mtp"      8182 --draft-model "$D" --draft-kind mtp --kv-bits 3.5 --kv-quant-scheme turboquant
run "qat-mtp-bs4"  8183 --draft-model "$D" --draft-kind mtp --draft-block-size 4 --kv-bits 3.5 --kv-quant-scheme turboquant
run "qat-mtp-bs8"  8184 --draft-model "$D" --draft-kind mtp --draft-block-size 8 --kv-bits 3.5 --kv-quant-scheme turboquant

echo "QAT SWEEP DONE" | tee -a "$LOG"
