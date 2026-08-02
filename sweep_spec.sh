#!/usr/bin/env bash
# Spec-decode sweep: for each top model, run plain-AR vs spec-decode on the long prompt set
# and record WALL-CLOCK (primary) + tokens. Sequential (one server at a time, no GPU contention).
# Output appended to /tmp/sweep_spec.log. Reusable — add model blocks below.
set -u
cd "$(dirname "$0")"
LOG=/tmp/sweep_spec.log
PY=python3
: > "$LOG"   # truncate

run() {  # label port target [drafter-args...]
  local label="$1" port="$2" target="$3"; shift 3
  echo "===== $label =====" | tee -a "$LOG"
  $PY micro_bench.py --label "$label" --target "$target" --port "$port" --long --max-tokens 2048 "$@" 2>&1 | tee -a "$LOG"
  echo | tee -a "$LOG"
}

# ── Gemma-4-26B (A4B) + native MTP assistant ──
G26=mlx-community/gemma-4-26b-a4b-it-4bit
run "26b-plain"   8171 "$G26"
run "26b-mtp"     8172 "$G26" --draft-model mlx-community/gemma-4-26B-A4B-it-assistant-bf16 --draft-kind mtp

# ── Qwen3.6-27B + native MTP drafter (block_size 2) ──
Q27=mlx-community/Qwen3.6-27B-4bit
run "27b-plain"   8173 "$Q27"
run "27b-mtp"     8174 "$Q27" --draft-model "$PWD/models/mlx-community/Qwen3.6-27B-MTP-4bit" --draft-kind mtp --draft-block-size 2

echo "SWEEP DONE" | tee -a "$LOG"
