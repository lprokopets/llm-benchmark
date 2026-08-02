#!/usr/bin/env bash
# DFlash sweep on the #1 local leader's setup (Qwen3.6-35B-A3B-TurboQuant):
# plain-AR vs dflash-default vs dflash with a larger draft-window. Long gens (where block
# drafting should amortize). Wall-clock primary. Same target across all three → clean A/B.
set -u
cd "$(dirname "$0")"
LOG=/tmp/sweep_dflash.log
: > "$LOG"
T="$PWD/models/majentik/Qwen3.6-35B-A3B-TurboQuant-MLX-4bit"
D="$PWD/models/z-lab/Qwen3.6-35B-A3B-DFlash"

run() { local label="$1" port="$2"; shift 2
  echo "===== $label =====" | tee -a "$LOG"
  python3 micro_bench.py --label "$label" --port "$port" --long --max-tokens 2048 "$@" 2>&1 | tee -a "$LOG"
  echo | tee -a "$LOG"
}

run "35b-plain"         8221 --backend mlx_vlm --target "$T"
run "35b-dflash"        8222 --backend dflash --target "$T" --draft-model "$D"
run "35b-dflash-win2048" 8223 --backend dflash --target "$T" --draft-model "$D" --draft-window-size 2048

echo "DFLASH SWEEP DONE" | tee -a "$LOG"
