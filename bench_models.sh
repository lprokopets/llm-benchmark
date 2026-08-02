#!/usr/bin/env bash
set -uo pipefail

cd /Users/lenprokopets/dev/llm-benchmark
PY=".venv/bin/python"
PROMPT="Write a detailed explanation of how transformer attention mechanisms work, including multi-head attention, key-query-value projections, and scaled dot-product attention."
MAX_TOKENS=512

log() { echo "[$(date +%H:%M:%S)] $*"; }

bench_vlm() {
    local model="$1"
    echo ""
    echo "=========================================="
    log "VLM: $model"
    echo "=========================================="
    $PY -m mlx_vlm generate --model "$model" --prompt "$PROMPT" --max-tokens $MAX_TOKENS 2>&1
    echo ""
}

bench_lm() {
    local model="$1"
    echo ""
    echo "=========================================="
    log "LM: $model"
    echo "=========================================="
    $PY -m mlx_lm.generate --model "$model" --prompt "$PROMPT" --max-tokens $MAX_TOKENS 2>&1
    echo ""
}

log "Starting benchmark: 7 models, $MAX_TOKENS max-tokens"

# VLM models
bench_vlm "Jiunsong/supergemma4-26b-uncensored-mlx-4bit-v2"
bench_vlm "mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit"
bench_vlm "bearzi/Qwen3.6-35B-A3B-oQ2"
bench_vlm "mlx-community/Qwen3.6-35B-A3B-4bit-DWQ"
bench_vlm "unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit"

# Text-only models
bench_lm "lmstudio-community/Qwen3-Coder-Next-MLX-4bit"
bench_lm "mlx-community/Qwen3.6-27B-OptiQ-4bit"

log "Benchmark complete"
