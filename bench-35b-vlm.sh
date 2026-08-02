#!/usr/bin/env bash
# =============================================================================
# 35B-A3B VLM Bench — Compare MLX baseline, DFlash, Ngram, and llama.cpp
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="$SCRIPT_DIR/.venv/bin/python3"
LOG_DIR="$SCRIPT_DIR/logs"

# Model paths
MODEL_VLM="$SCRIPT_DIR/models/mlx-community/Qwen3.6-35B-A3B-4bit"
MODEL_GGUF="$SCRIPT_DIR/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
DRAFT_REF="z-lab/Qwen3.6-35B-A3B-DFlash"
HOST="0.0.0.0"

# Port assignments (only one runs at a time)
QWOPUS_PORT=8110
DFLASH_PORT=8099
NGRAM_PORT=8098
LLAMACPP_PORT=8097

MAX_TOKENS=1024
TEMP=0.3
WARMUP_TOKENS=64

PROMPT="Explain the differences between TCP and UDP protocols, then implement a simple TCP echo server and a UDP echo server in Python. Include error handling, type hints, and comprehensive tests for both."

mkdir -p "$LOG_DIR"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
DIM='\033[2m'
RESET='\033[0m'

log()  { echo "[$(date +%H:%M:%S)] $*"; }

is_running() { lsof -tiTCP:$1 -sTCP:LISTEN 2>/dev/null | head -1; }

stop_all() {
    for port in $QWOPUS_PORT $DFLASH_PORT $NGRAM_PORT $LLAMACPP_PORT; do
        local pid
        pid=$(is_running "$port") || true
        if [[ -n "$pid" ]]; then
            kill "$pid" 2>/dev/null || true
            sleep 2
            pid=$(is_running "$port") || true
            [[ -n "$pid" ]] && kill -9 "$pid" 2>/dev/null || true
        fi
    done
}

wait_for_server() {
    local port=$1 name=$2 max=${3:-300}
    local elapsed=0
    while ! curl -sf "http://localhost:$port/health" >/dev/null 2>&1; do
        sleep 2; elapsed=$((elapsed+2))
        if (( elapsed >= max )); then
            echo -e "${RED}TIMEOUT waiting for $name (>${max}s)${RESET}"
            return 1
        fi
    done
}

run_bench() {
    local name=$1 port=$2
    local start_t end_t wall tokens tps content_len

    # Warmup
    curl -sf "http://localhost:$port/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],\"max_tokens\":$WARMUP_TOKENS,\"temperature\":$TEMP}" \
        >/dev/null 2>&1 || true
    sleep 1

    # Timed run
    start_t=$(python3 -c 'import time; print(time.time())')
    local resp
    resp=$(curl -sf "http://localhost:$port/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":$MAX_TOKENS,\"temperature\":$TEMP}" \
        2>&1)
    end_t=$(python3 -c 'import time; print(time.time())')

    wall=$(python3 -c "print(f'{$end_t - $start_t:.2f}')")

    tokens=$(echo "$resp" | python3 -c "
import json, sys
d = json.load(sys.stdin)
print(d.get('usage', {}).get('completion_tokens', 0))
" 2>/dev/null) || tokens=0

    tps=$(python3 -c "
t = $tokens
w = $wall
print(f'{t/w:.1f}' if w > 0 else '0')
" 2>/dev/null) || tps="0"

    content_len=$(echo "$resp" | python3 -c "
import json, sys
d = json.load(sys.stdin)
msg = d['choices'][0]['message']
c = msg.get('content', '') or msg.get('reasoning', '')
print(len(c))
" 2>/dev/null) || content_len=0

    echo "$tps|$tokens|$wall|$content_len"
}

echo ""
echo -e "${BOLD}════════════════════════════════════════════════════════════════════════${RESET}"
echo -e "${BOLD}  Qwen3.6-35B-A3B VLM Benchmark (3-4 configs)${RESET}"
echo -e "${BOLD}  ${DIM}max_tokens=$MAX_TOKENS  temp=$TEMP  model=VLM-4bit${RESET}"
echo -e "${BOLD}════════════════════════════════════════════════════════════════════════${RESET}"
echo ""

RESULTS=()

# ── 1. MLX-VLM baseline (serve-qwopus.py) ─────────────────────────────────

log "Stopping all servers..."
stop_all
sleep 2

echo ""
echo -e "${BOLD}── 1/4: MLX-VLM baseline (serve-qwopus.py) ──${RESET}"
log "Starting on :$QWOPUS_PORT..."
HF_HUB_OFFLINE=1 "$VENV_PY" "$SCRIPT_DIR/serve-qwopus.py" \
    --host "$HOST" --port "$QWOPUS_PORT" \
    --model "$MODEL_VLM" --model-name "qwen36-35b-vlm" \
    >"$LOG_DIR/bench-vlm-qwopus.log" 2>&1 &
wait_for_server "$QWOPUS_PORT" "MLX-VLM baseline" 300
log "Running benchmark..."
RESULTS+=("MLX-VLM baseline" "$(run_bench 'MLX-VLM baseline' "$QWOPUS_PORT")")
log "Done. Stopping..."
stop_all
sleep 3

# ── 2. DFlash tuned ────────────────────────────────────────────────────────

echo ""
echo -e "${BOLD}── 2/4: DFlash tuned (adaptive verify) ──${RESET}"
log "Starting on :$DFLASH_PORT..."
"$VENV_PY" -m dflash_mlx.serve \
    --model "$MODEL_VLM" \
    --draft "$DRAFT_REF" \
    --host "$HOST" --port "$DFLASH_PORT" \
    --split-sdpa --cache-limit 26GB \
    --fastpath-max-tokens 256 \
    --verify-mode adaptive \
    --verify-len-cap 8 \
    --draft-window-size 512 \
    >"$LOG_DIR/bench-vlm-dflash.log" 2>&1 &
wait_for_server "$DFLASH_PORT" "DFlash tuned" 300
log "Running benchmark..."
RESULTS+=("DFlash tuned" "$(run_bench 'DFlash tuned' "$DFLASH_PORT")")
log "Done. Stopping..."
stop_all
sleep 3

# ── 3. Ngram MLX ───────────────────────────────────────────────────────────

echo ""
echo -e "${BOLD}── 3/4: Ngram speculative (MLX) ──${RESET}"
log "Starting on :$NGRAM_PORT..."
"$VENV_PY" "$SCRIPT_DIR/serve-ngram-35b.py" \
    --host "$HOST" --port "$NGRAM_PORT" \
    --model "$MODEL_VLM" --model-name "qwen36-35b-ngram" \
    --ngram-size 5 --max-draft 4 \
    >"$LOG_DIR/bench-vlm-ngram.log" 2>&1 &
wait_for_server "$NGRAM_PORT" "Ngram MLX" 300
log "Running benchmark..."
RESULTS+=("Ngram MLX" "$(run_bench 'Ngram MLX' "$NGRAM_PORT")")
log "Done. Stopping..."
stop_all
sleep 3

# ── 4. llama.cpp ngram on GPU (optional) ───────────────────────────────────

if [[ -f "$MODEL_GGUF" ]]; then
    echo ""
    echo -e "${BOLD}── 4/4: llama.cpp ngram (GPU) ──${RESET}"
    log "Starting on :$LLAMACPP_PORT..."
    /opt/homebrew/bin/llama-server \
        --model "$MODEL_GGUF" \
        --port "$LLAMACPP_PORT" --host "$HOST" \
        -ngl 99 \
        --spec-type ngram-mod \
        --spec-ngram-size-n 24 \
        --temp "$TEMP" \
        >"$LOG_DIR/bench-vlm-llamacpp.log" 2>&1 &
    wait_for_server "$LLAMACPP_PORT" "llama.cpp ngram" 300
    log "Running benchmark..."
    RESULTS+=("llama.cpp ngram GPU" "$(run_bench 'llama.cpp ngram GPU' "$LLAMACPP_PORT")")
    log "Done. Stopping..."
    stop_all
else
    echo ""
    echo -e "${YELLOW}── 4/4: SKIPPED (GGUF not found at $MODEL_GGUF) ──${RESET}"
fi

sleep 2

# ── Results ─────────────────────────────────────────────────────────────────

echo ""
echo -e "${BOLD}════════════════════════════════════════════════════════════════════════${RESET}"
echo -e "${BOLD}  Results${RESET}"
echo -e "${BOLD}════════════════════════════════════════════════════════════════════════${RESET}"
echo ""

printf "  ${BOLD}%-30s %8s %8s %8s %10s${RESET}\n" "Runner" "tok/s" "Tokens" "Wall(s)" "Chars"
printf "  ${DIM}%-30s %8s %8s %8s %10s${RESET}\n" "──────────────────────────────" "────────" "────────" "────────" "──────────"

i=0
while (( i < ${#RESULTS[@]} )); do
    name="${RESULTS[$i]}"
    data="${RESULTS[$((i+1))]}"
    IFS='|' read -r tps toks wall clen <<< "$data"
    printf "  %-30s ${GREEN}%8s${RESET} %8s %8s %10s\n" "$name" "$tps" "$toks" "$wall" "$clen"
    i=$((i + 2))
done

echo ""
echo -e "  ${DIM}Logs: $LOG_DIR/bench-vlm-{qwopus,dflash,ngram,llamacpp}.log${RESET}"
echo ""
