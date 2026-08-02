#!/usr/bin/env bash
# =============================================================================
# 35B-A3B Bench — Compare plain MLX, DFlash, and mlx_lm.server head-to-head
# =============================================================================
# Starts each server solo, runs the same prompts, measures wall-clock tok/s.
# Usage: ./bench-35b.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="$SCRIPT_DIR/.venv/bin/python3"
LOG_DIR="$SCRIPT_DIR/logs"
MODEL_PATH="$SCRIPT_DIR/models/qwen36-35b-a3b-mlx-4bit"
DRAFT_REF="z-lab/Qwen3.6-35B-A3B-DFlash"
HOST="0.0.0.0"

# Port assignments (only one runs at a time)
QWOPUS_PORT=8110
DFLASH_PORT=8099
MLX_SERVER_PORT=8110

MAX_TOKENS=1024
TEMP=0.3
WARMUP_TOKENS=64

PROMPT="Explain the differences between TCP and UDP protocols, then implement a simple TCP echo server and a UDP echo server in Python. Include error handling, type hints, and comprehensive tests for both."

mkdir -p "$LOG_DIR"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BOLD='\033[1m'
DIM='\033[2m'
RESET='\033[0m'

log()  { echo "[$(date +%H:%M:%S)] $*"; }

is_running() { lsof -tiTCP:$1 -sTCP:LISTEN 2>/dev/null | head -1; }

stop_all() {
    for port in $QWOPUS_PORT $DFLASH_PORT; do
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
    local port=$1 name=$2 max=${3:-180}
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
echo -e "${BOLD}  Qwen3.6-35B-A3B Head-to-Head Benchmark (4 configs)${RESET}"
echo -e "${BOLD}  ${DIM}max_tokens=$MAX_TOKENS  temp=$TEMP  model=MLX-4bit${RESET}"
echo -e "${BOLD}════════════════════════════════════════════════════════════════════════${RESET}"
echo ""

# ── 1. Plain MLX (serve-qwopus.py — mlx_lm.generate() direct) ────────────

log "Stopping all servers..."
stop_all
sleep 2

echo ""
echo -e "${BOLD}── 1/4: Plain MLX (serve-qwopus.py) ──${RESET}"
log "Starting on :$QWOPUS_PORT..."
HF_HUB_OFFLINE=1 "$VENV_PY" "$SCRIPT_DIR/serve-qwopus.py" \
    --host "$HOST" --port "$QWOPUS_PORT" \
    --model "$MODEL_PATH" --model-name "qwen36-35b-mlx" \
    >"$LOG_DIR/bench-qwopus.log" 2>&1 &
wait_for_server "$QWOPUS_PORT" "Plain MLX" 300
log "Running benchmark..."
RESULT_QWOPUS=$(run_bench "Plain MLX" "$QWOPUS_PORT")
log "Done. Stopping..."
stop_all
sleep 3

# ── 2. DFlash default (dflash_mlx.serve — current production settings) ────

echo ""
echo -e "${BOLD}── 2/4: DFlash default (production settings) ──${RESET}"
log "Starting on :$DFLASH_PORT..."
"$VENV_PY" -m dflash_mlx.serve \
    --model "$MODEL_PATH" \
    --draft "$DRAFT_REF" \
    --host "$HOST" --port "$DFLASH_PORT" \
    --split-sdpa --cache-limit 26GB --fastpath-max-tokens 0 \
    >"$LOG_DIR/bench-dflash.log" 2>&1 &
wait_for_server "$DFLASH_PORT" "DFlash" 300
log "Running benchmark..."
RESULT_DFLASH=$(run_bench "DFlash default" "$DFLASH_PORT")
log "Done. Stopping..."
stop_all
sleep 3

# ── 3. DFlash tuned (speculative with Grok-suggested tuning) ──────────────

echo ""
echo -e "${BOLD}── 3/4: DFlash tuned (adaptive verify, short AR fastpath) ──${RESET}"
log "Starting on :$DFLASH_PORT..."
"$VENV_PY" -m dflash_mlx.serve \
    --model "$MODEL_PATH" \
    --draft "$DRAFT_REF" \
    --host "$HOST" --port "$DFLASH_PORT" \
    --split-sdpa --cache-limit 26GB \
    --fastpath-max-tokens 256 \
    --verify-mode adaptive \
    --verify-len-cap 8 \
    --draft-window-size 512 \
    >"$LOG_DIR/bench-dflash-tuned.log" 2>&1 &
wait_for_server "$DFLASH_PORT" "DFlash tuned" 300
log "Running benchmark..."
RESULT_DFLASH_TUNED=$(run_bench "DFlash tuned" "$DFLASH_PORT")
log "Done. Stopping..."
stop_all
sleep 3

# ── 4. mlx_lm.server (stock server) ──────────────────────────────────────

echo ""
echo -e "${BOLD}── 4/4: mlx_lm.server (stock) ──${RESET}"
log "Starting on :$MLX_SERVER_PORT..."
HF_HUB_OFFLINE=1 "$VENV_PY" -m mlx_lm.server \
    --model "$MODEL_PATH" \
    --port "$MLX_SERVER_PORT" --host "$HOST" \
    >"$LOG_DIR/bench-mlx-server.log" 2>&1 &
wait_for_server "$MLX_SERVER_PORT" "mlx_lm.server" 300
log "Running benchmark..."
RESULT_MLXSERVER=$(run_bench "mlx_lm.server" "$MLX_SERVER_PORT")
log "Done. Stopping..."
stop_all
sleep 2

# ── Results ────────────────────────────────────────────────────────────────

echo ""
echo -e "${BOLD}════════════════════════════════════════════════════════════════════════${RESET}"
echo -e "${BOLD}  Results${RESET}"
echo -e "${BOLD}════════════════════════════════════════════════════════════════════════${RESET}"
echo ""

printf "  ${BOLD}%-30s %8s %8s %8s %10s${RESET}\n" "Runner" "tok/s" "Tokens" "Wall(s)" "Chars"
printf "  ${DIM}%-30s %8s %8s %8s %10s${RESET}\n" "──────────────────────────────" "────────" "────────" "────────" "──────────"

# Parse and print results
IFS='|' read -r tps toks wall clen <<< "$RESULT_QWOPUS"
printf "  %-30s ${GREEN}%8s${RESET} %8s %8s %10s\n" "serve-qwopus (generate)" "$tps" "$toks" "$wall" "$clen"

IFS='|' read -r tps toks wall clen <<< "$RESULT_DFLASH"
printf "  %-30s ${YELLOW}%8s${RESET} %8s %8s %10s\n" "dflash default" "$tps" "$toks" "$wall" "$clen"

IFS='|' read -r tps toks wall clen <<< "$RESULT_DFLASH_TUNED"
printf "  %-30s ${YELLOW}%8s${RESET} %8s %8s %10s\n" "dflash tuned" "$tps" "$toks" "$wall" "$clen"

IFS='|' read -r tps toks wall clen <<< "$RESULT_MLXSERVER"
printf "  %-30s ${RED}%8s${RESET} %8s %8s %10s\n" "mlx_lm.server (stock)" "$tps" "$toks" "$wall" "$clen"

echo ""
echo -e "  ${DIM}Logs: $LOG_DIR/bench-{qwopus,dflash,mlx-server}.log${RESET}"
echo ""
