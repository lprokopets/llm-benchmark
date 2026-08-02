#!/usr/bin/env bash
# =============================================================================
# Smoke Test — Start each local model, send one request, report pass/fail
# =============================================================================
# Usage: ./smoke-test.sh [model ...]
#   No args  = test all local models
#   Args     = test only named models (e.g. ./smoke-test.sh paro qwen36-27b-text)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

declare -A PORT_MAP=(
    [dflash]=8099
    [ternary]=8092
    [vllm]=8100
    [qwen36-27b-vlm]=8103
    [qwen36-27b-text]=8104
    [qwen36-27b-flat]=8105
    [qwen36-27b-mxfp4]=8106
    [optiq]=8107
    [qwen3-4b]=8108
    [carnice]=8111
    [coder]=8112
    [paro]=8114
    [ud-mlx]=8115
    [qwen36-27b-gguf]=11439
    [qwen3-tiny]=11437
    [qwen3-small]=11438
)

# Ordered by startup speed (small models first)
ALL_MODELS=(
    qwen3-tiny
    qwen3-small
    qwen3-4b
    qwen36-27b-text
    qwen36-27b-mxfp4
    qwen36-27b-gguf
    carnice
    optiq
    coder
    qwen36-27b-vlm
    ud-mlx
    paro
    qwen36-27b-flat
    dflash
    ternary
    vllm
)

if (($# > 0)); then
    MODELS=("$@")
else
    MODELS=("${ALL_MODELS[@]}")
fi

PASS=0
FAIL=0
RESULTS=()

RED='\033[0;31m'
GREEN='\033[0;32m'
BOLD='\033[1m'
RESET='\033[0m'

# Ensure all servers are stopped before starting
bash "$SCRIPT_DIR/serve.sh" stop >/dev/null 2>&1 || true
sleep 2

for model in "${MODELS[@]}"; do
    port="${PORT_MAP[$model]:-}"
    if [[ -z "$port" ]]; then
        echo -e "${RED}  Unknown model: $model${RESET}"
        continue
    fi

    echo ""
    echo -e "${BOLD}── $model (:$port) ──${RESET}"

    # Start
    echo -n "  Starting... "
    START_T=$(date +%s)
    if ! bash "$SCRIPT_DIR/serve.sh" start "$model" >/dev/null 2>&1; then
        ELAPSED=$(( $(date +%s) - START_T ))
        echo -e "${RED}FAILED (startup, ${ELAPSED}s)${RESET}"
        RESULTS+=("FAIL $model — startup failed (${ELAPSED}s)")
        ((FAIL++)) || true
        continue
    fi
    STARTUP_ELAPSED=$(( $(date +%s) - START_T ))
    echo -e "${STARTUP_ELAPSED}s"

    # Inference
    echo -n "  Inference... "
    INF_T=$(date +%s)
    CURL_RC=0
    RESP=$(curl -sf --max-time 120 "http://localhost:$port/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"messages":[{"role":"user","content":"Say hello in one word."}],"max_tokens":20,"temperature":0.3}' \
        2>&1) || CURL_RC=$?
    INF_ELAPSED=$(( $(date +%s) - INF_T ))

    if [[ $CURL_RC -ne 0 ]]; then
        echo -e "${RED}FAILED (curl ${CURL_RC}, ${INF_ELAPSED}s)${RESET}"
        RESULTS+=("FAIL $model — request failed (${INF_ELAP}s)")
        ((FAIL++)) || true
        echo "  $(echo "$RESP" | head -c 300)"
    else
        PARSED=$(echo "$RESP" | python3 -c "
import json, sys
try:
    d = json.load(sys.stdin)
    c = d['choices'][0]['message']['content'][:80]
    t = d.get('usage', {}).get('completion_tokens', '?')
    print(f'OK|{c}|{t} tok')
except Exception as e:
    print(f'ERR|{e}|')
" 2>&1)
        STATUS=$(echo "$PARSED" | cut -d'|' -f1)
        DETAIL=$(echo "$PARSED" | cut -d'|' -f2-)

        if [[ "$STATUS" == "OK" ]]; then
            echo -e "${GREEN}OK${RESET} (${INF_ELAPSED}s) — $DETAIL"
            RESULTS+=("PASS $model — ${STARTUP_ELAPSED}s+${INF_ELAPSED}s")
            ((PASS++)) || true
        else
            echo -e "${RED}FAILED (bad response, ${INF_ELAPSED}s)${RESET}"
            RESULTS+=("FAIL $model — bad response: $DETAIL")
            ((FAIL++)) || true
        fi
    fi

    # Stop
    bash "$SCRIPT_DIR/serve.sh" stop "$model" >/dev/null 2>&1 || true
    sleep 2
done

# Summary
echo ""
echo -e "${BOLD}═══ Smoke Test Results ═══${RESET}"
for r in "${RESULTS[@]}"; do
    if [[ "$r" == PASS* ]]; then
        echo -e "  ${GREEN}$r${RESET}"
    else
        echo -e "  ${RED}$r${RESET}"
    fi
done
echo ""
echo "  Pass: $PASS  Fail: $FAIL  Total: $((PASS+FAIL))"
echo ""
