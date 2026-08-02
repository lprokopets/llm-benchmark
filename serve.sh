#!/usr/bin/env bash
# =============================================================================
# LLM Server Manager — Start/stop local models
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$SCRIPT_DIR/.venv/bin/python3"
LOG_DIR="$SCRIPT_DIR/logs"
LISTEN_HOST="${LISTEN_HOST:-0.0.0.0}"
mkdir -p "$LOG_DIR"

# ── Port assignments ──────────────────────────────────────────────────────────
DFLASH_PORT=8099
QWEN36_27B_VLM_PORT=8103
QWEN36_27B_MTP_PORT=8139
QWEN36_27B_DFLASH_PORT=8144
QWEN36_27B_MTPLX_PORT=8154
QWEN36_27B_TCAP_MTP_PORT=8158
QWEN36_27B_TCAP_DFLASH_PORT=8159
QWEN36_35B_MLX_PORT=8110
QWEN36_35B_VLM_PORT=8109
GEMMA4_26B_PORT=8113
GEMMA4_26B_MTP_PORT=8116
GEMMA4_26B_QAT_PORT=8117
GEMMA4_26B_QAT_MTP_PORT=8129
GEMMA4_26B_QAT5_MTP_PORT=8156
GEMMA4_26B_MTP_KVQ_PORT=8130
GEMMA4_26B_KVQUANT_PORT=8125
GEMMA4_12B_MTP_PORT=8126
ORNITH_35B_MLX_PORT=8133
ORNITH_35B_KVQUANT_PORT=8134
ORNITH_35B_MTPLX_PORT=8135
GEMMA4_31B_EAGLE3_PORT=8124
GEMMA4_31B_QAT_MTP_PORT=8157
DIFFUSION_GEMMA_PORT=8128
GEMMA4_31B_MLX_PORT=8140
GEMMA4_12B_QAT_PORT=8142
GEMMA4_12B_QAT_MTP_PORT=8153
GEMMA4_31B_DFLASH_PORT=8143
GEMMA4_26B_DFLASH_PORT=8145
GEMMA4_26B_MLX5_PORT=8146
QWOPUS_MLX_PORT=8148
LAGUNA_XS_PORT=8160
LAGUNA_XS_DFLASH_PORT=8161
GEMMA4_E2B_QAT_PORT=8149
GEMMA4_E4B_QAT_PORT=8150
GEMMA4_E2B_QAT_MTP_PORT=8151
GEMMA4_E4B_QAT_MTP_PORT=8152
NANBEIGE42_PORT=8162
# mlx_vlm 0.6.3 lives in a sibling venv (it adds --draft-kind eagle3 vs 0.5.0's dflash/mtp)
EAGLE_PYTHON="$SCRIPT_DIR/../eagle-venv/bin/python"
MTPLX_BIN="$SCRIPT_DIR/../mtplx-2.0-venv/bin/mtplx"   # mtplx 2.0.1 (was brew 1.0.4 at "$MTPLX_BIN"); optimal depth auto-saved via `mtplx tune` (qwen36-27b=D3, ornith-35b=D2)

log() { echo "[$(date +%H:%M:%S)] $*"; }

is_running() {
    local port=$1
    lsof -tiTCP:$port -sTCP:LISTEN 2>/dev/null | head -1
}

wait_for_server() {
    local name=$1 port=$2 max=${3:-180} auth=${4:-}
    local elapsed=0 url="http://localhost:$port/health"
    local pid=$!   # PID of the server the caller just backgrounded
    # Optional 4th arg = bearer token for servers that gate /health behind auth.
    while true; do
        if [[ -n "$auth" ]]; then
            curl -sf -H "Authorization: Bearer $auth" "$url" >/dev/null 2>&1 && break
        else
            curl -sf "$url" >/dev/null 2>&1 && break
        fi
        # Fail fast: if the server process died (e.g. model-load error), stop polling
        # instead of waiting out the full timeout.
        if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
            log "$name server process exited before ready — check its log"
            return 1
        fi
        sleep 2; elapsed=$((elapsed+2))
        if (( elapsed >= max )); then
            log "TIMEOUT waiting for $name server (>${max}s)"
            return 1
        fi
    done
    log "$name server ready (${elapsed}s)"
}

# ── Start functions ───────────────────────────────────────────────────────────

start_dflash() {
    if is_running "$DFLASH_PORT" >/dev/null; then
        log "DFlash already running on :$DFLASH_PORT"
        return 0
    fi
    log "Starting Qwen3.6-35B-A3B + DFlash on :$DFLASH_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" -m dflash_mlx.serve \
        --model "$SCRIPT_DIR/models/majentik/Qwen3.6-35B-A3B-TurboQuant-MLX-4bit" \
        --draft "$SCRIPT_DIR/models/z-lab/Qwen3.6-35B-A3B-DFlash" \
        --host "$LISTEN_HOST" \
        --port "$DFLASH_PORT" \
        --cache-limit 26GB \
        --fastpath-max-tokens 0 \
        --log-level INFO \
        >"$LOG_DIR/dflash.log" 2>&1 &
    wait_for_server "DFlash" "$DFLASH_PORT" 300
}


start_qwen36_27b_vlm() {
    if is_running "$QWEN36_27B_VLM_PORT" >/dev/null; then
        log "Qwen3.6-27B VLM already running on :$QWEN36_27B_VLM_PORT"
        return 0
    fi
    log "Starting Qwen3.6-27B VLM on :$QWEN36_27B_VLM_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" -m mlx_vlm.server \
        --model "mlx-community/Qwen3.6-27B-4bit" \
        --port "$QWEN36_27B_VLM_PORT" \
        --host "$LISTEN_HOST" \
        >"$LOG_DIR/qwen36-27b-vlm.log" 2>&1 &
    wait_for_server "Qwen3.6-27B VLM" "$QWEN36_27B_VLM_PORT" 300
}

start_qwen36_27b_mtp() {
    if [ ! -x "$EAGLE_PYTHON" ]; then
        log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm 0.6.3 for qwen3_5_mtp drafter)"
        return 1
    fi
    if is_running "$QWEN36_27B_MTP_PORT" >/dev/null; then
        log "Qwen3.6-27B MTP already running on :$QWEN36_27B_MTP_PORT"
        return 0
    fi
    log "Starting Qwen3.6-27B + native MTP drafter (block_size 2) on :$QWEN36_27B_MTP_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" \
        --port "$QWEN36_27B_MTP_PORT" \
        --model "mlx-community/Qwen3.6-27B-4bit" \
        --draft-model "$SCRIPT_DIR/models/mlx-community/Qwen3.6-27B-MTP-4bit" --draft-kind mtp --draft-block-size 2 \
        >"$LOG_DIR/qwen36-27b-mtp.log" 2>&1 &
    wait_for_server "Qwen3.6-27B MTP" "$QWEN36_27B_MTP_PORT" 600
}


start_qwen36_35b_mlx() {
    if is_running "$QWEN36_35B_MLX_PORT" >/dev/null; then
        log "Qwen3.6-35B TurboQuant already running on :$QWEN36_35B_MLX_PORT"
        return 0
    fi
    log "Starting Qwen3.6-35B-A3B TurboQuant on :$QWEN36_35B_MLX_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" "$SCRIPT_DIR/serve-qwopus.py" \
        --host "$LISTEN_HOST" \
        --port "$QWEN36_35B_MLX_PORT" \
        --model "$SCRIPT_DIR/models/majentik/Qwen3.6-35B-A3B-TurboQuant-MLX-4bit" \
        --model-name "qwen36-35b-turboquant" \
        >"$LOG_DIR/qwen36-35b-mlx.log" 2>&1 &
    wait_for_server "Qwen3.6-35B TurboQuant" "$QWEN36_35B_MLX_PORT" 300
}

start_qwen36_35b_vlm() {
    if is_running "$QWEN36_35B_VLM_PORT" >/dev/null; then
        log "Qwen3.6-35B VLM already running on :$QWEN36_35B_VLM_PORT"
        return 0
    fi
    log "Starting Qwen3.6-35B-A3B TurboQuant + DFlash (thinking OFF) on :$QWEN36_35B_VLM_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" -m dflash_mlx.serve \
        --model "$SCRIPT_DIR/models/majentik/Qwen3.6-35B-A3B-TurboQuant-MLX-4bit" \
        --draft "$SCRIPT_DIR/models/z-lab/Qwen3.6-35B-A3B-DFlash" \
        --host "$LISTEN_HOST" --port "$QWEN36_35B_VLM_PORT" \
        --chat-template-args '{"enable_thinking": false}' \
        >"$LOG_DIR/qwen36-35b-vlm.log" 2>&1 &
    wait_for_server "Qwen3.6-35B VLM" "$QWEN36_35B_VLM_PORT" 300
}

start_gemma4_26b() {
    if is_running "$GEMMA4_26B_PORT" >/dev/null; then
        log "Gemma 4 26B TurboQuant already running on :$GEMMA4_26B_PORT"
        return 0
    fi
    log "Starting Gemma 4 26B A4B TurboQuant on :$GEMMA4_26B_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" "$SCRIPT_DIR/serve-qwopus.py" \
        --host "$LISTEN_HOST" \
        --port "$GEMMA4_26B_PORT" \
        --model "$SCRIPT_DIR/models/majentik/gemma-4-26B-A4B-it-TurboQuant-MLX-4bit" \
        --model-name "gemma4-26b-turboquant" \
        >"$LOG_DIR/gemma4-26b.log" 2>&1 &
    wait_for_server "Gemma 4 26B" "$GEMMA4_26B_PORT" 300
}

start_gemma4_26b_mtp() {
    if is_running "$GEMMA4_26B_MTP_PORT" >/dev/null; then
        log "Gemma 4 26B MTP already running on :$GEMMA4_26B_MTP_PORT"
        return 0
    fi
    log "Starting Gemma 4 26B A4B MTP on :$GEMMA4_26B_MTP_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" "$SCRIPT_DIR/serve-gemma-mtp.py" \
        --host "$LISTEN_HOST" \
        --port "$GEMMA4_26B_MTP_PORT" \
        >"$LOG_DIR/gemma4-26b-mtp.log" 2>&1 &
    wait_for_server "Gemma 4 26B MTP" "$GEMMA4_26B_MTP_PORT" 300
}

start_gemma4_26b_qat_mtp() {
    if [ ! -x "$EAGLE_PYTHON" ]; then
        log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm 0.6.3 venv for gemma4 MTP draft)"
        return 1
    fi
    if is_running "$GEMMA4_26B_QAT_MTP_PORT" >/dev/null; then
        log "Gemma 4 26B QAT-MTP already running on :$GEMMA4_26B_QAT_MTP_PORT"
        return 0
    fi
    log "Starting Gemma 4 26B A4B QAT + official QAT-assistant MTP drafter on :$GEMMA4_26B_QAT_MTP_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" \
        --port "$GEMMA4_26B_QAT_MTP_PORT" \
        --model "$SCRIPT_DIR/models/mlx-community/gemma-4-26B-A4B-it-qat-4bit" \
        --draft-model "$SCRIPT_DIR/models/mlx-community/gemma-4-26B-A4B-it-qat-assistant-4bit" --draft-kind mtp \
        --kv-bits 3.5 --kv-quant-scheme turboquant \
        >"$LOG_DIR/gemma4-26b-qat-mtp.log" 2>&1 &
    wait_for_server "Gemma 4 26B QAT-MTP" "$GEMMA4_26B_QAT_MTP_PORT" 600
}

start_gemma4_26b_qat5_mtp() {
    if [ ! -x "$EAGLE_PYTHON" ]; then log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm for gemma4 QAT MTP)"; return 1; fi
    if is_running "$GEMMA4_26B_QAT5_MTP_PORT" >/dev/null; then log "Gemma 4 26B QAT5-MTP already running on :$GEMMA4_26B_QAT5_MTP_PORT"; return 0; fi
    log "Starting Gemma 4 26B A4B QAT 5-bit + official QAT-assistant MTP drafter on :$GEMMA4_26B_QAT5_MTP_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" \
        --port "$GEMMA4_26B_QAT5_MTP_PORT" \
        --model "mlx-community/gemma-4-26B-A4B-it-qat-5bit" \
        --draft-model "$SCRIPT_DIR/models/mlx-community/gemma-4-26B-A4B-it-qat-assistant-4bit" --draft-kind mtp \
        >"$LOG_DIR/gemma4-26b-qat5-mtp.log" 2>&1 &
    wait_for_server "Gemma 4 26B QAT5-MTP" "$GEMMA4_26B_QAT5_MTP_PORT" 600
}

start_gemma4_26b_mtp_kvq() {
    if [ ! -x "$EAGLE_PYTHON" ]; then
        log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm 0.6.3 venv for gemma4 MTP draft)"
        return 1
    fi
    if is_running "$GEMMA4_26B_MTP_KVQ_PORT" >/dev/null; then
        log "Gemma 4 26B MTP-KVQ already running on :$GEMMA4_26B_MTP_KVQ_PORT"
        return 0
    fi
    log "Starting Gemma 4 26B A4B (non-QAT) + MTP drafter + TurboQuant KV-quant on :$GEMMA4_26B_MTP_KVQ_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" \
        --port "$GEMMA4_26B_MTP_KVQ_PORT" \
        --model "mlx-community/gemma-4-26b-a4b-it-4bit" \
        --draft-model "mlx-community/gemma-4-26B-A4B-it-assistant-bf16" --draft-kind mtp \
        --kv-bits 3.5 --kv-quant-scheme turboquant \
        >"$LOG_DIR/gemma4-26b-mtp-kvq.log" 2>&1 &
    wait_for_server "Gemma 4 26B MTP-KVQ" "$GEMMA4_26B_MTP_KVQ_PORT" 600
}

start_gemma4_26b_qat() {
    if is_running "$GEMMA4_26B_QAT_PORT" >/dev/null; then
        log "Gemma 4 26B QAT already running on :$GEMMA4_26B_QAT_PORT"
        return 0
    fi
    log "Starting Gemma 4 26B A4B QAT-4bit on :$GEMMA4_26B_QAT_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" "$SCRIPT_DIR/serve-qwopus.py" \
        --host "$LISTEN_HOST" \
        --port "$GEMMA4_26B_QAT_PORT" \
        --model "$SCRIPT_DIR/models/mlx-community/gemma-4-26B-A4B-it-qat-4bit" \
        --model-name "gemma4-26b-qat" \
        >"$LOG_DIR/gemma4-26b-qat.log" 2>&1 &
    wait_for_server "Gemma 4 26B QAT" "$GEMMA4_26B_QAT_PORT" 300
}

start_gemma4_e2b_qat() {
    if [ ! -x "$EAGLE_PYTHON" ]; then log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm for gemma4 Edge QAT)"; return 1; fi
    if is_running "$GEMMA4_E2B_QAT_PORT" >/dev/null; then log "Gemma 4 E2B QAT already running on :$GEMMA4_E2B_QAT_PORT"; return 0; fi
    log "Starting Gemma 4 E2B QAT 4-bit (non-thinking) on :$GEMMA4_E2B_QAT_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" --port "$GEMMA4_E2B_QAT_PORT" \
        --model "mlx-community/gemma-4-E2B-it-qat-4bit" \
        >"$LOG_DIR/gemma4-e2b-qat.log" 2>&1 &
    wait_for_server "Gemma 4 E2B QAT" "$GEMMA4_E2B_QAT_PORT" 300
}

start_gemma4_e4b_qat() {
    if [ ! -x "$EAGLE_PYTHON" ]; then log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm for gemma4 Edge QAT)"; return 1; fi
    if is_running "$GEMMA4_E4B_QAT_PORT" >/dev/null; then log "Gemma 4 E4B QAT already running on :$GEMMA4_E4B_QAT_PORT"; return 0; fi
    log "Starting Gemma 4 E4B QAT 4-bit (non-thinking) on :$GEMMA4_E4B_QAT_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" --port "$GEMMA4_E4B_QAT_PORT" \
        --model "mlx-community/gemma-4-E4B-it-qat-4bit" \
        >"$LOG_DIR/gemma4-e4b-qat.log" 2>&1 &
    wait_for_server "Gemma 4 E4B QAT" "$GEMMA4_E4B_QAT_PORT" 300
}

start_gemma4_e2b_qat_mtp() {
    if [ ! -x "$EAGLE_PYTHON" ]; then log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm for gemma4 Edge MTP)"; return 1; fi
    if is_running "$GEMMA4_E2B_QAT_MTP_PORT" >/dev/null; then log "Gemma 4 E2B QAT-MTP already running on :$GEMMA4_E2B_QAT_MTP_PORT"; return 0; fi
    log "Starting Gemma 4 E2B QAT + official MTP drafter on :$GEMMA4_E2B_QAT_MTP_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" --port "$GEMMA4_E2B_QAT_MTP_PORT" \
        --model "mlx-community/gemma-4-E2B-it-qat-4bit" \
        --draft-model "google/gemma-4-E2B-it-assistant" --draft-kind mtp \
        >"$LOG_DIR/gemma4-e2b-qat-mtp.log" 2>&1 &
    wait_for_server "Gemma 4 E2B QAT-MTP" "$GEMMA4_E2B_QAT_MTP_PORT" 600
}

start_gemma4_e4b_qat_mtp() {
    if [ ! -x "$EAGLE_PYTHON" ]; then log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm for gemma4 Edge MTP)"; return 1; fi
    if is_running "$GEMMA4_E4B_QAT_MTP_PORT" >/dev/null; then log "Gemma 4 E4B QAT-MTP already running on :$GEMMA4_E4B_QAT_MTP_PORT"; return 0; fi
    log "Starting Gemma 4 E4B QAT + official MTP drafter on :$GEMMA4_E4B_QAT_MTP_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" --port "$GEMMA4_E4B_QAT_MTP_PORT" \
        --model "mlx-community/gemma-4-E4B-it-qat-4bit" \
        --draft-model "google/gemma-4-E4B-it-assistant" --draft-kind mtp \
        >"$LOG_DIR/gemma4-e4b-qat-mtp.log" 2>&1 &
    wait_for_server "Gemma 4 E4B QAT-MTP" "$GEMMA4_E4B_QAT_MTP_PORT" 600
}

start_gemma4_26b_kvquant() {
    if is_running "$GEMMA4_26B_KVQUANT_PORT" >/dev/null; then
        log "Gemma 4 26B KV-quant already running on :$GEMMA4_26B_KVQUANT_PORT"
        return 0
    fi
    log "Starting Gemma 4 26B 4-bit + TurboQuant KV-quant on :$GEMMA4_26B_KVQUANT_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" \
        --port "$GEMMA4_26B_KVQUANT_PORT" \
        --model "mlx-community/gemma-4-26b-a4b-it-4bit" \
        --kv-bits 3.5 --kv-quant-scheme turboquant \
        >"$LOG_DIR/gemma4-26b-kvquant.log" 2>&1 &
    wait_for_server "Gemma 4 26B KV-quant" "$GEMMA4_26B_KVQUANT_PORT" 300
}

start_gemma4_12b_mtp() {
    if [ ! -x "$EAGLE_PYTHON" ]; then
        log "EAGLE_PYTHON not found (need mlx_vlm 0.6.3 for gemma4_unified + mtp draft)"
        return 1
    fi
    if is_running "$GEMMA4_12B_MTP_PORT" >/dev/null; then
        log "Gemma 4 12B MTP already running on :$GEMMA4_12B_MTP_PORT"
        return 0
    fi
    log "Starting Gemma 4 12B Unified + assistant (MTP) + TurboQuant KV on :$GEMMA4_12B_MTP_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" \
        --port "$GEMMA4_12B_MTP_PORT" \
        --model "mlx-community/gemma-4-12B-it-4bit" \
        --draft-model "mlx-community/gemma-4-12B-it-assistant-4bit" --draft-kind mtp \
        --kv-bits 3.5 --kv-quant-scheme turboquant \
        >"$LOG_DIR/gemma4-12b-mtp.log" 2>&1 &
    wait_for_server "Gemma 4 12B MTP" "$GEMMA4_12B_MTP_PORT" 300
}

start_ornith_35b_mlx() {
    if [ ! -x "$EAGLE_PYTHON" ]; then
        log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm for qwen3_5_moe VLM)"
        return 1
    fi
    if is_running "$ORNITH_35B_MLX_PORT" >/dev/null; then
        log "Ornith-35B already running on :$ORNITH_35B_MLX_PORT"
        return 0
    fi
    log "Starting Ornith-1.0-35B (Qwen3.5-MoE VLM, plain AR) on :$ORNITH_35B_MLX_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" \
        --port "$ORNITH_35B_MLX_PORT" \
        --model "$SCRIPT_DIR/models/mlx-community/Ornith-1.0-35B-4bit" \
        >"$LOG_DIR/ornith-35b-mlx.log" 2>&1 &
    wait_for_server "Ornith-35B" "$ORNITH_35B_MLX_PORT" 600
}

start_ornith_35b_kvquant() {
    if [ ! -x "$EAGLE_PYTHON" ]; then
        log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm for qwen3_5_moe VLM)"
        return 1
    fi
    if is_running "$ORNITH_35B_KVQUANT_PORT" >/dev/null; then
        log "Ornith-35B KV-quant already running on :$ORNITH_35B_KVQUANT_PORT"
        return 0
    fi
    log "Starting Ornith-1.0-35B + TurboQuant KV-quant on :$ORNITH_35B_KVQUANT_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" \
        --port "$ORNITH_35B_KVQUANT_PORT" \
        --model "$SCRIPT_DIR/models/mlx-community/Ornith-1.0-35B-4bit" \
        --kv-bits 3.5 --kv-quant-scheme turboquant \
        >"$LOG_DIR/ornith-35b-kvquant.log" 2>&1 &
    wait_for_server "Ornith-35B KV-quant" "$ORNITH_35B_KVQUANT_PORT" 600
}

start_ornith_35b_mtplx() {
    if is_running "$ORNITH_35B_MTPLX_PORT" >/dev/null; then
        log "Ornith-35B-MTPLX already running on :$ORNITH_35B_MTPLX_PORT"
        return 0
    fi
    log "Starting Ornith-1.0-35B-MTPLX (native MTP depth 2, mtplx 2.0.1 tuned) on :$ORNITH_35B_MTPLX_PORT..."
    # mtplx quickstart runs in the foreground ("keep this terminal open"); background it.
    # Binds 127.0.0.1 (localhost — mtplx requires an api-key for non-localhost).
    "$MTPLX_BIN" quickstart \
        --model "$SCRIPT_DIR/models/wang-yang/Ornith-1.0-35B-MTPLX" \
        --host 127.0.0.1 --port "$ORNITH_35B_MTPLX_PORT" \
        --profile sustained --model-id ornith-35b-mtplx \
        --depth 2 --reasoning off \
        >"$LOG_DIR/ornith-35b-mtplx.log" 2>&1 &
    wait_for_server "Ornith-35B-MTPLX" "$ORNITH_35B_MTPLX_PORT" 300
}

start_gemma4_31b_eagle3() {
    if [ ! -x "$EAGLE_PYTHON" ]; then
        log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm 0.6.3 venv for --draft-kind eagle3)"
        return 1
    fi
    if is_running "$GEMMA4_31B_EAGLE3_PORT" >/dev/null; then
        log "Gemma-4-31B EAGLE3 already running on :$GEMMA4_31B_EAGLE3_PORT"
        return 0
    fi
    log "Starting Gemma-4-31B + EAGLE3 speculator on :$GEMMA4_31B_EAGLE3_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" \
        --port "$GEMMA4_31B_EAGLE3_PORT" \
        --model "mlx-community/gemma-4-31B-it-qat-4bit" \
        --draft-model "RedHatAI/gemma-4-31B-it-speculator.eagle3" \
        --draft-kind eagle3 \
        --kv-bits 3.5 --kv-quant-scheme turboquant \
        >"$LOG_DIR/gemma4-31b-eagle3.log" 2>&1 &
    wait_for_server "Gemma-4-31B EAGLE3" "$GEMMA4_31B_EAGLE3_PORT" 600
}

start_gemma4_31b_qat_mtp() {
    if [ ! -x "$EAGLE_PYTHON" ]; then log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm for gemma4 QAT MTP)"; return 1; fi
    if is_running "$GEMMA4_31B_QAT_MTP_PORT" >/dev/null; then log "Gemma 4 31B QAT-MTP already running on :$GEMMA4_31B_QAT_MTP_PORT"; return 0; fi
    log "Starting Gemma 4 31B QAT + official QAT-assistant MTP drafter on :$GEMMA4_31B_QAT_MTP_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" --port "$GEMMA4_31B_QAT_MTP_PORT" \
        --model "mlx-community/gemma-4-31B-it-qat-4bit" \
        --draft-model "mlx-community/gemma-4-31B-it-qat-assistant-4bit" --draft-kind mtp \
        >"$LOG_DIR/gemma4-31b-qat-mtp.log" 2>&1 &
    wait_for_server "Gemma 4 31B QAT-MTP" "$GEMMA4_31B_QAT_MTP_PORT" 600
}

start_diffusion_gemma() {
    if [ ! -x "$EAGLE_PYTHON" ]; then
        log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm 0.6.3 venv: diffusion_gemma model type)"
        return 1
    fi
    if is_running "$DIFFUSION_GEMMA_PORT" >/dev/null; then
        log "DiffusionGemma already running on :$DIFFUSION_GEMMA_PORT"
        return 0
    fi
    log "Starting DiffusionGemma-26B-A4B (masked block-diffusion) on :$DIFFUSION_GEMMA_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" \
        --port "$DIFFUSION_GEMMA_PORT" \
        --model "mlx-community/diffusiongemma-26B-A4B-it-6bit" \
        >"$LOG_DIR/diffusion-gemma.log" 2>&1 &
    wait_for_server "DiffusionGemma" "$DIFFUSION_GEMMA_PORT" 600
}

start_gemma4_31b_mlx() {
    if [ ! -x "$EAGLE_PYTHON" ]; then log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm for gemma4 VLM)"; return 1; fi
    if is_running "$GEMMA4_31B_MLX_PORT" >/dev/null; then log "Gemma4-31B already running on :$GEMMA4_31B_MLX_PORT"; return 0; fi
    log "Starting Gemma 4 31B (plain AR) on :$GEMMA4_31B_MLX_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server --host "$LISTEN_HOST" --port "$GEMMA4_31B_MLX_PORT" --model "mlx-community/gemma-4-31b-it-4bit" >"$LOG_DIR/gemma4-31b-mlx.log" 2>&1 &
    wait_for_server "Gemma 4 31B" "$GEMMA4_31B_MLX_PORT" 600
}

start_gemma4_12b_qat() {
    if [ ! -x "$EAGLE_PYTHON" ]; then log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm for gemma4 VLM)"; return 1; fi
    if is_running "$GEMMA4_12B_QAT_PORT" >/dev/null; then log "Gemma4-12B-QAT already running on :$GEMMA4_12B_QAT_PORT"; return 0; fi
    log "Starting Gemma 4 12B QAT (plain AR) on :$GEMMA4_12B_QAT_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server --host "$LISTEN_HOST" --port "$GEMMA4_12B_QAT_PORT" --model "mlx-community/gemma-4-12B-it-qat-4bit" >"$LOG_DIR/gemma4-12b-qat.log" 2>&1 &
    wait_for_server "Gemma 4 12B QAT" "$GEMMA4_12B_QAT_PORT" 300
}

start_gemma4_12b_qat_mtp() {
    if [ ! -x "$EAGLE_PYTHON" ]; then log "EAGLE_PYTHON not found (need mlx_vlm for gemma4 QAT MTP)"; return 1; fi
    if is_running "$GEMMA4_12B_QAT_MTP_PORT" >/dev/null; then log "Gemma 4 12B QAT-MTP already running on :$GEMMA4_12B_QAT_MTP_PORT"; return 0; fi
    log "Starting Gemma 4 12B QAT + official QAT-assistant MTP drafter on :$GEMMA4_12B_QAT_MTP_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" \
        --port "$GEMMA4_12B_QAT_MTP_PORT" \
        --model "mlx-community/gemma-4-12B-it-qat-4bit" \
        --draft-model "mlx-community/gemma-4-12B-it-qat-assistant-4bit" --draft-kind mtp \
        --kv-bits 3.5 --kv-quant-scheme turboquant \
        >"$LOG_DIR/gemma4-12b-qat-mtp.log" 2>&1 &
    wait_for_server "Gemma 4 12B QAT-MTP" "$GEMMA4_12B_QAT_MTP_PORT" 300
}


start_gemma4_31b_dflash() {
    if is_running "$GEMMA4_31B_DFLASH_PORT" >/dev/null; then log "Gemma4-31B-DFlash already running on :$GEMMA4_31B_DFLASH_PORT"; return 0; fi
    log "Starting Gemma 4 31B + DFlash on :$GEMMA4_31B_DFLASH_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" -m dflash_mlx.serve --model "mlx-community/gemma-4-31b-it-4bit" --draft "z-lab/gemma-4-31B-it-DFlash" --host "$LISTEN_HOST" --port "$GEMMA4_31B_DFLASH_PORT" >"$LOG_DIR/gemma4-31b-dflash.log" 2>&1 &
    wait_for_server "Gemma 4 31B DFlash" "$GEMMA4_31B_DFLASH_PORT" 300
}

start_gemma4_26b_dflash() {
    if is_running "$GEMMA4_26B_DFLASH_PORT" >/dev/null; then log "Gemma4-26B-DFlash already running on :$GEMMA4_26B_DFLASH_PORT"; return 0; fi
    log "Starting Gemma 4 26B A4B + DFlash on :$GEMMA4_26B_DFLASH_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" -m dflash_mlx.serve --model "mlx-community/gemma-4-26b-a4b-it-4bit" --draft "z-lab/gemma-4-26B-A4B-it-DFlash" --host "$LISTEN_HOST" --port "$GEMMA4_26B_DFLASH_PORT" >"$LOG_DIR/gemma4-26b-dflash.log" 2>&1 &
    wait_for_server "Gemma 4 26B DFlash" "$GEMMA4_26B_DFLASH_PORT" 300
}

start_nanbeige42_3b() {
    if is_running "$NANBEIGE42_PORT" >/dev/null; then
        log "Nanbeige4.2-3B already running on :$NANBEIGE42_PORT"
        return 0
    fi
    log "Starting Nanbeige4.2-3B MLX 4-bit on :$NANBEIGE42_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" "$SCRIPT_DIR/serve-qwopus.py" \
        --host "$LISTEN_HOST" \
        --port "$NANBEIGE42_PORT" \
        --model "$SCRIPT_DIR/models/MercuriusDream/Nanbeige4.2-3B-mlx-4bit" \
        --model-name "nanbeige42-3b" \
        >"$LOG_DIR/nanbeige42-3b.log" 2>&1 &
    wait_for_server "Nanbeige4.2-3B" "$NANBEIGE42_PORT" 300
}

start_qwen36_27b_dflash() {
    if is_running "$QWEN36_27B_DFLASH_PORT" >/dev/null; then log "Qwen3.6-27B-DFlash already running on :$QWEN36_27B_DFLASH_PORT"; return 0; fi
    log "Starting Qwen3.6-27B + DFlash on :$QWEN36_27B_DFLASH_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" -m dflash_mlx.serve --model "mlx-community/Qwen3.6-27B-4bit" --draft "z-lab/Qwen3.6-27B-DFlash" --host "$LISTEN_HOST" --port "$QWEN36_27B_DFLASH_PORT" >"$LOG_DIR/qwen36-27b-dflash.log" 2>&1 &
    wait_for_server "Qwen3.6-27B DFlash" "$QWEN36_27B_DFLASH_PORT" 300
}

start_qwen36_27b_mtplx() {
    if is_running "$QWEN36_27B_MTPLX_PORT" >/dev/null; then log "Qwen3.6-27B-MTPLX already running on :$QWEN36_27B_MTPLX_PORT"; return 0; fi
    log "Starting Qwen3.6-27B-MTPLX (Youssofal Optimized-Speed, native MTP) on :$QWEN36_27B_MTPLX_PORT..."
    "$MTPLX_BIN" quickstart \
        --model "$SCRIPT_DIR/models/Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-FP16" \
        --host 127.0.0.1 --port "$QWEN36_27B_MTPLX_PORT" \
        --profile sustained --model-id qwen36-27b-mtplx --depth 3 --reasoning off \
        --unsafe-force-unverified --yes \
        >"$LOG_DIR/qwen36-27b-mtplx.log" 2>&1 &
    wait_for_server "Qwen3.6-27B-MTPLX" "$QWEN36_27B_MTPLX_PORT" 300
}

start_qwen36_27b_tcap_mtp() {
    if [ ! -x "$EAGLE_PYTHON" ]; then
        log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm 0.6.3 for qwen3_5_mtp drafter)"
        return 1
    fi
    if is_running "$QWEN36_27B_TCAP_MTP_PORT" >/dev/null; then
        log "ThinkingCap-Qwen3.6-27B MTP already running on :$QWEN36_27B_TCAP_MTP_PORT"
        return 0
    fi
    log "Starting ThinkingCap-Qwen3.6-27B + native MTP (thinking on) on :$QWEN36_27B_TCAP_MTP_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" \
        --port "$QWEN36_27B_TCAP_MTP_PORT" \
        --model "t-prazak/ThinkingCap-Qwen3.6-27B-MLX-4bit" \
        --draft-model "$SCRIPT_DIR/models/mlx-community/Qwen3.6-27B-MTP-4bit" --draft-kind mtp --draft-block-size 2 \
        >"$LOG_DIR/qwen36-27b-tcap-mtp.log" 2>&1 &
    wait_for_server "ThinkingCap Qwen3.6-27B MTP" "$QWEN36_27B_TCAP_MTP_PORT" 600
}

start_qwen36_27b_tcap_dflash() {
    if is_running "$QWEN36_27B_TCAP_DFLASH_PORT" >/dev/null; then log "ThinkingCap-Qwen3.6-27B-DFlash already running on :$QWEN36_27B_TCAP_DFLASH_PORT"; return 0; fi
    log "Starting ThinkingCap-Qwen3.6-27B + DFlash (thinking on) on :$QWEN36_27B_TCAP_DFLASH_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" -m dflash_mlx.serve --model "t-prazak/ThinkingCap-Qwen3.6-27B-MLX-4bit" --draft "z-lab/Qwen3.6-27B-DFlash" --host "$LISTEN_HOST" --port "$QWEN36_27B_TCAP_DFLASH_PORT" >"$LOG_DIR/qwen36-27b-tcap-dflash.log" 2>&1 &
    wait_for_server "ThinkingCap Qwen3.6-27B DFlash" "$QWEN36_27B_TCAP_DFLASH_PORT" 300
}

start_gemma4_26b_mlx5() {
    if [ ! -x "$EAGLE_PYTHON" ]; then log "EAGLE_PYTHON not found at $EAGLE_PYTHON (need mlx_vlm for gemma4 VLM)"; return 1; fi
    if is_running "$GEMMA4_26B_MLX5_PORT" >/dev/null; then log "Gemma4-26B-5bit already running on :$GEMMA4_26B_MLX5_PORT"; return 0; fi
    log "Starting Gemma 4 26B A4B 5-bit (plain AR) on :$GEMMA4_26B_MLX5_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server --host "$LISTEN_HOST" --port "$GEMMA4_26B_MLX5_PORT" --model "$SCRIPT_DIR/models/mlx-community/gemma-4-26b-a4b-it-5bit" >"$LOG_DIR/gemma4-26b-mlx5.log" 2>&1 &
    wait_for_server "Gemma 4 26B 5-bit" "$GEMMA4_26B_MLX5_PORT" 600
}

start_qwopus_mlx() {
    if is_running "$QWOPUS_MLX_PORT" >/dev/null; then log "Qwopus MLX already running on :$QWOPUS_MLX_PORT"; return 0; fi
    log "Starting Qwopus3.6-35B-A3B-Coder MLX 4-bit on :$QWOPUS_MLX_PORT..."
    HF_HUB_OFFLINE=1 "$VENV_PYTHON" "$SCRIPT_DIR/serve-qwopus.py" \
        --host "$LISTEN_HOST" --port "$QWOPUS_MLX_PORT" \
        --model "mlx-community/Qwopus3.6-35B-A3B-Coder-4bit" \
        --model-name "qwopus-35b-coder-mlx" \
        >"$LOG_DIR/qwopus-35b-coder-mlx.log" 2>&1 &
    wait_for_server "Qwopus MLX" "$QWOPUS_MLX_PORT" 300
}

start_laguna_xs() {
    if is_running "$LAGUNA_XS_PORT" >/dev/null; then log "Laguna XS already running on :$LAGUNA_XS_PORT"; return 0; fi
    log "Starting Laguna XS 2.1 4-bit MLX on :$LAGUNA_XS_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" --port "$LAGUNA_XS_PORT" \
        --model "$SCRIPT_DIR/models/mlx-community/Laguna-XS-2.1-4bit" \
        >"$LOG_DIR/laguna-xs-2.1.log" 2>&1 &
    wait_for_server "Laguna XS 2.1" "$LAGUNA_XS_PORT" 300
}

start_laguna_xs_dflash() {
    if is_running "$LAGUNA_XS_DFLASH_PORT" >/dev/null; then log "Laguna XS DFlash already running on :$LAGUNA_XS_DFLASH_PORT"; return 0; fi
    log "Starting Laguna XS 2.1 4-bit + DFlash speculative on :$LAGUNA_XS_DFLASH_PORT..."
    HF_HUB_OFFLINE=1 "$EAGLE_PYTHON" -m mlx_vlm.server \
        --host "$LISTEN_HOST" --port "$LAGUNA_XS_DFLASH_PORT" \
        --model "$SCRIPT_DIR/models/mlx-community/Laguna-XS-2.1-4bit" \
        --draft-model "$SCRIPT_DIR/models/poolside/Laguna-XS-2.1-DFlash" \
        --draft-kind dflash \
        --trust-remote-code \
        >"$LOG_DIR/laguna-xs-2.1-dflash.log" 2>&1 &
    wait_for_server "Laguna XS DFlash" "$LAGUNA_XS_DFLASH_PORT" 300
}

# ── Stop / Status / Test ─────────────────────────────────────────────────────

stop_server() {
    local name=$1 port=$2
    local pid
    pid=$(is_running "$port") || true
    if [[ -n "$pid" ]]; then
        log "Stopping $name (PID $pid, port :$port)..."
        kill "$pid" 2>/dev/null || true
        sleep 2
        pid=$(is_running "$port") || true
        [[ -n "$pid" ]] && kill -9 "$pid" 2>/dev/null || true
        log "$name stopped"
    else
        log "$name not running"
    fi
}

show_status() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║              Local LLM Server Status                       ║"
    echo "╠══════════════════════════════════════════════════════════════╣"

    for entry in \
        "$DFLASH_PORT:Qwen3.6-35B-DFlash:dflash" \
        "$QWEN36_35B_MLX_PORT:Qwen3.6-35B-TurboQuant:qwen36-35b-mlx" \
        "$QWEN36_35B_VLM_PORT:Qwen3.6-35B-VLM:qwen36-35b-vlm" \
        "$GEMMA4_26B_PORT:Gemma-4-26B-TurboQuant:gemma4-26b" \
        "$GEMMA4_26B_MTP_PORT:Gemma-4-26B-MTP:gemma4-26b-mtp" \
        "$GEMMA4_26B_QAT_PORT:Gemma-4-26B-QAT:gemma4-26b-qat" \
        "$GEMMA4_26B_QAT_MTP_PORT:Gemma-4-26B-QAT-MTP:gemma4-26b-qat-mtp" \
        "$GEMMA4_26B_QAT5_MTP_PORT:Gemma-4-26B-QAT5-MTP:gemma4-26b-qat5-mtp" \
        "$GEMMA4_26B_MTP_KVQ_PORT:Gemma-4-26B-MTP-KVQ:gemma4-26b-mtp-kvq" \
        "$GEMMA4_26B_KVQUANT_PORT:Gemma-4-26B-KVquant:gemma4-26b-kvquant" \
        "$GEMMA4_12B_MTP_PORT:Gemma-4-12B-MTP:gemma4-12b-mtp" \
        "$ORNITH_35B_MLX_PORT:Ornith-35B:ornith-35b-mlx" \
        "$ORNITH_35B_KVQUANT_PORT:Ornith-35B-KVquant:ornith-35b-kvquant" \
        "$ORNITH_35B_MTPLX_PORT:Ornith-35B-MTPLX:ornith-35b-mtplx" \
        "$DIFFUSION_GEMMA_PORT:DiffusionGemma-26B:diffusion-gemma" \
        "$QWEN36_27B_VLM_PORT:Qwen3.6-27B-VLM:qwen36-27b-vlm" \
        "$QWEN36_27B_MTP_PORT:Qwen3.6-27B-MTP:qwen36-27b-mtp" \
        "$QWEN36_27B_DFLASH_PORT:Qwen3.6-27B-DFlash:qwen36-27b-dflash" \
        "$QWEN36_27B_MTPLX_PORT:Qwen3.6-27B-MTPLX:qwen36-27b-mtplx" \
        "$QWEN36_27B_TCAP_MTP_PORT:Qwen3.6-27B-ThinkingCap-MTP:qwen36-27b-tcap-mtp" \
        "$QWEN36_27B_TCAP_DFLASH_PORT:Qwen3.6-27B-ThinkingCap-DFlash:qwen36-27b-tcap-dflash" \
        "$GEMMA4_31B_MLX_PORT:Gemma-4-31B-MLX:gemma4-31b-mlx" \
        "$GEMMA4_12B_QAT_PORT:Gemma-4-12B-QAT:gemma4-12b-qat" \
        "$GEMMA4_12B_QAT_MTP_PORT:Gemma-4-12B-QAT-MTP:gemma4-12b-qat-mtp" \
        "$GEMMA4_31B_DFLASH_PORT:Gemma-4-31B-DFlash:gemma4-31b-dflash" \
        "$GEMMA4_31B_QAT_MTP_PORT:Gemma-4-31B-QAT-MTP:gemma4-31b-qat-mtp" \
        "$GEMMA4_26B_DFLASH_PORT:Gemma-4-26B-DFlash:gemma4-26b-dflash" \
        "$GEMMA4_26B_MLX5_PORT:Gemma-4-26B-5bit:gemma4-26b-mlx5" \
        "$QWOPUS_MLX_PORT:Qwopus-35B-Coder-MLX:qwopus-35b-coder-mlx" \
        "$LAGUNA_XS_PORT:Laguna-XS-2.1:laguna-xs" \
        "$GEMMA4_E2B_QAT_PORT:Gemma-4-E2B-QAT:gemma4-e2b-qat" \
        "$GEMMA4_E4B_QAT_PORT:Gemma-4-E4B-QAT:gemma4-e4b-qat" \
        "$GEMMA4_E2B_QAT_MTP_PORT:Gemma-4-E2B-QAT-MTP:gemma4-e2b-qat-mtp" \
        "$GEMMA4_E4B_QAT_MTP_PORT:Gemma-4-E4B-QAT-MTP:gemma4-e4b-qat-mtp"; do
        local port="${entry%%:*}"
        local rest="${entry#*:}"
        local name="${rest%%:*}"
        local pid
        pid=$(is_running "$port") || true
        local status="STOPPED"
        [[ -n "$pid" ]] && status="RUNNING (PID $pid)"
        printf "║ %-5s  %-22s  %-20s ║\n" "$port" "$name" "$status"
    done

    echo "╚══════════════════════════════════════════════════════════════╝"
    echo ""
    echo "  TurboQuant:  http://localhost:$QWEN36_35B_MLX_PORT/v1/chat/completions"
    echo "  Tailscale:   http://100.92.163.109:$QWEN36_35B_MLX_PORT/v1/chat/completions"
    echo "  VLM:         http://localhost:$QWEN36_35B_VLM_PORT/v1/chat/completions"
    echo "  Gemma:       http://localhost:$GEMMA4_26B_PORT/v1/chat/completions"
    echo "  Tailscale:   http://100.92.163.109:$GEMMA4_26B_PORT/v1/chat/completions"
    echo "  Gemma MTP:   http://localhost:$GEMMA4_26B_MTP_PORT/v1/chat/completions"
    echo "  Gemma QAT:   http://localhost:$GEMMA4_26B_QAT_PORT/v1/chat/completions"
    echo ""
}

test_endpoint() {
    local name=$1 port=$2
    local url="http://localhost:$port/v1/chat/completions"
    log "Testing $name ($url)..."
    local resp
    resp=$(curl -sf "$url" \
        -H "Content-Type: application/json" \
        -d '{"messages":[{"role":"user","content":"Say hello in one word."}],"max_tokens":20,"temperature":0.3}' \
        2>&1) || {
        log "  FAILED: $name not responding"
        return 1
    }
    local content
    content=$(echo "$resp" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['choices'][0]['message']['content'][:100])" 2>/dev/null) || {
        log "  FAILED: could not parse response"
        return 1
    }
    log "  OK: $content"
}

# ── Dispatch ──────────────────────────────────────────────────────────────────

_dispatch_start() {
    case "$1" in
        dflash)               start_dflash ;;
        qwen36-35b-mlx)       start_qwen36_35b_mlx ;;
        qwen36-35b-vlm)       start_qwen36_35b_vlm ;;
        gemma4-26b)           start_gemma4_26b ;;
        gemma4-26b-mtp)       start_gemma4_26b_mtp ;;
        gemma4-26b-qat)       start_gemma4_26b_qat ;;
        gemma4-26b-qat-mtp)   start_gemma4_26b_qat_mtp ;;
        gemma4-26b-qat5-mtp)  start_gemma4_26b_qat5_mtp ;;
        gemma4-26b-mtp-kvq)   start_gemma4_26b_mtp_kvq ;;
        gemma4-26b-kvquant)    start_gemma4_26b_kvquant ;;
        gemma4-12b-mtp)        start_gemma4_12b_mtp ;;
        ornith-35b-mlx)       start_ornith_35b_mlx ;;
        ornith-35b-kvquant)   start_ornith_35b_kvquant ;;
        ornith-35b-mtplx)     start_ornith_35b_mtplx ;;
       gemma4-31b-eagle3)    start_gemma4_31b_eagle3 ;;
       gemma4-31b-qat-mtp)   start_gemma4_31b_qat_mtp ;;
        diffusion-gemma)      start_diffusion_gemma ;;
        qwen36-27b-vlm)       start_qwen36_27b_vlm ;;
        qwen36-27b-mtp)       start_qwen36_27b_mtp ;;
        qwen36-27b-dflash)    start_qwen36_27b_dflash ;;
        qwen36-27b-mtplx)     start_qwen36_27b_mtplx ;;
        qwen36-27b-tcap-mtp)     start_qwen36_27b_tcap_mtp ;;
        qwen36-27b-tcap-dflash)  start_qwen36_27b_tcap_dflash ;;
        gemma4-31b-mlx)       start_gemma4_31b_mlx ;;
        gemma4-12b-qat)       start_gemma4_12b_qat ;;
        gemma4-12b-qat-mtp)     start_gemma4_12b_qat_mtp ;;
        gemma4-31b-dflash)    start_gemma4_31b_dflash ;;
        gemma4-26b-dflash)    start_gemma4_26b_dflash ;;
        gemma4-26b-mlx5)      start_gemma4_26b_mlx5 ;;
        qwopus-35b-coder-mlx) start_qwopus_mlx ;;
        laguna-xs)            start_laguna_xs ;;
        laguna-xs-dflash)     start_laguna_xs_dflash ;;
        gemma4-e2b-qat)       start_gemma4_e2b_qat ;;
        gemma4-e4b-qat)       start_gemma4_e4b_qat ;;
        gemma4-e2b-qat-mtp)    start_gemma4_e2b_qat_mtp ;;
        gemma4-e4b-qat-mtp)    start_gemma4_e4b_qat_mtp ;;
        nanbeige42-3b)         start_nanbeige42_3b ;;
        *)                    return 1 ;;
    esac
}

_dispatch_stop() {
    case "$1" in
        dflash)               stop_server "DFlash" "$DFLASH_PORT" ;;
        qwen36-35b-mlx)       stop_server "Qwen3.6-35B TurboQuant" "$QWEN36_35B_MLX_PORT" ;;
        qwen36-35b-vlm)       stop_server "Qwen3.6-35B VLM" "$QWEN36_35B_VLM_PORT" ;;
        gemma4-26b)           stop_server "Gemma 4 26B" "$GEMMA4_26B_PORT" ;;
        gemma4-26b-mtp)       stop_server "Gemma 4 26B MTP" "$GEMMA4_26B_MTP_PORT" ;;
        gemma4-26b-qat)       stop_server "Gemma 4 26B QAT" "$GEMMA4_26B_QAT_PORT" ;;
        gemma4-26b-qat-mtp)   stop_server "Gemma 4 26B QAT-MTP" "$GEMMA4_26B_QAT_MTP_PORT" ;;
        gemma4-26b-qat5-mtp)  stop_server "Gemma 4 26B QAT5-MTP" "$GEMMA4_26B_QAT5_MTP_PORT" ;;
        gemma4-26b-mtp-kvq)   stop_server "Gemma 4 26B MTP-KVQ" "$GEMMA4_26B_MTP_KVQ_PORT" ;;
        gemma4-26b-kvquant)    stop_server "Gemma 4 26B KV-quant" "$GEMMA4_26B_KVQUANT_PORT" ;;
        gemma4-12b-mtp)        stop_server "Gemma 4 12B MTP" "$GEMMA4_12B_MTP_PORT" ;;
        ornith-35b-mlx)       stop_server "Ornith-35B" "$ORNITH_35B_MLX_PORT" ;;
        ornith-35b-kvquant)   stop_server "Ornith-35B KV-quant" "$ORNITH_35B_KVQUANT_PORT" ;;
        ornith-35b-mtplx)     "$MTPLX_BIN" stop --port "$ORNITH_35B_MTPLX_PORT" --grace-seconds 5 >/dev/null 2>&1 || stop_server "Ornith-35B-MTPLX" "$ORNITH_35B_MTPLX_PORT" ;;
       gemma4-31b-eagle3)    stop_server "Gemma-4-31B-EAGLE3" "$GEMMA4_31B_EAGLE3_PORT" ;;
       gemma4-31b-qat-mtp)   stop_server "Gemma-4-31B QAT-MTP" "$GEMMA4_31B_QAT_MTP_PORT" ;;
        diffusion-gemma)      stop_server "DiffusionGemma" "$DIFFUSION_GEMMA_PORT" ;;
        qwen36-27b-vlm)       stop_server "Qwen3.6-27B VLM" "$QWEN36_27B_VLM_PORT" ;;
        qwen36-27b-mtp)       stop_server "Qwen3.6-27B MTP" "$QWEN36_27B_MTP_PORT" ;;
        qwen36-27b-dflash)    stop_server "Qwen3.6-27B DFlash" "$QWEN36_27B_DFLASH_PORT" ;;
        qwen36-27b-mtplx)     "$MTPLX_BIN" stop --port "$QWEN36_27B_MTPLX_PORT" --grace-seconds 5 >/dev/null 2>&1 || stop_server "Qwen3.6-27B-MTPLX" "$QWEN36_27B_MTPLX_PORT" ;;
        qwen36-27b-tcap-mtp)     stop_server "ThinkingCap Qwen3.6-27B MTP" "$QWEN36_27B_TCAP_MTP_PORT" ;;
        qwen36-27b-tcap-dflash)  stop_server "ThinkingCap Qwen3.6-27B DFlash" "$QWEN36_27B_TCAP_DFLASH_PORT" ;;
        gemma4-31b-mlx)       stop_server "Gemma 4 31B" "$GEMMA4_31B_MLX_PORT" ;;
        gemma4-12b-qat)       stop_server "Gemma 4 12B QAT" "$GEMMA4_12B_QAT_PORT" ;;
        gemma4-12b-qat-mtp)     stop_server "Gemma 4 12B QAT-MTP" "$GEMMA4_12B_QAT_MTP_PORT" ;;
        gemma4-31b-dflash)    stop_server "Gemma 4 31B DFlash" "$GEMMA4_31B_DFLASH_PORT" ;;
        gemma4-26b-dflash)    stop_server "Gemma 4 26B DFlash" "$GEMMA4_26B_DFLASH_PORT" ;;
        gemma4-26b-mlx5)      stop_server "Gemma 4 26B 5-bit" "$GEMMA4_26B_MLX5_PORT" ;;
        qwopus-35b-coder-mlx) stop_server "Qwopus MLX" "$QWOPUS_MLX_PORT" ;;
        laguna-xs)            stop_server "Laguna XS" "$LAGUNA_XS_PORT" ;;
        laguna-xs-dflash)     stop_server "Laguna XS DFlash" "$LAGUNA_XS_DFLASH_PORT" ;;
        gemma4-e2b-qat)       stop_server "Gemma 4 E2B QAT" "$GEMMA4_E2B_QAT_PORT" ;;
        gemma4-e4b-qat)       stop_server "Gemma 4 E4B QAT" "$GEMMA4_E4B_QAT_PORT" ;;
        gemma4-e2b-qat-mtp)    stop_server "Gemma 4 E2B QAT-MTP" "$GEMMA4_E2B_QAT_MTP_PORT" ;;
        gemma4-e4b-qat-mtp)    stop_server "Gemma 4 E4B QAT-MTP" "$GEMMA4_E4B_QAT_MTP_PORT" ;;
        nanbeige42-3b)         stop_server "Nanbeige4.2-3B" "$NANBEIGE42_PORT" ;;
        *)                    return 1 ;;
    esac
}

start_all() {
    start_dflash
    start_qwen36_35b_mlx
    start_qwen36_35b_vlm
    start_gemma4_26b
    start_gemma4_26b_mtp
    start_gemma4_26b_qat
    start_gemma4_26b_qat_mtp
    start_gemma4_26b_mtp_kvq
    start_ornith_35b_mlx
    start_ornith_35b_kvquant
    start_ornith_35b_mtplx
    start_qwen36_27b_vlm
    start_qwen36_27b_mtp
    start_qwen36_27b_dflash
    start_qwen36_27b_mtplx
    start_gemma4_31b_mlx
    start_gemma4_12b_qat
    start_gemma4_12b_qat_mtp
    start_gemma4_31b_dflash
    start_gemma4_26b_dflash
    start_gemma4_26b_mlx5
    start_qwopus_mlx
    start_gemma4_e2b_qat
    start_gemma4_e4b_qat
    start_gemma4_e2b_qat_mtp
    start_gemma4_e4b_qat_mtp
}

stop_all() {
    stop_server "DFlash" "$DFLASH_PORT"
    stop_server "Qwen3.6-35B TurboQuant" "$QWEN36_35B_MLX_PORT"
    # NOTE: Qwen3.6-35B-VLM (8109) intentionally EXCLUDED — persistent production server,
    # must survive batch stop/start. Use `serve.sh stop qwen36-35b-vlm` to cycle it explicitly.
    stop_server "Gemma 4 26B" "$GEMMA4_26B_PORT"
    stop_server "Gemma 4 26B MTP" "$GEMMA4_26B_MTP_PORT"
    stop_server "Gemma 4 26B QAT" "$GEMMA4_26B_QAT_PORT"
    stop_server "Gemma 4 26B QAT-MTP" "$GEMMA4_26B_QAT_MTP_PORT"
    stop_server "Gemma 4 26B QAT5-MTP" "$GEMMA4_26B_QAT5_MTP_PORT"
    stop_server "Gemma 4 26B MTP-KVQ" "$GEMMA4_26B_MTP_KVQ_PORT"
    stop_server "Gemma 4 26B KV-quant" "$GEMMA4_26B_KVQUANT_PORT"
    stop_server "Gemma 4 12B MTP" "$GEMMA4_12B_MTP_PORT"
    stop_server "Gemma-4-31B-EAGLE3" "$GEMMA4_31B_EAGLE3_PORT"
    stop_server "Gemma 4 31B QAT-MTP" "$GEMMA4_31B_QAT_MTP_PORT"
    stop_server "DiffusionGemma" "$DIFFUSION_GEMMA_PORT"
    stop_server "Ornith-35B" "$ORNITH_35B_MLX_PORT"
    stop_server "Ornith-35B KV-quant" "$ORNITH_35B_KVQUANT_PORT"
    "$MTPLX_BIN" stop --port "$ORNITH_35B_MTPLX_PORT" --grace-seconds 5 >/dev/null 2>&1 || stop_server "Ornith-35B-MTPLX" "$ORNITH_35B_MTPLX_PORT"
    stop_server "Qwen3.6-27B VLM" "$QWEN36_27B_VLM_PORT"
    stop_server "Qwen3.6-27B MTP" "$QWEN36_27B_MTP_PORT"
    stop_server "Qwen3.6-27B DFlash" "$QWEN36_27B_DFLASH_PORT"
    "$MTPLX_BIN" stop --port "$QWEN36_27B_MTPLX_PORT" --grace-seconds 5 >/dev/null 2>&1 || stop_server "Qwen3.6-27B-MTPLX" "$QWEN36_27B_MTPLX_PORT"
    stop_server "ThinkingCap Qwen3.6-27B MTP" "$QWEN36_27B_TCAP_MTP_PORT"
    stop_server "ThinkingCap Qwen3.6-27B DFlash" "$QWEN36_27B_TCAP_DFLASH_PORT"
    stop_server "Gemma 4 31B" "$GEMMA4_31B_MLX_PORT"
    stop_server "Gemma 4 12B QAT" "$GEMMA4_12B_QAT_PORT"
    stop_server "Gemma 4 12B QAT-MTP" "$GEMMA4_12B_QAT_MTP_PORT"
    stop_server "Gemma 4 31B DFlash" "$GEMMA4_31B_DFLASH_PORT"
    stop_server "Gemma 4 26B DFlash" "$GEMMA4_26B_DFLASH_PORT"
    stop_server "Gemma 4 26B 5-bit" "$GEMMA4_26B_MLX5_PORT"
    stop_server "Qwopus MLX" "$QWOPUS_MLX_PORT"
    stop_server "Gemma 4 E2B QAT" "$GEMMA4_E2B_QAT_PORT"
    stop_server "Gemma 4 E4B QAT" "$GEMMA4_E4B_QAT_PORT"
    stop_server "Gemma 4 E2B QAT-MTP" "$GEMMA4_E2B_QAT_MTP_PORT"
    stop_server "Gemma 4 E4B QAT-MTP" "$GEMMA4_E4B_QAT_MTP_PORT"
    stop_server "Nanbeige4.2-3B" "$NANBEIGE42_PORT"
}

test_all() {
    test_endpoint "DFlash" "$DFLASH_PORT"
    test_endpoint "Qwen3.6-35B TurboQuant" "$QWEN36_35B_MLX_PORT"
    test_endpoint "Qwen3.6-35B VLM" "$QWEN36_35B_VLM_PORT"
    test_endpoint "Gemma 4 26B" "$GEMMA4_26B_PORT"
    test_endpoint "Gemma 4 26B MTP" "$GEMMA4_26B_MTP_PORT"
    test_endpoint "Gemma 4 26B QAT" "$GEMMA4_26B_QAT_PORT"
    test_endpoint "Qwen3.6-27B VLM" "$QWEN36_27B_VLM_PORT"
}

case "${1:-status}" in
    start)
        if [[ -n "${2:-}" ]]; then
            _dispatch_start "$2" || { echo "Unknown model: $2"; exit 1; }
        else
            start_all
        fi
        show_status
        ;;
    stop)
        if [[ -n "${2:-}" ]]; then
            _dispatch_stop "$2" || { echo "Unknown model: $2"; exit 1; }
        else
            stop_all
        fi
        ;;
    restart)
        if [[ -n "${2:-}" ]]; then
            _dispatch_stop "$2" 2>/dev/null || true
            sleep 2
            _dispatch_start "$2" || { echo "Unknown model: $2"; exit 1; }
        else
            stop_all
            sleep 2
            start_all
        fi
        ;;
    status)
        show_status
        ;;
    test)
        test_all
        ;;
    logs)
        local target="${2:-all}"
        if [[ "$target" == "all" ]]; then
            for logfile in "$LOG_DIR"/*.log; do
                echo "=== $(basename "$logfile" .log) ==="
                tail -5 "$logfile" 2>/dev/null || echo "(no logs)"
                echo ""
            done
        else
            tail -20 "$LOG_DIR/${target}.log" 2>/dev/null || echo "(no logs for $target)"
        fi
        ;;
    *)
        echo "Usage: $0 {start|stop|restart|status|test|logs} [model]"
        echo ""
        echo "Models:"
        echo "  dflash               Qwen3.6-35B-A3B MoE + DFlash draft"
        echo "  qwen36-35b-mlx       Qwen3.6-35B-A3B TurboQuant 4-bit (primary, ~70 tok/s)"
        echo "  qwen36-35b-vlm       Qwen3.6-35B-A3B VLM affine 4-bit (secondary)"
        echo "  gemma4-26b           Gemma 4 26B A4B TurboQuant 4-bit (~61 tok/s)"
        echo "  gemma4-26b-mtp       Gemma 4 26B A4B TurboQuant + native MTP speculative"
        echo "  gemma4-26b-qat       Gemma 4 26B A4B QAT 4-bit (mlx-community, text-only path)"
        echo "  gemma4-26b-qat-mtp   Gemma 4 26B A4B QAT + official QAT-assistant MTP drafter (mlx_vlm 0.6.3)"
        echo "  gemma4-26b-qat5-mtp  Gemma 4 26B A4B QAT 5-bit + official QAT-assistant MTP drafter"
        echo "  gemma4-26b-mtp-kvq   Gemma 4 26B A4B non-QAT + MTP drafter + TurboQuant KV-quant (mlx_vlm 0.6.3)"
        echo "  ornith-35b-mlx       Ornith-1.0-35B (Qwen3.5-MoE VLM) plain AR via mlx_vlm (~70 tok/s)"
        echo "  ornith-35b-kvquant   Ornith-1.0-35B + TurboQuant KV-quant (long-context memory)"
        echo "  ornith-35b-mtplx     Ornith-1.0-35B + native MTP (mtplx, depth 3, ~1.5x vs AR)"
        echo "  diffusion-gemma      DiffusionGemma-26B-A4B 6-bit (masked block-diffusion, port 8128)"
        echo "  qwen36-27b-vlm       Qwen3.6-27B VLM (MLX)"
        echo "  qwen36-27b-mtp       Qwen3.6-27B + native MTP drafter (mlx_vlm, block_size 2, ~24 tok/s — fastest)"
        echo "  vllm                 Qwen3.6-27B (vLLM-Swift)"
        echo "  gemma4-31b-mlx       Gemma 4 31B dense plain AR (baseline)"
        echo "  gemma4-12b-qat       Gemma 4 12B QAT plain AR (baseline)"
        echo "  gemma4-12b-qat-mtp   Gemma 4 12B QAT + official QAT-assistant MTP drafter"
        echo "  gemma4-31b-dflash    Gemma 4 31B + DFlash draft"
        echo "  gemma4-31b-qat-mtp   Gemma 4 31B QAT + official QAT-assistant MTP drafter"
        echo "  gemma4-26b-dflash    Gemma 4 26B A4B + DFlash draft"
        echo "  gemma4-26b-mlx5      Gemma 4 26B A4B 5-bit plain AR (mlx_vlm)"
        echo "  qwopus-35b-coder-mlx Qwopus3.6-35B Coder MLX 4-bit (serve-qwopus.py)"
        echo "  gemma4-e2b-qat       Gemma 4 E2B QAT 4-bit (Edge, non-thinking, mlx_vlm)"
        echo "  gemma4-e4b-qat       Gemma 4 E4B QAT 4-bit (Edge, non-thinking, mlx_vlm)"
        echo "  gemma4-e2b-qat-mtp    Gemma 4 E2B QAT + official MTP drafter (mlx_vlm)"
        echo "  gemma4-e4b-qat-mtp    Gemma 4 E4B QAT + official MTP drafter (mlx_vlm)"
        echo "  nanbeige42-3b         Nanbeige4.2-3B MLX 4-bit (Looped Transformer, 3B non-emb, ~75 tok/s)"
        ;;
esac
