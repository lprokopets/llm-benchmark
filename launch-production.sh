#!/usr/bin/env bash
# launch-production.sh — start the PRODUCTION model clean.
#
# Stops ALL running model servers (including the old 8109 production),
# purges memory (reclaims swap from prior sessions), then launches
# gemma4-26b-qat (Gemma 4 26B A4B QAT 4-bit, thinking off) on :8117.
#
# Benchmarked: 90% quality (728/810), 30.3m wall — fastest 90% local model.
# (Plain AR, no spec-decode — spec-decode's per-token gain is masked by
# token-count variance on the full bench; plain QAT's terseness wins wall.)
#
# Usage:
#   sudo ./launch-production.sh     # purges + launches (recommended)
#   ./launch-production.sh          # launches; purge skipped if sudo not cached
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT=8117
TS_IP="100.92.163.109"

echo "=== Stopping all running model servers ==="
# 8109 (old production) is excluded from stop_all for benchmark safety — stop explicitly.
bash serve.sh stop qwen36-35b-vlm 2>/dev/null || true
bash serve.sh stop 2>/dev/null || true
sleep 2
echo "  all stopped"

echo ""
echo "=== Clearing memory (reclaim swap from prior sessions) ==="
if sudo -n true 2>/dev/null; then
    sudo purge && echo "  purged"
else
    echo "  sudo not cached — purge skipped (run with 'sudo ./launch-production.sh' to purge)"
fi

echo ""
echo "=== Starting production: gemma4-26b-qat ==="
bash serve.sh start gemma4-26b-qat

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  PRODUCTION IS LIVE                                          ║"
echo "║  Model:    Gemma 4 26B A4B QAT 4-bit (thinking off)        ║"
echo "║  Bench:    90% quality (728/810), 30.3m wall               ║"
echo "║                                                              ║"
echo "║  Local:     http://localhost:${PORT}/v1                       ║"
echo "║  Tailscale: http://${TS_IP}:${PORT}/v1                  ║"
echo "║  Health:    http://localhost:${PORT}/health                  ║"
echo "╚══════════════════════════════════════════════════════════════╝"
