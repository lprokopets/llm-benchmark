#!/usr/bin/env bash
# Reclaim disk from unused / experiment-leftover / loser models.
# Cross-referenced against config.yaml + serve.sh on 2026-07-04.
#
# Usage:
#   bash reclaim_disk.sh            # DRY RUN — lists what would be deleted + total, deletes nothing
#   bash reclaim_disk.sh --force    # actually delete (Tier 1 only; Tier 2 needs the config edits below)
#
# Tier 2 (NOT auto-deleted) — requires editing config/serve first:
#   - Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed (15G): drop the `qwen36-27b-mtplx` entry from config.yaml
#     + its serve.sh block, then add the mtplx path below.
#   - deepseek-ai/dspark_gemma4_12b_block7 (6.4G): unwire serve-dspark.py + its config/serve/tester entries.
set -u
FORCE=0; [ "${1:-}" = "--force" ] && FORCE=1
HF=~/.cache/huggingface/hub
MT=~/.mtplx/models
LOCAL="$PWD/models"

# Tier 1 — UNUSED (zero references). Format: path|size-note
TIER1=(
  "$HF/models--mlx-community--Qwen3.6-35B-A3B-4bit|superseded by TurboQuant"
  "$LOCAL/mlx-community/Qwen3.6-35B-A3B-4bit|local copy, superseded by TurboQuant"
  "$HF/models--mlx-community--Qwopus3.6-27B-Coder-4bit|never wired (active qwopus is 35B)"
  "$HF/models--samuelfaj--Qwen3.6-35B-A3B-4bit-MTPLX-Optimized-Speed|FP16 mtplx experiment, slower"
  "$MT/Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed-FP16|mtplx experiment, slower"
  "$MT/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed-FP16|duplicate (Speed copy is used)"
  "$HF/models--Youssofal--Gemma4-MTPLX-Optimized-Speed|gemma-31B MTP, -23%"
  "$HF/models--Youssofal--Gemma4-MTPLX-Optimized-Quality|leftover"
  "$HF/models--z-lab--Qwen3.6-27B-DFlash|dflash experiment, no help"
  "$HF/models--z-lab--gemma4-12B-it-DFlash|12B dflash failed (gemma4_unified)"
  "$HF/models--Hahkeye--Gemma4-12b-qat-MTPLX|12B, untested, 'not working' per HF"
  "$HF/models--prism-ml--Bonsai-8B-mlx-1bit|old (bonsai deleted long ago)"
  "$HF/models--black-forest-labs--FLUX.2-small-decoder|image model, unrelated"
  "$HF/models--mlx-community--Qwen3-0.6B-Base-4bit|old tiny base"
  "$HF/models--Qwen--Qwen3-0.6B|old tiny base"
  "$LOCAL/inferencerlabs/gemma-4-26B-A4B-MTP-MLX-4.5bit|unused"
)

total=0
for entry in "${TIER1[@]}"; do
  path="${entry%%|*}"; note="${entry##*|}"
  if [ ! -e "$path" ]; then echo "  [skip, gone] $path"; continue; fi
  sz=$(du -sm "$path" 2>/dev/null | cut -f1)   # MB
  total=$((total + sz))
  h=$(echo "$sz" | awk '{printf "%.1fG", $1/1024}')
  if [ "$FORCE" = 1 ]; then
    rm -rf "$path" && echo "  [DELETED $h] $path  ($note)"
  else
    echo "  [would delete $h] $path  ($note)"
  fi
done
echo
echo "Tier 1 total: $(echo $total | awk '{printf "%.0fG", $1/1024}')  ($([ "$FORCE" = 1 ] && echo 'DELETED' || echo 'dry-run'))"
[ "$FORCE" = 1 ] && echo "Disk now: $(df -h . | awk 'NR==2{print $4" free"}')" || echo "Run with --force to delete."
