#!/usr/bin/env bash
# Round 2 disk reclaim — caches, Docker build cache, orphaned HF cache, optional venvs/images.
# Cross-checked 2026-07-04. SAFE items regenerate / are dead; OPTIONAL items may be active project data.
#
# Usage:
#   bash reclaim_more.sh              # DRY RUN — lists actions, does nothing
#   bash reclaim_more.sh --safe       # run only the SAFE items (~22G: glm-model, docker build cache, pip, brew, ollama_env)
#   bash reclaim_more.sh --all        # SAFE + optional (docker image prune -a, stale venvs) — confirm firecrawl projects are done first
set -u
MODE="${1:-dryrun}"
run() { if [ "$MODE" != "dryrun" ]; then eval "$2" && echo "  ✓ $1"; else echo "  [would run] $1   → $2"; fi; }

echo "=== SAFE (no active data) ==="
run "rm ~/glm-model orphaned HF cache (10G)"        "rm -rf $HOME/glm-model"
run "docker builder prune -f (inactive build cache, ~10G)" "docker builder prune -f"
run "pip cache purge (1.2G)"                          ".venv/bin/pip cache purge"
run "brew cleanup -s (1.2G)"                          "brew cleanup -s"
run "rm ~/ollama_env dead venv (30M)"                 "rm -rf $HOME/ollama_env"

if [ "$MODE" = "--all" ]; then
  echo "=== OPTIONAL (active-project risk — confirm before --all) ==="
  run "docker image prune -a (non-running images: airflow/superset/neo4j/n8n/foundationdb/minio... ~10G+; keeps firecrawl)" "docker image prune -a -f"
  run "rm stale venvs (sglang-venv 1.7G, mlx-env 822M, glm_venv 312M)" "rm -rf $HOME/dev/sglang-venv $HOME/mlx-env $HOME/dev/glm_venv"
fi

echo; echo "Disk: $(df -h . | awk 'NR==2{print $4" free"}')"
[ "$MODE" = "dryrun" ] && echo "(dry-run — run with --safe or --all)"
