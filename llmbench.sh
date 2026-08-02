#!/usr/bin/env bash
# llmbench — convenience wrapper for the project venv.
# Forwards all args to: .venv/bin/python -m llmbench "$@"
#
# Pick your models and tests explicitly — it will NOT auto-run everything:
#   ./llmbench.sh models                 # list models (+ indices for -m)
#   ./llmbench.sh prompts                # list prompts (names for -p)
#   ./llmbench.sh test -m 5,14 -p gpqa_118,mmlupro_0015,aime_025
#   ./llmbench.sh test -m all -p all     # explicit "everything"
#   ./llmbench.sh                        # no args → interactive menu (pick both)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/.venv/bin/python"

# Guard: a bare `test` without -m AND -p would silently run ALL models × ALL
# prompts (very long). Refuse and show how to select instead.
if [[ "${1:-}" == "test" ]]; then
    has_m=0; has_p=0
    for a in "$@"; do
        case "$a" in
            -m|--models|-m=*|--models=*) has_m=1 ;;
            -p|--prompts|-p=*|--prompts=*) has_p=1 ;;
        esac
    done
    if [[ $has_m -eq 0 || $has_p -eq 0 ]]; then
        cat >&2 <<'EOF'
refusing to run: `test` without -m and -p would run ALL models × ALL prompts.

  pick explicitly:
    ./llmbench.sh test -m 5,14 -p gpqa_118,mmlupro_0015,aime_025
    ./llmbench.sh test -m all -p all            # only if you really mean everything

  discover options:
    ./llmbench.sh models                        # model indices for -m
    ./llmbench.sh prompts                       # prompt names for -p

  or use the interactive menu (pick models + prompts interactively):
    ./llmbench.sh
EOF
        exit 64   # EX_USAGE
    fi
fi

exec "$PY" -m llmbench "$@"
