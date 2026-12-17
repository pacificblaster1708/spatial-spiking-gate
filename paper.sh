#!/usr/bin/env bash
set -euo pipefail
repo="$(dirname "$0")"
if [[ ! -f "$repo/evidence/__main__.py" && -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    repo="$SLURM_SUBMIT_DIR"
fi
cd "$repo"
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi
if command -v python >/dev/null 2>&1; then
    py=python
else
    py=python3
fi
case "${1:-plan}" in
    profile)
        shift
        exec "$py" -u profile_routing.py "$@"
        ;;
    all)
        "$py" -u -m evidence "$@"
        shift
        exec "$py" -u profile_routing.py "$@"
        ;;
    *)
        exec "$py" -u -m evidence "$@"
        ;;
esac
