#!/usr/bin/env bash
set -euo pipefail
repo="$(dirname "$0")"
if [[ ! -f "$repo/h100_suite.py" && -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    repo="$SLURM_SUBMIT_DIR"
fi
cd "$repo"
py="${PYTHON_BIN:-python3}"
case "${1:-full}" in
    plan|status|help|-h|--help) ;;
    *)
        if [[ ! -x .venv/bin/python ]]; then
            bash setup.sh
        fi
        ;;
esac
if [[ -x .venv/bin/python ]]; then
    py=.venv/bin/python
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
exec "$py" -u h100_suite.py "$@"
