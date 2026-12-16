#!/usr/bin/env bash
# Launch from the checkout, or submit from that directory with sbatch.
# The scheduler owns CUDA_VISIBLE_DEVICES.
set -euo pipefail
repo="$(dirname "$0")"
if [[ ! -f "$repo/recover.py" && -n "${SLURM_SUBMIT_DIR:-}" ]]; then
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
exec "$py" -u recover.py --dataset objbg --training native --protocol full --seed 0 --download "$@"
