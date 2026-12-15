#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
fi
if [ "$#" -lt 3 ]; then
    echo 'Usage: bash run_all.sh DATA.npz CLASSES OUTPUT_DIR [extra launch options]'
    echo 'Example: bash run_all.sh data/m10.npz 10 runs/m10 --suite all'
    exit 2
fi
data="$1"
classes="$2"
out="$3"
shift 3
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec python -u launch.py --data "$data" --classes "$classes" --out "$out" "$@"

