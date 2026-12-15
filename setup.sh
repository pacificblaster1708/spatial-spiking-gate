#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -c 'import sys; assert (3,11)<=sys.version_info[:2]<=(3,13), "Use Python 3.11, 3.12 or 3.13"'
"$PYTHON_BIN" -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
if ! python -c 'import torch; assert torch.cuda.is_available() and tuple(map(int,torch.__version__.split(".")[:2])) >= (2,6)' >/dev/null 2>&1; then
    python -m pip install --ignore-installed torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
fi
python -m pip install 'numpy>=1.26,<3' h5py nvidia-ml-py
python - <<'PY'
import torch,numpy
print('Torch',torch.__version__,'CUDA build',torch.version.cuda,'NumPy',numpy.__version__)
if not torch.cuda.is_available():
    raise SystemExit('No visible CUDA GPU. Verify the GPU runtime, driver and CUDA build of torch.')
p=torch.cuda.get_device_properties(0)
print(p.name,round(p.total_memory/2**30,2),'GiB')
print('CUDA test:',torch.ones(1,device='cuda').sum().item())
PY
python -m pip freeze > .venv/packages-used.txt
echo 'Setup complete. Activate with source .venv/bin/activate'

