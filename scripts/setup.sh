#!/usr/bin/env bash
# Run from the repository root, or directly via bash scripts/setup.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v uv >/dev/null; then
  if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.11 .venv
  fi
  uv pip install --python .venv/bin/python -r requirements.txt
else
  if [[ ! -x .venv/bin/python ]]; then
    python3.11 -m venv .venv
  fi
  .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python scripts/fetch_assets.py
.venv/bin/python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU detected. Check nvidia-smi, the driver and the PyTorch build.")
print("Training GPU:", torch.cuda.get_device_name(0))
PY
