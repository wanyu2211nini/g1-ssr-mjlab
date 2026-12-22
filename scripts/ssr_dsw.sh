#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec 9>logs/ssr.lock
flock -n 9 || { echo "SSR already running"; exit 1; }
export OMP_NUM_THREADS=6 MUJOCO_GL=disable PYTHONNOUSERSITE=1
case "${1:-}" in
  smoke) iterations=3; run=pro5000_smoke ;;
  train) iterations=20000; run=pro5000_v2 ;;
  *) echo "Usage: bash scripts/ssr_dsw.sh smoke|train"; exit 2 ;;
esac
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
exec .venv/bin/python -u scripts/train.py Unitree-G1-SSR-V2 \
  --agent.logger tensorboard --agent.resume False --agent.run-name "$run" \
  --env.scene.num-envs 4096 --agent.num-steps-per-env 24 \
  --agent.algorithm.num-mini-batches 4 --agent.algorithm.num-learning-epochs 5 \
  --agent.algorithm.learning-rate 0.0005 --agent.algorithm.entropy-coef 0.005 \
  --agent.max-iterations "$iterations" --agent.save-interval 250
