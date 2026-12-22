#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  A) task=Unitree-G1-SSR-V2 ;;
  B) task=Unitree-G1-SSR-V2-PureTerrain ;;
  C) task=Unitree-G1-SSR-V2-PureTerrain-DepthNoise ;;
  *) echo "Usage: bash scripts/ssr_resume.sh A|B|C"; exit 2 ;;
esac
export OMP_NUM_THREADS=6 MUJOCO_GL=disable PYTHONNOUSERSITE=1
dir=logs/rsl_rl/g1_ssr_v2
mkdir -p "$dir"
exec 9>logs/ssr.lock
flock -n 9 || { echo "SSR already running"; exit 1; }
source_dir=${SSR_SOURCE:-logs/stairs/v2_19999}
test -f "$source_dir/model_19999.pt"
if [[ ! -e "$dir/source_19999" ]]; then
  ln -s "$(realpath "$source_dir")" "$dir/source_19999"
fi
test "$dir/source_19999" -ef "$source_dir"
bash scripts/setup.sh
exec .venv/bin/python -u scripts/train.py "$task" \
  --agent.logger tensorboard --agent.resume True --agent.run-name "resume_$1" \
  --agent.load-run 'source_19999$' --agent.load-checkpoint 'model_19999[.]pt$' \
  --env.scene.num-envs "${ENVS:-4096}" --agent.num-steps-per-env 24 \
  --agent.algorithm.num-mini-batches "${BATCHES:-4}" --agent.algorithm.num-learning-epochs 5 \
  --agent.algorithm.entropy-coef 0.005 --agent.max-iterations "${ITERS:-5000}" \
  --agent.save-interval 250
