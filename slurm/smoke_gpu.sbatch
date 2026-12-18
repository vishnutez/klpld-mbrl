#!/bin/bash
# GPU smoke test of the `klpld` env: JAX sees the GPU, MuJoCo/EGL renders, and
# a tiny fisher-arm training run starts, trains and exits cleanly.
#   sbatch [--dependency=afterok:<setup job>] slurm/smoke_gpu.sbatch
#SBATCH --job-name=klpld-smoke
#SBATCH --account=prj-02-llm-reasoning-kalathil
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=../runs/_setup/%x_%j.out

set -euo pipefail
module load Anaconda3/2026.07-1
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME:-klpld}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python - <<'PY'
import jax
print('devices:', jax.devices())
assert jax.devices()[0].platform == 'gpu', 'JAX did not find the GPU'
from dm_control import suite
env = suite.load('walker', 'run')
env.reset()
img = env.physics.render(64, 64)
print('dm_control render OK', img.shape)
PY

ARM=fisher POST_LAM=0.125 ENV_NAME=dmc_walker_run SEEDS=0 STEPS=3000 \
ENVS=4 EVAL_ENVS=1 SAVE_EVERY=0 LOGDIR_ROOT=../runs/_setup/smoke \
EXTRA_ARGS="--run.log_every 10" \
bash run_arm.sh
LOG=$(ls -td ../runs/_setup/smoke/*/ | head -1)
echo "logdir: $LOG"
python - "$LOG" <<'PY'
import json, sys, pathlib
rows = [json.loads(l) for l in open(pathlib.Path(sys.argv[1]) / 'metrics.jsonl')]
keys = sorted({k for r in rows for k in r if 'fisher' in k})
print('fisher metrics logged:', keys)
assert keys, 'no fisher_post metrics: penalty never ran'
PY
echo "smoke OK"
