#!/bin/bash
# Build the `klpld` conda env (CPU-only job; compute nodes have internet).
# Envs and the package cache go where ~/.condarc points (/scratch/user/...).
#   sbatch slurm/setup_env.sbatch
#SBATCH --job-name=klpld-setup
#SBATCH --account=prj-02-llm-reasoning-kalathil
#SBATCH --qos=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=../runs/_setup/%x_%j.out

set -euo pipefail
module load Anaconda3/2026.07-1
eval "$(conda shell.bash hook)"

ENV_NAME="${ENV_NAME:-klpld}"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "env $ENV_NAME exists; updating packages in place"
else
  # conda-forge only: the Anaconda default channels need a Terms-of-Service
  # acceptance; conda only supplies Python here, pip installs the rest.
  conda create -n "$ENV_NAME" -c conda-forge --override-channels python=3.11 -y
fi
conda activate "$ENV_NAME"
export PIP_CACHE_DIR="/scratch/user/$USER/pip-cache"

pip install -U pip setuptools wheel
pip install -e .
pip install -U "jax[cuda12]==0.4.33"
pip install "wandb[media]==0.31.3"   # wandb logger output; media for open-loop videos

python - <<'PY'
import jax, jaxlib, dm_control, ninjax, elements
import dreamerv3, embodied
print('jax', jax.__version__, 'jaxlib', jaxlib.__version__)
PY
# CPU self-check of the regularizer arms (GPU not needed).
JAX_PLATFORMS=cpu python tests/test_arms_selfcheck.py
echo "setup OK: $ENV_NAME"
