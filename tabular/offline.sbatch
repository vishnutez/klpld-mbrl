#!/bin/bash
# Offline stage of the tabular comparison, all units in one CPU job (units are single-threaded).
#   sbatch tabular/offline.sbatch                        # full grid -> ../runs/tabular/offline
#   OUT=... ARGS="--methods sg kl --T 256 4096" sbatch tabular/offline.sbatch
# Finished units are skipped on resubmission (pass --overwrite in ARGS to redo them).
#SBATCH --job-name=tab-offline
#SBATCH --account=prj-02-llm-reasoning-kalathil
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=112
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --exclude=dgx009
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
module load Anaconda3/2026.07-1
eval "$(conda shell.bash hook)"
conda activate klpld
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="${OUT:-../runs/tabular/offline}"
python -m tabular.offline --out "$OUT" --jobs "${SLURM_CPUS_PER_TASK:-8}" ${ARGS:-}
python -m tabular.analyze "$OUT"
