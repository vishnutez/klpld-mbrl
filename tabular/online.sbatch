#!/bin/bash
# Online stage of the tabular comparison (GPLD ICLR App. G protocol), all units in one CPU job.
#   sbatch tabular/online.sbatch                         # default grid -> ../runs/tabular
#   OUT=... ARGS="--methods sg kl --kappas 1" sbatch tabular/online.sbatch
# Finished units are skipped on resubmission (pass --overwrite in ARGS to redo them).
#SBATCH --job-name=tab-online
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
OUT="${OUT:-../runs/tabular}"
python -m tabular.online --out "$OUT" --jobs "${SLURM_CPUS_PER_TASK:-8}" ${ARGS:---methods mle dirichlet sg gpld kl --schedules per_state global --kappas 0.316228 1 3.16228 10 31.6228}
python -m tabular.analyze_online "$OUT"
