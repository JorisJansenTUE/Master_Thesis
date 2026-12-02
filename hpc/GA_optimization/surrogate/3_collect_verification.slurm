#!/bin/bash -l
#SBATCH --job-name=ga-tt-verify
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/ga-tt-verify_%j.out
set -Eeuo pipefail
source "$SLURM_SUBMIT_DIR/hpc/GA_optimization/surrogate/config.sh"
module purge
module load Umbrella/2024
module load Python/3.10.13
cd "$HPC_REPO"
"$PYTHON_BIN" -u -m optimization.surrogate.verify_shortlist collect --dataset "$SURROGATE_DATASET" --size "$SHORTLIST_SIZE" --workers "${SLURM_CPUS_PER_TASK:-16}"
