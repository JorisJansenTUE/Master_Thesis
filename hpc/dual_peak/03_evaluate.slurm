#!/bin/bash -l
#SBATCH --job-name=dual-peak-eval
#SBATCH --partition=tue.gpu2.q,tue.gpu3.q
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=12:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/dual_peak_eval_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/dual_peak_eval_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
source "$PROJECT_ROOT/hpc/dual_peak/config.sh"
module purge
module load Umbrella/2024
module load "${PYTHON_MODULE:-Python/3.11.3-GCCcore-12.3.0}"
cd "$PROJECT_ROOT"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1
srun "$VENV/bin/python" -u -m gnn_surrogate.dual_peak.evaluate --gnn-dir "$SOURCE_GNN" --sidecar "$SIDECAR" --checkpoint "$DUAL_CHECKPOINT" --out "$EVAL_OUT" --device cuda
