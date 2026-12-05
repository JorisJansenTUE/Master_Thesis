#!/bin/bash -l
#SBATCH --job-name=dp-compact-train
#SBATCH --partition=tue.gpu2.q,tue.gpu3.q
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=48:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/dual_peak_compact_train_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/dual_peak_compact_train_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
source "$PROJECT_ROOT/hpc/dp_extended/config.sh"
module purge
module load Umbrella/2024
module load "${PYTHON_MODULE:-Python/3.11.3-GCCcore-12.3.0}"
cd "$PROJECT_ROOT"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1
args=()
[[ "${RESUME:-0}" != 1 ]] || args+=(--resume)
[[ -z "${EPOCHS:-}" ]] || args+=(--epochs "$EPOCHS")
srun "$VENV/bin/python" -u -m gnn_surrogate.dp_extended.train --gnn-dir "$PARENT_GNN" --sidecar "$DUAL_DATA" --delay-checkpoint "$DELAY_CHECKPOINT" --out "$DUAL_RUN" --device cuda --loss "$LOSS" --huber-delta 1 "${args[@]}"
