#!/bin/bash -l
#SBATCH --job-name=dual-peak-data
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/dual_peak_prepare_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/dual_peak_prepare_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
source "$PROJECT_ROOT/hpc/dual_peak/config.sh"
: "${PM_HOUR:?Set PM_HOUR after inspecting baseline (e.g. 17)}"
module purge
module load Umbrella/2024
module load "${PYTHON_MODULE:-Python/3.11.3-GCCcore-12.3.0}"
cd "$PROJECT_ROOT"
args=()
[[ "${PREP_RESUME:-0}" != 1 ]] || args+=(--resume)
[[ "$DATASET" != external ]] || args+=(--external-training-dir "$PARENT_GNN")
srun "$VENV/bin/python" -u -m gnn_surrogate.dual_peak.prepare --gnn-dir "$SOURCE_GNN" --baseline "$HISTORICAL_BASELINE" --out "$SIDECAR" --pm-hour "$PM_HOUR" --workers "${SLURM_CPUS_PER_TASK:-16}" "${args[@]}"
