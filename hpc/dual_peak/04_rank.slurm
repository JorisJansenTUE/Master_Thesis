#!/bin/bash -l
#SBATCH --job-name=dual-peak-rank
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/dual_peak_rank_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/dual_peak_rank_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
source "$PROJECT_ROOT/hpc/dual_peak/config.sh"
module purge
module load Umbrella/2024
module load "${GA_PYTHON_MODULE:-Python/3.10.13}"
cd "$PROJECT_ROOT"
args=()
[[ "${RESUME:-0}" != 1 ]] || args+=(--resume)
[[ "${PLOTS:-1}" == 1 ]] || args+=(--no-plots)
srun "$PYTHON_BIN" -u -m gnn_surrogate.dual_peak.evaluate_fitness --gnn-dir "$SOURCE_GNN" --sidecar "$SIDECAR" --evaluation "$EVAL_OUT" --spatial "$SPATIAL_DIR" --reference "$REFERENCE_FILE" --out "$RANK_OUT" --workers "${SLURM_CPUS_PER_TASK:-32}" --limit "${LIMIT:-0}" --floor "${FLOOR:-freeflow}" "${args[@]}"
