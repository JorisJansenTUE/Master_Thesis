#!/bin/bash -l
#SBATCH --job-name=direct-fitness-labels
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/direct_labels_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/direct_labels_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
source "$PROJECT_ROOT/hpc/GA_optimization/hpc_config.sh"
GNN_DATA="${GNN_DATA:-$BASE/gnn_training_tt_delay_expanded_v3}"
LABELS="${LABELS:-$GNN_DATA/fitness_targets}"
module purge
module load Umbrella/2024
module load "${GA_PYTHON_MODULE:-Python/3.10.13}"
cd "$PROJECT_ROOT"
args=()
[[ "${AUDIT_ONLY:-0}" != 1 ]] || args+=(--audit-only)
[[ "${USE_HISTORICAL:-0}" != 1 ]] || args+=(--use-historical)
"$PYTHON_BIN" -u -m gnn_surrogate.direct_fitness.prepare --gnn-dir "$GNN_DATA" \
  --baseline "$HISTORICAL_BASELINE" --spatial "$SPATIAL_DIR" --reference "$REFERENCE_FILE" \
  --historical-scores "$TRIAL08_DIR/fitness_scores.csv.gz" --out "$LABELS" \
  --workers "${SLURM_CPUS_PER_TASK:-32}" "${args[@]}"
