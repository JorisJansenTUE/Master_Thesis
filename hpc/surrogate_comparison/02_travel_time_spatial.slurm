#!/bin/bash -l
#SBATCH --job-name=compare-tt-spatial
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/compare_tt_spatial_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/compare_tt_spatial_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
source "$PROJECT_ROOT/hpc/GA_optimization/hpc_config.sh"
TRAIN_GNN="${TRAIN_GNN:-$BASE/gnn_training_tt_delay_expanded_v3}"
GNN_DATA="${GNN_DATA:-$TRAIN_GNN}"
RUN_TAG="${RUN_TAG:-tt_delay_trial08_added}"
CHECKPOINT="${CHECKPOINT:-$TRAIN_GNN/runs/$RUN_TAG/best.pt}"
EVALUATION="${EVALUATION:-$GNN_DATA/runs/$RUN_TAG/evaluation_test_parallel}"
RANKING="${RANKING:-$GNN_DATA/runs/$RUN_TAG/ranking_trial08_production_freeflow}"
LABEL="${LABEL:-internal}"
OUT="${OUT:-$TRAIN_GNN/comparison_predictions/$LABEL/travel_time}"
module purge
module load Umbrella/2024
module load "${GA_PYTHON_MODULE:-Python/3.10.13}"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
srun "$PYTHON_BIN" -u -m gnn_surrogate.surrogate_comparison.travel_time_spatial --gnn-dir "$GNN_DATA" --evaluation "$EVALUATION" --ranking "$RANKING" --checkpoint "$CHECKPOINT" --spatial "$SPATIAL_DIR" --reference "$REFERENCE_FILE" --labels "$GNN_DATA/accessibility_targets" --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-32}"
