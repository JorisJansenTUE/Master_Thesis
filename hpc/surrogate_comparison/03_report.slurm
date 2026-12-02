#!/bin/bash -l
#SBATCH --job-name=compare-report
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/compare_report_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/compare_report_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
BASE="${BASE:-/vast.mnt/home/20201733/locarno_ETH_Model}"
TRAIN_GNN="${TRAIN_GNN:-$BASE/gnn_training_tt_delay_expanded_v3}"
GNN_DATA="${GNN_DATA:-$TRAIN_GNN}"
LABEL="${LABEL:-internal}"
RUN_TAG="${RUN_TAG:-tt_delay_trial08_added}"
RANKING="${RANKING:-$GNN_DATA/runs/$RUN_TAG/ranking_trial08_production_freeflow}"
D="$TRAIN_GNN/comparison_predictions/$LABEL"
OUT="${OUT:-$TRAIN_GNN/comparison_report/$LABEL}"
module purge
module load Umbrella/2024
module load "${PYTHON_MODULE:-Python/3.11.3-GCCcore-12.3.0}"
source "$PROJECT_ROOT/.venv-gnn/bin/activate"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}" MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=(--accessibility "$D/accessibility/test_predictions.csv" --fitness "$D/fitness/test_predictions.csv" --travel-time "$RANKING/scenario_fitness.csv" --manifest "$GNN_DATA/preparation_metadata/source_manifest.csv" --accessibility-spatial "$D/accessibility/accessibility_predictions.npz" --out "$OUT" --label "$LABEL")
if [[ "${SPATIAL_TT:-1}" == 1 ]]; then args+=(--travel-time-spatial "$D/travel_time/accessibility_predictions.npz"); fi
srun python -u -m gnn_surrogate.surrogate_comparison.report "${args[@]}"
