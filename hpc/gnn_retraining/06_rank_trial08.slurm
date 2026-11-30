#!/bin/bash -l
#SBATCH --job-name=locarno-rank-trial08
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/gnn_rank_trial08_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/gnn_rank_trial08_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
source "$PROJECT_ROOT/hpc/GA_optimization/hpc_config.sh"
PARENT_GNN="${PARENT_GNN:-$BASE/gnn_training_tt_delay_expanded_v3}"
GNN_DATA="${GNN_DATA:-$PARENT_GNN}"
RUN_TAG="${RUN_TAG:-tt_delay_trial08_added}"
CHECKPOINT="${CHECKPOINT:-$PARENT_GNN/runs/$RUN_TAG/best.pt}"
EVALUATION="${EVALUATION:-$GNN_DATA/runs/$RUN_TAG/evaluation_test_parallel}"
FLOOR="${FLOOR:-freeflow}"
TRUTH_POLICY="${TRUTH_POLICY:-production}"
OUTPUT="${OUTPUT:-$GNN_DATA/runs/$RUN_TAG/ranking_trial08_${TRUTH_POLICY}_${FLOOR}}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-16}}"
LIMIT="${LIMIT:-0}"
PLOTS="${PLOTS:-1}"
RESUME="${RESUME:-0}"
module purge
module load Umbrella/2024
module load "${GA_PYTHON_MODULE:-Python/3.10.13}"
[[ -x "$PYTHON_BIN" ]] || { echo "Missing accessibility Python $PYTHON_BIN" >&2; exit 1; }
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] && (( WORKERS <= ${SLURM_CPUS_PER_TASK:-16} )) || { echo 'Invalid worker allocation' >&2; exit 1; }
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
ARGS=(--gnn-dir "$GNN_DATA" --evaluation "$EVALUATION" --checkpoint "$CHECKPOINT"
      --historical "$HISTORICAL_DATASET" --spatial-dir "$SPATIAL_DIR" --reference "$REFERENCE_FILE"
      --out "$OUTPUT" --workers "$WORKERS" --limit "$LIMIT" --floor "$FLOOR" --truth-policy "$TRUTH_POLICY")
[[ "$PLOTS" == 1 ]] || ARGS+=(--no-plots)
[[ "$RESUME" == 1 ]] && ARGS+=(--resume)
echo "$(date -Is) Ranking frozen checkpoint $CHECKPOINT; dataset=$GNN_DATA; evaluation=$EVALUATION; reference=$REFERENCE_FILE"
srun "$PYTHON_BIN" -u -m gnn_surrogate.evaluation.evaluate_fitness_trial08 "${ARGS[@]}"
