#!/bin/bash -l
#SBATCH --job-name=compare-ud-spatial
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/compare_ud_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/compare_ud_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
source "$PROJECT_ROOT/hpc/GA_optimization/hpc_config.sh"
TRAIN_GNN="$BASE/gnn_training_tt_delay_expanded_v3"
TAG=tt_delay_trial08_added
case "${1:-}" in
  internal) GNN_DATA="$TRAIN_GNN" ;;
  external) GNN_DATA="$BASE/gnn_training_tt_delay_trial08_seed123_test" ;;
  *) echo 'Usage: sbatch 01_unchanged_delay.slurm internal|external' >&2; exit 1 ;;
esac
LABEL="$1"
EVALUATION="$GNN_DATA/runs/$TAG/evaluation_test_parallel"
RANKING="$GNN_DATA/runs/$TAG/ranking_trial08_production_freeflow"
if [[ -n "${UD_ROOT:-}" ]]; then
  OUT="$UD_ROOT/$LABEL"
else
  OUT="$TRAIN_GNN/comparison_predictions/$LABEL/unchanged_delay"
fi
module purge
module load Umbrella/2024
module load "${GA_PYTHON_MODULE:-Python/3.10.13}"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
srun "$PYTHON_BIN" -u "$PROJECT_ROOT/results/publication/unchanged_delay_spatial.py" \
  --gnn-dir "$GNN_DATA" --evaluation "$EVALUATION" --ranking "$RANKING" \
  --checkpoint "$TRAIN_GNN/runs/$TAG/best.pt" --spatial "$SPATIAL_DIR" \
  --reference "$REFERENCE_FILE" --labels "$GNN_DATA/accessibility_targets" \
  --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-32}"
