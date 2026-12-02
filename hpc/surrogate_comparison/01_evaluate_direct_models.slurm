#!/bin/bash -l
#SBATCH --job-name=compare-direct
#SBATCH --partition=tue.gpu2.q,tue.gpu3.q
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=12:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/compare_direct_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/compare_direct_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
BASE="${BASE:-/vast.mnt/home/20201733/locarno_ETH_Model}"
TRAIN_GNN="${TRAIN_GNN:-$BASE/gnn_training_tt_delay_expanded_v3}"
GNN_DATA="${GNN_DATA:-$TRAIN_GNN}"
ACC_RUN="${ACC_RUN:-$TRAIN_GNN/runs/direct_accessibility_trial08}"
FIT_RUN="${FIT_RUN:-$TRAIN_GNN/runs/direct_fitness_trial08}"
DELAY_CHECKPOINT="${DELAY_CHECKPOINT:-$TRAIN_GNN/runs/tt_delay_trial08_added/best.pt}"
VENV="${VENV:-$PROJECT_ROOT/.venv-gnn}"
module purge
module load Umbrella/2024
module load "${PYTHON_MODULE:-Python/3.11.3-GCCcore-12.3.0}"
source "$VENV/bin/activate"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1
args=(); label=internal
if [[ "${EXTERNAL:-0}" == 1 ]]; then
  [[ "$GNN_DATA" != "$TRAIN_GNN" ]] || { echo 'Set external GNN_DATA'; exit 1; }
  args+=(--external); label=external
fi
OUT="${OUT:-$TRAIN_GNN/comparison_predictions/$label}"
mkdir -p "$OUT"
srun python -u -m gnn_surrogate.direct_accessibility.evaluate --gnn-dir "$GNN_DATA" --labels "$GNN_DATA/accessibility_targets" --checkpoint "$ACC_RUN/best.pt" --out "$OUT/accessibility" --device cuda "${args[@]}"
srun python -u -m gnn_surrogate.surrogate_comparison.evaluate_fitness --training "$TRAIN_GNN" --gnn-dir "$GNN_DATA" --labels "$GNN_DATA/accessibility_targets" --checkpoint "$FIT_RUN/best.pt" --delay-checkpoint "$DELAY_CHECKPOINT" --out "$OUT/fitness" --device cuda "${args[@]}"
if [[ "${BENCHMARK:-1}" == 1 ]]; then
  srun python -u -m gnn_surrogate.surrogate_comparison.benchmark --gnn-dir "$GNN_DATA" --delay "$DELAY_CHECKPOINT" --accessibility "$ACC_RUN/best.pt" --fitness "$FIT_RUN/best.pt" --out "$OUT/forward_benchmark"
fi
