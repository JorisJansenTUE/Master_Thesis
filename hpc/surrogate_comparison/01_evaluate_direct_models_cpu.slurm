#!/bin/bash -l
#SBATCH --job-name=compare-direct-cpu
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/compare_direct_cpu_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/compare_direct_cpu_%j.err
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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS=1
args=(); label=internal
if [[ "${EXTERNAL:-0}" == 1 ]]; then
  [[ "$GNN_DATA" != "$TRAIN_GNN" ]] || { echo 'Set external GNN_DATA'; exit 1; }
  args+=(--external); label=external
fi
OUT="${OUT:-$TRAIN_GNN/comparison_predictions/$label}"
mkdir -p "$OUT"
if [[ "${EVAL_ACCESSIBILITY:-1}" == 1 ]]; then
  srun python -u -m gnn_surrogate.direct_accessibility.evaluate --gnn-dir "$GNN_DATA" --labels "$GNN_DATA/accessibility_targets" --checkpoint "$ACC_RUN/best.pt" --out "$OUT/accessibility" --device cpu "${args[@]}"
fi
if [[ "${EVAL_FITNESS:-1}" == 1 ]]; then
  srun python -u -m gnn_surrogate.surrogate_comparison.evaluate_fitness --training "$TRAIN_GNN" --gnn-dir "$GNN_DATA" --labels "$GNN_DATA/accessibility_targets" --checkpoint "$FIT_RUN/best.pt" --delay-checkpoint "$DELAY_CHECKPOINT" --out "$OUT/fitness" --device cpu "${args[@]}"
fi
if [[ "${BENCHMARK:-0}" == 1 ]]; then
  srun python -u -m gnn_surrogate.surrogate_comparison.benchmark_cpu --gnn-dir "$GNN_DATA" --delay "$DELAY_CHECKPOINT" --accessibility "$ACC_RUN/best.pt" --fitness "$FIT_RUN/best.pt" --out "$OUT/forward_benchmark_cpu" --samples "${BENCHMARK_SAMPLES:-64}" --repeats "${BENCHMARK_REPEATS:-3}"
fi
