#!/bin/bash -l
#SBATCH --job-name=direct-access-eval
#SBATCH --partition=tue.gpu2.q,tue.gpu3.q
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=12:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/direct_access_eval_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/direct_access_eval_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
TRAIN_GNN="${TRAIN_GNN:-/vast.mnt/home/20201733/locarno_ETH_Model/gnn_training_tt_delay_expanded_v3}"
GNN_DATA="${GNN_DATA:-$TRAIN_GNN}"
VENV="${VENV:-$PROJECT_ROOT/.venv-gnn}"
ACC_LABELS="${ACC_LABELS:-$GNN_DATA/accessibility_targets}"
ACC_RUN="${ACC_RUN:-$TRAIN_GNN/runs/direct_accessibility_trial08}"
EVAL_OUT="${EVAL_OUT:-$ACC_RUN/evaluation_internal}"
module purge
module load Umbrella/2024
module load "${PYTHON_MODULE:-Python/3.11.3-GCCcore-12.3.0}"
source "$VENV/bin/activate"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1
args=()
if [[ "${EXTERNAL:-0}" == 1 ]]; then
  [[ "$GNN_DATA" != "$TRAIN_GNN" && "$EVAL_OUT" != "$ACC_RUN/evaluation_internal" ]] || { echo 'Set external GNN_DATA and separate EVAL_OUT'; exit 1; }
  args+=(--external)
fi
srun python -u -m gnn_surrogate.direct_accessibility.evaluate --gnn-dir "$GNN_DATA" --labels "$ACC_LABELS" \
  --checkpoint "$ACC_RUN/best.pt" --out "$EVAL_OUT" --device cuda "${args[@]}"
