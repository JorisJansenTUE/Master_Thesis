#!/bin/bash -l
#SBATCH --job-name=direct-fitness-gnn
#SBATCH --partition=tue.gpu2.q,tue.gpu3.q
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=48:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/direct_train_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/direct_train_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
GNN_DATA="${GNN_DATA:-/vast.mnt/home/20201733/locarno_ETH_Model/gnn_training_tt_delay_expanded_v3}"
VENV="${VENV:-$PROJECT_ROOT/.venv-gnn}"
LABELS="${LABELS:-$GNN_DATA/fitness_targets}"
DELAY_CHECKPOINT="${DELAY_CHECKPOINT:-$GNN_DATA/runs/tt_delay_trial08_added/best.pt}"
RUN_DIR="${RUN_DIR:-$GNN_DATA/runs/direct_fitness_trial08}"
module purge
module load Umbrella/2024
module load "${PYTHON_MODULE:-Python/3.11.3-GCCcore-12.3.0}"
source "$VENV/bin/activate"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1
srun python -u -m gnn_surrogate.direct_fitness.train --gnn-dir "$GNN_DATA" --labels "$LABELS" \
  --delay-checkpoint "$DELAY_CHECKPOINT" --out "$RUN_DIR" --device cuda
