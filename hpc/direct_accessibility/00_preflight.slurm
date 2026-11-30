#!/bin/bash -l
#SBATCH --job-name=direct-access-preflight
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/direct_access_preflight_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/direct_access_preflight_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
GNN_DATA="${GNN_DATA:-/vast.mnt/home/20201733/locarno_ETH_Model/gnn_training_tt_delay_expanded_v3}"
VENV="${VENV:-$PROJECT_ROOT/.venv-gnn}"
ACC_LABELS="${ACC_LABELS:-$GNN_DATA/accessibility_targets}"
DELAY_CHECKPOINT="${DELAY_CHECKPOINT:-$GNN_DATA/runs/tt_delay_trial08_added/best.pt}"
ACC_RUN="${ACC_RUN:-$GNN_DATA/runs/direct_accessibility_trial08}"
module purge
module load Umbrella/2024
module load "${PYTHON_MODULE:-Python/3.11.3-GCCcore-12.3.0}"
source "$VENV/bin/activate"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS=1
srun python -u -m gnn_surrogate.direct_accessibility.preflight --gnn-dir "$GNN_DATA" --labels "$ACC_LABELS" --delay-checkpoint "$DELAY_CHECKPOINT" --out "$ACC_RUN" --scan-all
