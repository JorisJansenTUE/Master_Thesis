#!/bin/bash -l
#SBATCH --job-name=dual-peak-eval-par
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/dual_peak_eval_parallel_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/dual_peak_eval_parallel_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
# Keep a distinct output directory from the earlier CPU/GPU evaluators.
EVAL_TAG="${EVAL_TAG:-${DUAL_RUN_TAG:-tt_delay_dual_peak_001}_cpu_parallel}"
source "$PROJECT_ROOT/hpc/dual_peak/config.sh"
module purge
module load Umbrella/2024
module load "${PYTHON_MODULE:-Python/3.11.3-GCCcore-12.3.0}"
cd "$PROJECT_ROOT"
WORKERS="${WORKERS:-16}"
THREADS_PER_WORKER="${THREADS_PER_WORKER:-2}"
[[ "$WORKERS" =~ ^[1-9][0-9]*$ && "$THREADS_PER_WORKER" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid worker/thread counts' >&2; exit 1; }
if (( WORKERS * THREADS_PER_WORKER > SLURM_CPUS_PER_TASK )); then
    echo 'Workers x threads exceeds allocated CPUs' >&2; exit 1
fi
export OMP_NUM_THREADS="$THREADS_PER_WORKER" MKL_NUM_THREADS="$THREADS_PER_WORKER" OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
[[ -x "$VENV/bin/python" && -f "$DUAL_CHECKPOINT" ]] || { echo 'Missing Python or checkpoint' >&2; exit 1; }
echo "$(date -Is) dataset=$DATASET workers=$WORKERS threads=$THREADS_PER_WORKER out=$EVAL_OUT"
srun "$VENV/bin/python" -u -m gnn_surrogate.dual_peak.evaluate_parallel --gnn-dir "$SOURCE_GNN" --sidecar "$SIDECAR" --checkpoint "$DUAL_CHECKPOINT" --out "$EVAL_OUT" --workers "$WORKERS" --threads-per-worker "$THREADS_PER_WORKER"
