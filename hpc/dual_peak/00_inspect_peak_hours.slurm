#!/bin/bash -l
#SBATCH --job-name=dual-peak-inspect
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/dual_peak_inspect_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/dual_peak_inspect_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
source "$PROJECT_ROOT/hpc/dual_peak/config.sh"
module purge
module load Umbrella/2024
module load "${PYTHON_MODULE:-Python/3.11.3-GCCcore-12.3.0}"
cd "$PROJECT_ROOT"
"$VENV/bin/python" -u -m gnn_surrogate.dual_peak.prepare --gnn-dir "$PARENT_GNN" --baseline "$HISTORICAL_BASELINE" --inspect
