#!/bin/bash -l
#SBATCH --job-name=ga-tt-inspect
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/ga-tt-inspect_%j.out
set -Eeuo pipefail
source "$SLURM_SUBMIT_DIR/hpc/GA_optimization/surrogate/config.sh"
module purge
module load Umbrella/2024
module load Python/3.11.3-GCCcore-12.3.0
cd "$HPC_REPO"
RANKING="${RANKING:-$GNN_DATA/runs/tt_delay_trial08_added/ranking_trial08_production_freeflow}"
"$GNN_PYTHON" -u -m optimization.surrogate.inspect_inference --gnn-dir "$GNN_DATA" --checkpoint "$CHECKPOINT" --reference "$REFERENCE_FILE" --spatial-dir "$SPATIAL_DIR" --ranking "$RANKING" --count 5
