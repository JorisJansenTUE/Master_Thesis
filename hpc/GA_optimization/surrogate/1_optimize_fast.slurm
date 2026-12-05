#!/bin/bash -l
#SBATCH --job-name=ga-tt-v3-fast
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=82
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/ga-tt-v3-fast_%j.out
#SBATCH --error=slurm_logs/ga-tt-v3-fast_%j.err
set -Eeuo pipefail
# Separate cold-start search; explicit env overrides remain supported.
export GA_SEED="${GA_SEED:-321}"
export WORKERS="${WORKERS:-80}"
export THREADS_PER_WORKER="${THREADS_PER_WORKER:-2}"
export SURROGATE_DATASET="${SURROGATE_DATASET:-${BASE:-$HOME/locarno_ETH_Model}/GA_surrogate/tt_v3_${GA_BUDGET_M:-50000}m_seed${GA_SEED}_fast}"
source "$SLURM_SUBMIT_DIR/hpc/GA_optimization/surrogate/config.sh"
module purge
module load Umbrella/2024
module load Python/3.11.3-GCCcore-12.3.0
cd "$HPC_REPO"
(( WORKERS * THREADS_PER_WORKER < SLURM_CPUS_PER_TASK )) || { echo 'Reserve at least one CPU for controller'; exit 1; }
mkdir -p "$SURROGATE_DATASET"
exec 9>"$SURROGATE_DATASET/.surrogate_controller.lock"
flock -n 9 || { echo 'Another controller is running'; exit 1; }
# Capture the Java module environment once, in an isolated subshell.
# Workers invoke Java with this environment, never loading modules themselves.
export PYTHONHASHSEED=0
export SURROGATE_JAVA_ENV
SURROGATE_JAVA_ENV=$(mktemp "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ga-java.XXXXXXXX")
trap 'rm -f -- "$SURROGATE_JAVA_ENV"' EXIT
(
    set +u  # match the standalone wrapper's module-loading environment
    module purge
    module load EESSI/2026.06
    module load Java/25.36
    /usr/bin/env -0 > "$SURROGATE_JAVA_ENV"
)
# Test module isolation before spending time preparing candidates.
"$JAVA_WRAPPER" -version
"$GNN_PYTHON" -c 'import torch, shapely; import optimization.surrogate.run_fast'
ARGS=(--dataset "$SURROGATE_DATASET" --baseline "$HISTORICAL_BASELINE" --reference "$REFERENCE_FILE" --spatial-dir "$SPATIAL_DIR" --gnn-dir "$GNN_DATA" --checkpoint "$CHECKPOINT" --matsim-jar "$MATSIM_JAR" --java "$JAVA_WRAPPER" --budget "$GA_BUDGET_M" --population "$GA_POPULATION" --generations "$GA_GENERATIONS" --seed "$GA_SEED" --elites "$GA_ELITES" --immigrants "$GA_IMMIGRANTS" --workers "$WORKERS" --threads "$THREADS_PER_WORKER" --stop-margin-min "$GA_STOP_MARGIN_MIN")
# Cold start by default; give explicit existing warm-start manifest to opt in.
[[ -z "${SURROGATE_WARM_START:-}" ]] || ARGS+=(--warm-start "$SURROGATE_WARM_START")
"$GNN_PYTHON" -u -m optimization.surrogate.run_fast "${ARGS[@]}" --export-every "${EXPORT_EVERY:-20}"
