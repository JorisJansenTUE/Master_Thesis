#!/bin/bash -l
set -Eeuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$HPC_REPO"
# Same environment and worker submission as the existing MATSim GA.
module purge
module load Umbrella/2024
module load Python/3.10.13
module load EESSI/2026.06
module load Java/25.36
"$PYTHON_BIN" -m optimization.surrogate.verify_shortlist export --dataset "$SURROGATE_DATASET" --size "$SHORTLIST_SIZE"
flags=(); [[ "$GA_DELETE_RAW" != 1 ]] || flags+=(--delete-raw)
bash optimization/submit_generation.sh "$SURROGATE_DATASET/verification" "$SURROGATE_DATASET/verification/shortlist_${SHORTLIST_SIZE}.txt" "$MATSIM_CONFIG" "$MATSIM_POPULATION" "$MATSIM_JAR" "$PYTHON_BIN" "$GA_MAX_PARALLEL" "${flags[@]}" "$@"
