#!/bin/bash -l
#SBATCH --job-name=locarno-gnn-independent
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/gnn_independent_trial08_%j.out
#SBATCH --error=/vast.mnt/home/20201733/Master_Thesis/slurm_logs/gnn_independent_trial08_%j.err
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
BASE="${BASE:-/vast.mnt/home/20201733/locarno_ETH_Model}"
PARENT_GNN="${PARENT_GNN:-$BASE/gnn_training_tt_delay_expanded_v3}"
HISTORICAL_DATASET="${HISTORICAL_DATASET:-$BASE/training_dataset_v4}"
TEST_GA_DIR="${TEST_GA_DIR:-$BASE/GA_Optimization/ga_trial08_20min_park0_50km_seed123_test}"
EXTERNAL_GNN="${EXTERNAL_GNN:-$BASE/gnn_training_tt_delay_trial08_seed123_test}"
RUN_TAG="${RUN_TAG:-tt_delay_trial08_added}"
CHECKPOINT="${CHECKPOINT:-$PARENT_GNN/runs/$RUN_TAG/best.pt}"
HISTORY="${HISTORY:-$PARENT_GNN/runs/$RUN_TAG/history.csv}"
OUTPUT="${OUTPUT:-$EXTERNAL_GNN/runs/$RUN_TAG/evaluation_test_parallel}"
VENV="${VENV:-$PROJECT_ROOT/.venv-gnn}"
PREP_WORKERS="${PREP_WORKERS:-12}"
WORKERS="${WORKERS:-16}"
THREADS_PER_WORKER="${THREADS_PER_WORKER:-2}"
PLOTS="${PLOTS:-1}"
PREP_RESUME="${PREP_RESUME:-0}"
EVAL_RESUME="${EVAL_RESUME:-0}"
module purge
module load Umbrella/2024
module load "${PYTHON_MODULE:-Python/3.11.3-GCCcore-12.3.0}"
[[ -x "$VENV/bin/python" && -s "$CHECKPOINT" ]] || { echo 'Missing GNN Python or frozen checkpoint' >&2; exit 1; }
for x in "$PREP_WORKERS" "$WORKERS" "$THREADS_PER_WORKER"; do [[ "$x" =~ ^[1-9][0-9]*$ ]] || exit 1; done
(( PREP_WORKERS <= ${SLURM_CPUS_PER_TASK:-32} && WORKERS * THREADS_PER_WORKER <= ${SLURM_CPUS_PER_TASK:-32} )) || { echo 'Oversubscribed' >&2; exit 1; }
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
# The checkpoint stores its training/validation/test lists. Check against the
# exact parent manifest, not just model feature dimensions.
"$VENV/bin/python" - "$PARENT_GNN" "$CHECKPOINT" <<'PY_CHECK'
import sys, torch
from pathlib import Path
from gnn_surrogate.dataset.dataset import load_splits
parent, checkpoint = map(Path, sys.argv[1:])
ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
assert ck['splits'] == load_splits(parent/'splits.json'), 'Checkpoint does not belong to the frozen parent split'
print('Verified checkpoint training split', flush=True)
PY_CHECK
ARGS=(--parent-gnn "$PARENT_GNN" --historical "$HISTORICAL_DATASET" --test-ga "$TEST_GA_DIR" --out "$EXTERNAL_GNN" --workers "$PREP_WORKERS")
[[ "$PREP_RESUME" == 1 ]] && ARGS+=(--resume)
echo "$(date -Is) Preparing independent test: $TEST_GA_DIR; frozen inputs=$PARENT_GNN"
"$VENV/bin/python" -u "$PROJECT_ROOT/hpc/gnn_retraining/prepare_independent_trial08.py" "${ARGS[@]}"
export OMP_NUM_THREADS="$THREADS_PER_WORKER" MKL_NUM_THREADS="$THREADS_PER_WORKER"
ARGS=(--gnn-dir "$EXTERNAL_GNN" --splits "$EXTERNAL_GNN/splits.json" --checkpoint "$CHECKPOINT"
      --split test --out "$OUTPUT" --device cpu --history "$HISTORY"
      --workers "$WORKERS" --threads-per-worker "$THREADS_PER_WORKER" --save-predictions)
[[ "$PLOTS" == 1 ]] || ARGS+=(--no-plots)
[[ "$EVAL_RESUME" == 1 ]] && ARGS+=(--resume)
echo "$(date -Is) Independent link evaluation; checkpoint=$CHECKPOINT"
srun "$VENV/bin/python" -u -m gnn_surrogate.evaluation.evaluate "${ARGS[@]}"
echo "$(date -Is) COMPLETE: $OUTPUT/summary.json"
