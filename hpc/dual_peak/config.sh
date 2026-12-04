#!/usr/bin/env bash
# New experiment only. Existing v3 and independent dataset paths are input-only.
PROJECT_ROOT="${PROJECT_ROOT:-/vast.mnt/home/20201733/Master_Thesis}"
source "$PROJECT_ROOT/hpc/GA_optimization/hpc_config.sh"
PARENT_GNN="${PARENT_GNN:-$BASE/gnn_training_tt_delay_expanded_v3}"
EXTERNAL_GNN="${EXTERNAL_GNN:-$BASE/gnn_training_tt_delay_trial08_seed123_test}"
DUAL_DATA="${DUAL_DATA:-$BASE/gnn_training_tt_delay_dual_peak}"
DUAL_EXTERNAL="${DUAL_EXTERNAL:-$BASE/gnn_training_tt_delay_dual_peak_seed123_test}"
DELAY_CHECKPOINT="${DELAY_CHECKPOINT:-$PARENT_GNN/runs/tt_delay_trial08_added/best.pt}"
VENV="${VENV:-$PROJECT_ROOT/.venv-gnn}"
DUAL_RUN_TAG="${DUAL_RUN_TAG:-tt_delay_dual_peak_001}"
DUAL_RUN="$DUAL_DATA/runs/$DUAL_RUN_TAG"
DUAL_CHECKPOINT="$DUAL_RUN/best.pt"
DATASET="${DATASET:-internal}"
case "$DATASET" in
  internal) SOURCE_GNN="$PARENT_GNN"; SIDECAR="$DUAL_DATA" ;;
  external) SOURCE_GNN="$EXTERNAL_GNN"; SIDECAR="$DUAL_EXTERNAL" ;;
  *) echo 'DATASET must be internal or external' >&2; exit 1 ;;
esac
EVAL_TAG="${EVAL_TAG:-$DUAL_RUN_TAG}"
EVAL_OUT="$SIDECAR/evaluation/$EVAL_TAG"
RANK_TAG="${RANK_TAG:-$EVAL_TAG}"
RANK_OUT="$SIDECAR/ranking/$RANK_TAG"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
