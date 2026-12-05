#!/usr/bin/env bash
# Reuse existing sidecar data, with fresh run/evaluation tags only.
LOSS="${LOSS:?Set LOSS=mse or LOSS=huber}"
case "$LOSS" in mse|huber) ;; *) echo 'LOSS must be mse or huber' >&2; exit 1 ;; esac
# Always derive the run from the selected loss, not an inherited old tag.
DUAL_RUN_TAG="tt_delay_dual_peak_compact_${LOSS}_001"
EVAL_TAG="${DUAL_RUN_TAG}_cpu_parallel"
RANK_TAG="$EVAL_TAG"
source "$PROJECT_ROOT/hpc/dual_peak/config.sh"
