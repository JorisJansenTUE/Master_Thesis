#!/bin/bash
# Shared baseline, spatial reference and MATSim settings from existing GA.
source "$(dirname "${BASH_SOURCE[0]}")/../hpc_config.sh"
GNN_DATA="${GNN_DATA:-$BASE/gnn_training_tt_delay_expanded_v3}"
CHECKPOINT="${CHECKPOINT:-$GNN_DATA/runs/tt_delay_trial08_added/best.pt}"
GNN_PYTHON="${GNN_PYTHON:-$HPC_REPO/.venv-gnn/bin/python}"
SURROGATE_DATASET="${SURROGATE_DATASET:-$BASE/GA_surrogate/tt_v3_${GA_BUDGET_M}m_seed${GA_SEED}}"
SHORTLIST_SIZE="${SHORTLIST_SIZE:-80}"
WORKERS="${WORKERS:-16}"
THREADS_PER_WORKER="${THREADS_PER_WORKER:-1}"
JAVA_WRAPPER="$HPC_REPO/hpc/GA_optimization/surrogate/java_eessi.sh"
