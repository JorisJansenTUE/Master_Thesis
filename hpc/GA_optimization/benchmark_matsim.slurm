#!/bin/bash -l
#SBATCH --job-name=matsim-benchmark
#SBATCH --partition=mech-cst-mov.cpu.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:40:00
set -Eeuo pipefail
source "$SLURM_SUBMIT_DIR/hpc/GA_optimization/hpc_config.sh"
cd "$HPC_REPO"
export GA_REPO_ROOT="$HPC_REPO"
BENCHMARK="$(realpath "$1")"
MANIFEST="$BENCHMARK/benchmark_manifest.txt"
SCENARIO="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")"
[[ -d "$SCENARIO" && ! -e "$SCENARIO/run_status.json" && ! -e "$SCENARIO/benchmark_timing.csv" ]] || { echo "Missing scenario or previous evaluation: $SCENARIO" >&2; exit 1; }
START=$(date +%s.%N)
echo "Benchmarking $SCENARIO on $(hostname)"
# Existing worker: Java environment, connectivity check, population preparation,
# MATSim, compaction, raw-output cleanup. Identical production simulation flags.
/usr/bin/time -q -f '%e' -o "$SCENARIO/benchmark_matsim_s.txt" \
    /bin/bash -l optimization/submit_generation.sh --worker \
    "$MANIFEST" "$MATSIM_CONFIG" "$MATSIM_POPULATION" "$MATSIM_JAR" "$PYTHON_BIN" --delete-raw
# Existing Trial 08 evaluator: fresh routing, sufficiency score and output files.
module purge
module load Umbrella/2024
module load Python/3.10.13
/usr/bin/time -q -f '%e' -o "$SCENARIO/benchmark_fitness_s.txt" \
    "$PYTHON_BIN" -m optimization.fitness_trial08 \
    --scenario "$SCENARIO" --spatial-dir "$SPATIAL_DIR" --reference "$REFERENCE_FILE"
END=$(date +%s.%N)
TOTAL=$(awk -v start="$START" -v end="$END" 'BEGIN {printf "%.3f", end-start}')
printf 'scenario,host,matsim_s,fitness_s,total_s\n%s,%s,%s,%s,%s\n' \
    "$(basename "$SCENARIO")" "$(hostname)" \
    "$(cat "$SCENARIO/benchmark_matsim_s.txt")" \
    "$(cat "$SCENARIO/benchmark_fitness_s.txt")" "$TOTAL" \
    > "$SCENARIO/benchmark_timing.csv"
