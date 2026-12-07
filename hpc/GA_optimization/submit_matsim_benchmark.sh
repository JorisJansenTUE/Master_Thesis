#!/bin/bash -l
# Run from the repository root, not from this script's directory.
set -Eeuo pipefail
source hpc/GA_optimization/hpc_config.sh
cd "$HPC_REPO"
SOURCE="${SURROGATE_DATASET:-$BASE/GA_surrogate/tt_v3_50km_seed321_fast}"
BENCHMARK="${BENCHMARK_DATASET:-$BASE/GA_Optimization/benchmark_matsim_$(basename "$SOURCE")_gen0}"
export HPC_REPO PYTHON_BIN REFERENCE_FILE SPATIAL_DIR MATSIM_CONFIG MATSIM_POPULATION MATSIM_JAR
export GA_REPO_ROOT="$HPC_REPO"
module purge
module load Umbrella/2024
module load Python/3.10.13

# Copy only prepared scenario inputs: never copy simulation or fitness caches.
"$PYTHON_BIN" - "$SOURCE" "$BENCHMARK" <<'PY'
import csv, hashlib, json, os, shutil, sys
from pathlib import Path
src, dst = (Path(p).resolve() for p in sys.argv[1:])
state = json.loads((src/'optimization_state.json').read_text())
if state.get('evaluation_backend') != 'surrogate_tt':
    raise SystemExit('Not a TT surrogate archive')
archive = state['archive']
names = (src/'generation_000.txt').read_text().split()
if len(names) != 80 or len(set(names)) != 80 or state['population_size'] != 80:
    raise SystemExit('Expected exactly 80 distinct initial scenarios')
by_name = {v['scenario']: (k, v) for k,v in archive.items() if v.get('scenario')}
with (src/'surrogate_evaluations.csv').open() as f:
    rows = [r for r in csv.DictReader(f) if int(r['generation']) == 0]
if len(rows) != 80 or {r['scenario'] for r in rows} != set(names):
    raise SystemExit('Generation 0 timing records do not match the manifest')
with (src/'surrogate_generation_timings.csv').open() as f:
    gen = [r for r in csv.DictReader(f) if int(r['generation']) == 0]
if len(gen) != 1 or int(gen[0]['new_surrogate_evaluations']) != 80:
    raise SystemExit('Missing complete generation 0 timing record')
if int(gen[0]['reused_evaluations']) != 0:
    raise SystemExit('Generation 0 contains reused scores')
for field, env in [('reference','REFERENCE_FILE'), ('spatial_dir','SPATIAL_DIR')]:
    if Path(state[field]).resolve() != Path(os.environ[env]).resolve():
        raise SystemExit(f'Archive {field} differs from benchmark configuration')
for field, env in [('last_iteration','GA_LAST_ITERATION'), ('linkstats_interval','GA_LINKSTATS_INTERVAL'), ('linkstats_average_iterations','GA_LINKSTATS_AVERAGE_ITERATIONS')]:
    if int(state['expected_simulation'][field]) != int(os.environ[env]):
        raise SystemExit(f'MATSim setting mismatch: {field}')
ref = Path(os.environ['REFERENCE_FILE'])
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()
if sha(ref) != state['reference_sha256'] or sha(ref.with_name(ref.stem+'_attachments.json')) != state['attachment_sha256']:
    raise SystemExit('Trial 08 reference or attachment mask changed')
if sha(Path(os.environ['MATSIM_JAR'])) != state['evaluation_provenance']['jar']:
    raise SystemExit('MATSim JAR differs from archived surrogate provenance')
files = ('network.xml.gz','transit_schedule.xml.gz','interventions.json','link_mapping.csv.gz','scenario.json')
for name in names:
    key, entry = by_name[name]
    meta = json.loads((src/name/'scenario.json').read_text())
    if entry.get('fitness_source') != 'surrogate_tt' or int(entry['evaluated_generation']) != 0 or meta['config_hash'] != key or meta['id'] != name:
        raise SystemExit(f'Archive mismatch: {name}')
    for f in files:
        if not (src/name/f).is_file():
            raise SystemExit(f'Missing {src/name/f}')
# A fresh destination is mandatory, including for previously completed benchmarks.
dst.mkdir(parents=True, exist_ok=False)
for f in ('dataset_manifest.json','street_segments.csv.gz'):
    shutil.copy2(src/f,dst/f)
for name in names:
    (dst/name).mkdir()
    for f in files:
        shutil.copy2(src/name/f,dst/name/f)
(dst/'benchmark_manifest.txt').write_text(''.join(str(dst/n)+'\n' for n in names))
(dst/'benchmark_source.txt').write_text(str(src)+'\n')
for filename, records in [('surrogate_gen0_evaluations.csv',rows),('surrogate_gen0_timings.csv',gen)]:
    with (dst/filename).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
(dst/'slurm_logs').mkdir()
print(f'Prepared {len(names)} fresh benchmark scenarios in {dst}')
PY
JOB_ID=$(sbatch --parsable --export=ALL --array=0-79%80 \
    --output="$BENCHMARK/slurm_logs/%A_%a.out" \
    --error="$BENCHMARK/slurm_logs/%A_%a.err" \
    hpc/GA_optimization/benchmark_matsim.slurm "$BENCHMARK")
printf '%s\n' "${JOB_ID%%;*}" > "$BENCHMARK/slurm_job_id.txt"
echo "Submitted benchmark array $JOB_ID"
echo "Results: $BENCHMARK"
