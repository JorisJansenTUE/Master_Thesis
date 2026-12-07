"""Summarize paired generation-0 runtimes; no third-party dependencies."""
import csv
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1])

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

sur = {r['scenario']: r for r in read(root/'surrogate_gen0_evaluations.csv')}
rows, missing = [], []
for name, s in sur.items():
    path = root/name/'benchmark_timing.csv'
    if not path.exists():
        missing.append(name)
        continue
    m, = read(path)
    if m['scenario'] != name:
        raise ValueError(f'Scenario mismatch: {path}')
    rows.append(dict(scenario=name, host=m['host'], matsim_s=float(m['matsim_s']),
                     matsim_fitness_s=float(m['fitness_s']), matsim_total_s=float(m['total_s']),
                     surrogate_inference_s=float(s['inference_s']), surrogate_total_s=float(s['total_s'])))
print(f'Successful paired evaluations: {len(rows)}/{len(sur)}')
if missing:
    print('Missing / unsuccessful tasks:', ', '.join(missing))
if not rows:
    raise SystemExit('No successful pairs')
with (root/'paired_timing.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for k in ('matsim_s','matsim_fitness_s','matsim_total_s','surrogate_inference_s','surrogate_total_s'):
    v = [r[k] for r in rows]
    print(f'{k:25s}: mean={st.mean(v):8.2f} s | median={st.median(v):8.2f} s | SD={st.stdev(v) if len(v)>1 else 0:7.2f} s')
a = st.mean(r['matsim_total_s'] for r in rows)
b = st.mean(r['surrogate_total_s'] for r in rows)
print(f'Paired mean runtime ratio (MATSim / warm surrogate): {a/b:.2f}x')
g, = read(root/'surrogate_gen0_timings.csv')
print('\nArchived generation-0 timing fields:')
for k,v in g.items():
    print(f'{k}: {v}')
print('\nNote: surrogate total_s excludes persistent worker initialization/model loading;')
print('MATSim total_s includes worker startup and cleanup. Not an end-to-end GA speedup.')
