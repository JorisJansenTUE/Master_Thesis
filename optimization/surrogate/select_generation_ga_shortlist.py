#!/usr/bin/env python3
"""Frozen generation-stratified verification sample from completed TT GA.
Uses newly evaluated candidates, not historical population membership.
Writes collector-compatible shortlist_N.json/.txt and a separate pending manifest.
No external Python dependencies, no changes to GA archive or prior shortlists.
"""
import argparse
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

FILES = ('network.xml.gz', 'transit_schedule.xml.gz', 'interventions.json',
         'link_mapping.csv.gz', 'scenario.json')
TARGETS = ('linkstats.txt.gz', 'output_detailed_link_statistics.csv.gz', 'modestats.csv')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def copy_checked(src, dst):
    if dst.exists():
        if sha(src) != sha(dst):
            raise ValueError(f'Existing verification input differs: {dst}')
    else:
        shutil.copy2(src, dst)


def status(folder):
    p = folder / 'run_status.json'
    if not p.exists():
        for name in ('population_routechecked.xml.gz', 'raw_output', 'targets'):
            x = folder / name
            if x.is_file() or (x.is_dir() and any(x.iterdir())):
                raise ValueError(f'Untracked previous output: {x}')
        return 'new'
    d = read(p)
    s = str(d.get('state', d.get('status', ''))).lower()
    if s in ('complete', 'completed'):
        if not all((folder / 'targets' / f).is_file() for f in TARGETS):
            raise ValueError(f'Completed scenario has incomplete targets: {folder}')
        return 'completed'
    if s in ('failed', 'running'):
        return s
    raise ValueError(f'Unknown status {s}: {folder}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--checkpoints', type=int, default=20)
    p.add_argument('--seed', type=int, default=20261204)
    p.add_argument('--preview', action='store_true')
    a = p.parse_args()
    root = a.dataset.resolve()
    out = root / 'verification'
    state = read(root / 'optimization_state.json')
    if state.get('phase') != 'complete' or state.get('evaluation_backend') != 'surrogate_tt':
        raise ValueError('Expected completed surrogate_tt optimisation')
    ranked = []
    for key, entry in state['archive'].items():
        f = entry.get('fitness')
        if entry.get('fitness_source') == 'surrogate_tt' and f is not None and math.isfinite(f) and 0 <= f <= 1:
            ranked.append((key, entry))
    ranked.sort(key=lambda pair: (-pair[1]['fitness'], pair[0]))
    by_gen = defaultdict(list)
    names = set()
    for rank, (key, entry) in enumerate(ranked, 1):
        name = entry['scenario']
        if name in names:
            raise ValueError(f'Duplicate archive scenario: {name}')
        names.add(name)
        by_gen[int(entry['evaluated_generation'])].append((rank, key, entry))
    gens = sorted(int(r['generation']) for r in state['history'])
    if len(set(gens)) != len(gens) or not 2 <= a.checkpoints <= len(gens):
        raise ValueError('Invalid checkpoint count or generation history')
    checkpoints = [gens[round(i * (len(gens)-1)/(a.checkpoints-1))] for i in range(a.checkpoints)]
    size = 20 * len(checkpoints)
    if size in (40, 80):
        raise ValueError('Would collide with an earlier shortlist name')
    rng = random.Random(a.seed)
    rows = []
    print(f'Valid archive candidates: {len(ranked):,}; checkpoints: {checkpoints}')
    print('Generation | Eligible | Selected | New | Completed | Failed | Running')
    total = Counter()
    for gen in checkpoints:
        pool = by_gen[gen]
        n = len(pool)
        # Split rank order into three nearly equal strata. Best is a certainty
        # sample, while the other six upper-third candidates are random.
        hi, mid = (n+2)//3, (2*n+2)//3
        if hi < 7 or mid-hi < 7 or n-mid < 6:
            raise ValueError(f'Generation {gen}: too few newly evaluated candidates ({n}) for the fixed design')
        choices = [(0, 'high', True, 1.0)]
        choices += [(j, 'high', False, 6/(hi-1)) for j in rng.sample(range(1, hi), 6)]
        choices += [(j, 'middle', False, 7/(mid-hi)) for j in rng.sample(range(hi, mid), 7)]
        choices += [(j, 'low', False, 6/(n-mid)) for j in rng.sample(range(mid, n), 6)]
        counts = Counter()
        for j, stratum, best, prob in sorted(choices):
            rank, key, entry = pool[j]
            name = entry['scenario']
            source = root / name
            meta = read(source / 'scenario.json')
            if meta.get('config_hash') != key or meta.get('id') != name or meta.get('strategy') != 'ga':
                raise ValueError(f'Archive/scenario mismatch: {source}')
            for f in FILES:
                if not (source/f).is_file():
                    raise ValueError(f'Missing scenario input: {source/f}')
            counts[status(out/name)] += 1
            rows.append(dict(predicted_rank=rank, config_hash=key, scenario=name,
                predicted_fitness=entry['fitness'], generation=gen,
                created_generation=entry['created_generation'],
                generation_rank=j+1, generation_candidate_count=n,
                predicted_stratum=stratum, generation_best=best,
                inclusion_probability=prob, budget_used_m=entry['budget_used_m'],
                **{'predicted_'+c['mode']+'_score': c['mode_score'] for c in entry['components']}))
        total.update(counts)
        print(f'{gen:10d} | {n:8d} | {len(choices):8d} | {counts["new"]:3d} | {counts["completed"]:9d} | {counts["failed"]:6d} | {counts["running"]:7d}')
    if len(rows) != size or len({r['scenario'] for r in rows}) != size:
        raise ValueError('Sample is not unique or has unexpected size')
    payload = dict(evaluation_provenance=state['evaluation_provenance'], rows=rows,
                   selection_method='stratified_newly_evaluated_generation', seed=a.seed,
                   checkpoints=checkpoints, per_generation={'best':1,'other_high':6,'middle':7,'low':6})
    selection = out / f'shortlist_{size}.json'
    manifest = out / f'shortlist_{size}.txt'
    pending = out / f'generation_sample_{size}_new.txt'
    text = ''.join(r['scenario']+'\n' for r in rows)
    if selection.exists() and read(selection) != payload:
        raise ValueError(f'Refusing to overwrite different frozen shortlist: {selection}')
    if manifest.exists() and manifest.read_text() != text:
        raise ValueError(f'Refusing to overwrite different manifest: {manifest}')
    print(f'\nSelected: {size}; new: {total["new"]}; reuse completed: {total["completed"]}; already failed: {total["failed"]}; running: {total["running"]}')
    if a.preview:
        print('Preview only: nothing written.')
        return
    out.mkdir(exist_ok=True)
    for f in ('dataset_manifest.json', 'street_segments.csv.gz'):
        copy_checked(root/f, out/f)
    for row in rows:
        src = root/row['scenario']; dst = out/row['scenario']
        dst.mkdir(exist_ok=True)
        for f in FILES:
            copy_checked(src/f, dst/f)
    selection.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    manifest.write_text(text)
    # The existing submitter refuses failed/running entries. Keep these in
    # the scientific sample, but submit only new scenarios. No silent retries.
    todo = [r['scenario'] for r in rows if status(out/r['scenario']) == 'new']
    pending.write_text(''.join(name+'\n' for name in todo))
    print(f'Frozen sample: {selection}\nNew simulation manifest: {pending} ({len(todo)} entries)')


if __name__ == '__main__':
    main()
