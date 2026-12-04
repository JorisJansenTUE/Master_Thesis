#!/usr/bin/env python3
"""Audit missed high-fitness designs in a completed travel-time surrogate GA.

Freeze the original top 80 and select 400 additional designs by GLOBAL
surrogate rank. Census ranks 81--200; sample 100, 100, 80 without replacement
from ranks 201--500, 501--1500, and 1501--end respectively. Reuse existing
verification directories. Compatible with verify_shortlist collect --size 480.
Never change the optimisation state or previous shortlists.

Run only after earlier verification arrays have finished: a queued scenario
may not yet have a run_status.json. Failed scenarios are retained in the
sample, but are not automatically resubmitted.
"""
import argparse
import hashlib
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path

FILES = ('network.xml.gz', 'transit_schedule.xml.gz', 'interventions.json',
         'link_mapping.csv.gz', 'scenario.json')
TARGETS = ('linkstats.txt.gz', 'output_detailed_link_statistics.csv.gz', 'modestats.csv')
SIZE = 480


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_copy(src, dst):
    if not src.is_file():
        raise ValueError(f'Missing source file: {src}')
    if dst.exists() and (not dst.is_file() or sha(src) != sha(dst)):
        raise ValueError(f'Existing verification input differs: {dst}')


def copy_missing(src, dst):
    # The export preflight checks every existing destination before copying.
    if not dst.exists():
        shutil.copy2(src, dst)


def status(folder):
    p = folder / 'run_status.json'
    if not p.exists():
        for name in ('population_routechecked.xml.gz', 'raw_output', 'targets',
                     'routecheck.log', 'simulation.log'):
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


def atomic_text(path, text):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--seed', type=int, default=20261204)
    p.add_argument('--preview', action='store_true')
    a = p.parse_args()
    root = a.dataset.resolve()
    out = root / 'verification'
    state_path = root / 'optimization_state.json'
    state = read(state_path)
    if state.get('phase') != 'complete' or state.get('evaluation_backend') != 'surrogate_tt':
        raise ValueError('Expected completed surrogate_tt optimisation')

    # Same eligibility and deterministic ordering as the original exporter,
    # with a sanity check on the permitted fitness range.
    ranked = []
    for key, entry in state['archive'].items():
        if entry.get('fitness_source') != 'surrogate_tt' or entry.get('fitness') is None:
            continue
        f = entry['fitness']
        if f < 0:  # unsuccessful evaluations are not ranked candidates
            continue
        if not math.isfinite(f) or f > 1:
            raise ValueError(f'Invalid surrogate fitness for {key}: {f}')
        ranked.append((key, entry))
    ranked.sort(key=lambda pair: (-pair[1]['fitness'], pair[0]))
    n = len(ranked)
    if n < 1580:
        raise ValueError(f'Archive has {n} eligible candidates; need at least 1580 for the fixed design')
    if len({e['scenario'] for _, e in ranked}) != n:
        raise ValueError('Duplicate scenario IDs in ranked archive')

    # Anchor the audit to the actual original top-80 shortlist, not a
    # recomputed list that could silently differ from the original experiment.
    original = read(out / 'shortlist_80.json')
    if original['evaluation_provenance'] != state['evaluation_provenance']:
        raise ValueError('Original top-80 provenance differs from current GA state')
    old_rows = original['rows']
    expected = [(i, k, e['scenario'], e['fitness'])
                for i, (k, e) in enumerate(ranked[:80], 1)]
    actual = [(r['predicted_rank'], r['config_hash'], r['scenario'], r['predicted_fitness'])
              for r in old_rows]
    if actual != expected:
        raise ValueError('Original top 80 does not match the ranked archive')

    rng = random.Random(a.seed)
    strata = [
        ('top80', 1, 80, 80),
        ('rank81_200', 81, 200, 120),
        ('rank201_500', 201, 500, 100),
        ('rank501_1500', 501, 1500, 100),
        ('rank1501_end', 1501, n, 80),
    ]
    rows = []
    design = []
    total = Counter()
    print(f'Valid archive candidates: {n:,}')
    print('Archive ranks | Pool | Selected | New | Completed | Failed | Running | Inclusion probability')
    for label, lo, hi, count in strata:
        pool_size = hi - lo + 1
        prob = count / pool_size
        # Sample from the entire stratum irrespective of previous outcomes.
        # Prior MATSim success/failure never changes inclusion probabilities.
        picks = list(range(lo, hi+1)) if count == pool_size else sorted(rng.sample(range(lo, hi+1), count))
        design.append(dict(stratum=label, rank_min=lo, rank_max=hi,
                           population=pool_size, selected=count,
                           inclusion_probability=prob))
        counts = Counter()
        for rank in picks:
            key, entry = ranked[rank-1]
            name = entry['scenario']
            if not name.startswith('ga_') or Path(name).name != name:
                raise ValueError(f'Invalid scenario name: {name}')
            src = root / name
            dst = out / name
            meta = read(src / 'scenario.json')
            if meta.get('config_hash') != key or meta.get('id') != name or meta.get('strategy') != 'ga':
                raise ValueError(f'Archive/scenario mismatch: {src}')
            for f in FILES:
                if not (src / f).is_file():
                    raise ValueError(f'Missing input: {src/f}')
            counts[status(dst)] += 1
            row = dict(predicted_rank=rank, config_hash=key, scenario=name,
                       predicted_fitness=entry['fitness'],
                       generation=entry['created_generation'],
                       evaluated_generation=entry.get('evaluated_generation'),
                       budget_used_m=entry['budget_used_m'],
                       rank_stratum=label, stratum_population=pool_size,
                       stratum_sample_size=count, inclusion_probability=prob,
                       sampling_weight=1/prob, original_top80=rank <= 80)
            row.update({'predicted_'+c['mode']+'_score': c['mode_score']
                        for c in entry['components']})
            rows.append(row)
        total.update(counts)
        print(f'{lo:5d}-{hi:<5d} | {pool_size:4d} | {count:8d} | {counts["new"]:3d} | '
              f'{counts["completed"]:9d} | {counts["failed"]:6d} | {counts["running"]:7d} | {prob:.4f}')
    if len(rows) != SIZE or len({r['scenario'] for r in rows}) != SIZE:
        raise ValueError('Unexpected or duplicate sample')
    if [r['predicted_rank'] for r in rows[:200]] != list(range(1,201)):
        raise ValueError('Ranks 1--200 must be exhaustive')

    payload = dict(evaluation_provenance=state['evaluation_provenance'], rows=rows,
                   selection_method='global_predicted_rank_stratified_audit',
                   archive_sha256=sha(state_path), original_top80_sha256=sha(out/'shortlist_80.json'),
                   seed=a.seed, eligible_archive_size=n, strata=design)
    selection = out / f'shortlist_{SIZE}.json'
    manifest = out / f'shortlist_{SIZE}.txt'
    pending = out / f'rank_audit_{SIZE}_new.txt'
    text = ''.join(r['scenario']+'\n' for r in rows)
    if selection.exists() and read(selection) != payload:
        raise ValueError(f'Refusing to overwrite different frozen shortlist: {selection}')
    if manifest.exists() and manifest.read_text(encoding='utf-8') != text:
        raise ValueError(f'Refusing to overwrite different manifest: {manifest}')
    print(f'\nAudit: {SIZE} designs, including the original top 80.')
    print(f'New simulations: {total["new"]}; reuse completed: {total["completed"]}; '
          f'previously failed: {total["failed"]}; running: {total["running"]}')
    print('Failed cases are retained, not replaced. No outcomes used for sampling.')
    if a.preview:
        print('Preview only: nothing written.')
        return
    if total['running']:
        raise ValueError('Wait for existing verification jobs to finish before exporting')

    # Validate all existing files before writing any new inputs.
    shared = ('dataset_manifest.json', 'street_segments.csv.gz')
    for f in shared:
        check_copy(root/f, out/f)
    for row in rows:
        for f in FILES:
            check_copy(root/row['scenario']/f, out/row['scenario']/f)
    out.mkdir(exist_ok=True)
    for f in shared:
        copy_missing(root/f, out/f)
    for row in rows:
        src = root/row['scenario']
        dst = out/row['scenario']
        dst.mkdir(exist_ok=True)
        for f in FILES:
            copy_missing(src/f, dst/f)
    atomic_text(selection, json.dumps(payload, indent=2, allow_nan=False)+'\n')
    atomic_text(manifest, text)
    todo = [r['scenario'] for r in rows if status(out/r['scenario']) == 'new']
    atomic_text(pending, ''.join(name+'\n' for name in todo))
    print(f'Frozen audit: {selection}')
    print(f'New simulation manifest: {pending} ({len(todo)} entries)')


if __name__ == '__main__':
    main()
