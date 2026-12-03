#!/usr/bin/env python3
"""Export a separate, diversity-constrained surrogate GA verification shortlist.

Does not alter optimisation_state.json, existing shortlists or failed runs.
Uses the existing verification collector's JSON schema and scenario files.
Run from the repo root, with the completed surrogate GA dataset as argument.
"""
import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

FILES = ('network.xml.gz', 'transit_schedule.xml.gz', 'interventions.json',
         'link_mapping.csv.gz', 'scenario.json')


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.digest()


def keys(records):
    return frozenset((str(i['segment_id']), i['intervention_type'],
                      i.get('road_space_variant') or '',
                      tuple(sorted(map(str, i.get('target_link_ids') or []))))
                     for i in records)


def jac(a, b):
    n = len(a & b)
    den = len(a) + len(b) - n
    return n / den if den else 1.0


def copy_checked(src, dst):
    if dst.exists():
        if digest(src) != digest(dst):
            raise ValueError(f'Existing file differs: {dst}')
    else:
        shutil.copy2(src, dst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--size', type=int, default=40)
    p.add_argument('--max-failed-similarity', type=float, default=.60)
    p.add_argument('--max-pair-similarity', type=float, default=.65)
    p.add_argument('--preview', action='store_true')
    a = p.parse_args()
    if a.size < 1 or a.size == 80:
        p.error('Choose a positive size other than 80 (original frozen shortlist).')
    if not all(0 <= v < 1 for v in (a.max_failed_similarity, a.max_pair_similarity)):
        p.error('Similarity thresholds must be in [0,1).')
    root = a.dataset.resolve()
    out = root / 'verification'
    state = read(root / 'optimization_state.json')
    original = read(out / 'shortlist_80.json')
    if state.get('phase') != 'complete' or state.get('evaluation_backend') != 'surrogate_tt':
        raise ValueError('Expected a completed surrogate_tt optimisation.')
    if original['evaluation_provenance'] != state['evaluation_provenance']:
        raise ValueError('Original shortlist provenance mismatch.')
    failed = []
    excluded = set()
    for r in original['rows']:
        name = r['scenario']
        excluded.add(name)
        folder = out / name
        if read(folder / 'run_status.json').get('state') != 'failed':
            raise ValueError(f'Original shortlist not entirely failed: {name}')
        failed.append(keys(read(folder / 'interventions.json')))
    if len(excluded) != 80:
        raise ValueError('Expected 80 original unique failed scenarios.')
    ranked = []
    for k, item in state['archive'].items():
        score = item.get('fitness')
        if item.get('fitness_source') != 'surrogate_tt' or score is None or not math.isfinite(score) or score < 0:
            continue
        ranked.append((k, item))
    ranked.sort(key=lambda pair: (-pair[1]['fitness'], pair[0]))
    selected, selected_keys = [], []
    for rank, (k, item) in enumerate(ranked, 1):
        name = item['scenario']
        if name in excluded or (out / name / 'run_status.json').exists():
            continue
        iv = keys(item['interventions'])
        if any(jac(iv, f) > a.max_failed_similarity for f in failed):
            continue
        if any(jac(iv, s) > a.max_pair_similarity for s in selected_keys):
            continue
        # Validate archive against the actual saved network intervention metadata.
        source = root / name
        if read(source / 'scenario.json')['config_hash'] != k or keys(read(source / 'interventions.json')) != iv:
            raise ValueError(f'Archive/scenario mismatch: {name}')
        for f in FILES:
            if not (source / f).is_file():
                raise ValueError(f'Missing prepared scenario file: {source / f}')
        selected.append(dict(predicted_rank=rank, config_hash=k, scenario=name,
                             predicted_fitness=item['fitness'], generation=item['created_generation'],
                             budget_used_m=item['budget_used_m'],
                             **{'predicted_'+c['mode']+'_score': c['mode_score'] for c in item['components']},
                             shortlist_rank=len(selected)+1,
                             max_similarity_to_failed=max(jac(iv, f) for f in failed)))
        selected_keys.append(iv)
        if len(selected) == a.size:
            break
    print(f'Valid surrogate-ranked archive: {len(ranked):,}; selected: {len(selected)}/{a.size}')
    print('Selection  Archive rank  Predicted fitness  Generation  Budget km  Max failed Jaccard')
    for r in selected:
        print(f"{r['shortlist_rank']:9d}  {r['predicted_rank']:12d}  {r['predicted_fitness']:17.8f}  {r['generation']:10d}  {r['budget_used_m']/1000:9.2f}  {r['max_similarity_to_failed']:18.3f}")
    if len(selected_keys) > 1:
        sim = [jac(x,y) for i,x in enumerate(selected_keys) for y in selected_keys[:i]]
        print(f'Mean pairwise Jaccard: {sum(sim)/len(sim):.4f}; maximum: {max(sim):.4f}')
    if len(selected) != a.size:
        raise SystemExit('Not enough qualifying candidates; no files written. Adjust size or thresholds explicitly.')
    if a.preview:
        print('Preview only: no files written.')
        return
    selection = out / f'shortlist_{a.size}.json'
    manifest = out / f'shortlist_{a.size}.txt'
    payload = dict(evaluation_provenance=state['evaluation_provenance'], rows=selected,
                   selection_method='greedy_predicted_fitness_with_jaccard_caps',
                   max_failed_similarity=a.max_failed_similarity, max_pair_similarity=a.max_pair_similarity,
                   original_failed_shortlist='shortlist_80.json')
    text = ''.join(r['scenario']+'\n' for r in selected)
    if selection.exists() and read(selection) != payload:
        raise ValueError(f'Refusing to overwrite existing shortlist: {selection}')
    if manifest.exists() and manifest.read_text() != text:
        raise ValueError(f'Refusing to overwrite existing manifest: {manifest}')
    for f in ('dataset_manifest.json', 'street_segments.csv.gz'):
        copy_checked(root/f, out/f)
    for r in selected:
        src = root / r['scenario']; dst = out / r['scenario']
        dst.mkdir(exist_ok=True)
        for f in FILES:
            copy_checked(src/f, dst/f)
    selection.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    manifest.write_text(text)
    print(f'Exported {len(selected)} scenarios to {manifest}')


if __name__ == '__main__':
    main()
