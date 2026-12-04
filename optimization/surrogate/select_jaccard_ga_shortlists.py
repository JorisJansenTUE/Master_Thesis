#!/usr/bin/env python3
"""Freeze equal-budget Jaccard shortlists; export their union for existing collector.
Run from repository root after all previous verification arrays have finished.
Requires the existing select_diverse_ga_shortlist and select_rank_ga_shortlist modules.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from optimization.surrogate.select_diverse_ga_shortlist import keys, jac
from optimization.surrogate.select_rank_ga_shortlist import (FILES, read, sha, status,
    check_copy, copy_missing, atomic_text)

DESIGNS = [('fitness_only', 80, None), ('jaccard_085', 1, .85),
           ('jaccard_070', 1, .70), ('jaccard_060', 1, .60),
           ('hybrid_20_60', 20, .70)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--preview', action='store_true')
    a = p.parse_args()
    root = a.dataset.resolve(); out = root/'verification'
    state_path = root/'optimization_state.json'; state = read(state_path)
    if state.get('phase') != 'complete' or state.get('evaluation_backend') != 'surrogate_tt':
        raise ValueError('Expected completed surrogate_tt optimisation')
    ranked = sorted(((k,e) for k,e in state['archive'].items()
        if e.get('fitness_source') == 'surrogate_tt' and e.get('fitness') is not None
        and math.isfinite(e['fitness']) and e['fitness'] >= 0),
        key=lambda x:(-x[1]['fitness'],x[0]))
    if len(ranked)<80 or len({e['scenario'] for _,e in ranked})!=len(ranked):
        raise ValueError('Insufficient or duplicate archive candidates')
    orig = read(out/'shortlist_80.json')
    if orig['evaluation_provenance'] != state['evaluation_provenance'] or [r['config_hash'] for r in orig['rows']] != [k for k,_ in ranked[:80]]:
        raise ValueError('Original top 80 differs from ranked archive')
    # Intern exact intervention keys into integers to reduce repeated set work.
    vocabulary = {}; ivs=[]
    for _,e in ranked:
        ivs.append(frozenset(vocabulary.setdefault(x,len(vocabulary)) for x in keys(e['interventions'])))
    strategies={}; union={}
    print(f'Valid archive candidates: {len(ranked):,}',flush=True)
    print('Strategy | Selected | New | Completed | Failed | Running | Mean J | Max J | Last rank',flush=True)
    for label, prefix, cap in DESIGNS:
        chosen=list(range(prefix))
        if cap is not None:
            for i in range(prefix,len(ranked)):
                if all(jac(ivs[i],ivs[j]) <= cap for j in chosen):
                    chosen.append(i)
                    if len(chosen)==80: break
        if len(chosen)!=80:
            raise ValueError(f'{label}: only {len(chosen)} eligible candidates; no files written; do not silently relax cap')
        sims=[jac(ivs[i],ivs[j]) for pos,i in enumerate(chosen) for j in chosen[:pos]]
        rows=[]; counts=Counter()
        for pos,i in enumerate(chosen,1):
            k,e=ranked[i]; name=e['scenario']
            if not name.startswith('ga_') or Path(name).name!=name: raise ValueError(f'Bad scenario {name}')
            row=dict(predicted_rank=i+1,config_hash=k,scenario=name,predicted_fitness=e['fitness'],
                     generation=e['created_generation'],evaluated_generation=e.get('evaluated_generation'),budget_used_m=e['budget_used_m'])
            row.update({'predicted_'+c['mode']+'_score':c['mode_score'] for c in e['components']})
            union[k]=row
            rows.append(dict(row,selection_order=pos,max_similarity_to_prior=max((jac(ivs[i],ivs[j]) for j in chosen[:pos-1]),default=0.0)))
            counts[status(out/name)]+=1
        strategies[label]=dict(unrestricted_prefix=prefix,similarity_cap=cap,mean_pairwise_jaccard=sum(sims)/len(sims),max_pairwise_jaccard=max(sims),rows=rows)
        print(f'{label:16s} | {len(rows):3d} | {counts["new"]:3d} | {counts["completed"]:3d} | {counts["failed"]:3d} | {counts["running"]:3d} | {sum(sims)/len(sims):.4f} | {max(sims):.4f} | {chosen[-1]+1}',flush=True)
    rows=sorted(union.values(),key=lambda r:r['predicted_rank']); size=len(rows)
    # The existing collector uses numeric sizes as filenames. Never overwrite another experiment.
    if size in (40,80,400,480): raise ValueError(f'Union size {size} collides with existing experiment; no files written')
    payload=dict(evaluation_provenance=state['evaluation_provenance'],rows=rows,
                 selection_method='equal_budget_jaccard_union',archive_sha256=sha(state_path))
    design=dict(archive_sha256=payload['archive_sha256'],evaluation_provenance=state['evaluation_provenance'],
        eligible_archive_size=len(ranked),union_size=size,strategies=strategies,
        similarity_definition='unweighted exact (segment_id, intervention_type, road_space_variant, sorted target_link_ids)')
    selection=out/f'shortlist_{size}.json'; manifest=out/f'shortlist_{size}.txt'
    design_path=out/'jaccard_selection_design.json'; size_path=out/'jaccard_union_size.txt'
    todo_path=out/'jaccard_union_new.txt'; manifest_text=''.join(r['scenario']+'\n' for r in rows)
    for path, obj in [(selection,payload),(design_path,design)]:
        if path.exists() and read(path)!=obj: raise ValueError(f'Refusing to overwrite {path}')
    for path, value in [(manifest,manifest_text),(size_path,str(size)+'\n')]:
        if path.exists() and path.read_text()!=value: raise ValueError(f'Refusing to overwrite {path}')
    counts=Counter(status(out/r['scenario']) for r in rows)
    print(f'Union: {size} unique; new: {counts["new"]}; completed: {counts["completed"]}; failed: {counts["failed"]}; running: {counts["running"]}',flush=True)
    if a.preview: print('Preview only: nothing written.'); return
    if counts['running']: raise ValueError('Existing verification tasks running')
    shared=('dataset_manifest.json','street_segments.csv.gz')
    for f in shared: check_copy(root/f,out/f)
    for r in rows:
        src=root/r['scenario']; dst=out/r['scenario']; meta=read(src/'scenario.json')
        if meta['config_hash']!=r['config_hash'] or keys(read(src/'interventions.json'))!=keys(state['archive'][r['config_hash']]['interventions']):
            raise ValueError(f'Scenario fingerprint mismatch: {src}')
        for f in FILES: check_copy(src/f,dst/f)
    for f in shared: copy_missing(root/f,out/f)
    for r in rows:
        src=root/r['scenario']; dst=out/r['scenario']; dst.mkdir(exist_ok=True)
        for f in FILES: copy_missing(src/f,dst/f)
    for path,obj in [(selection,payload),(design_path,design)]: atomic_text(path,json.dumps(obj,indent=2,allow_nan=False)+'\n')
    atomic_text(manifest,manifest_text); atomic_text(size_path,str(size)+'\n')
    atomic_text(todo_path,''.join(r['scenario']+'\n' for r in rows if status(out/r['scenario'])=='new'))
    print(f'Frozen design: {design_path}\nCollect with SHORTLIST_SIZE={size}\nNew simulation manifest: {todo_path}')

if __name__=='__main__': main()
