"""Export and collect a frozen top-X MATSim shortlist without altering GA scores."""
import argparse
import csv
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from optimization import run as ga, fitness_trial08 as trial, warm_start as warm
from network_sampling.dataset.generate import SCENARIO_FILES


def export(dataset,state,size):
    if state['phase']!='complete': raise ValueError('Finish surrogate optimisation before verification')
    if size<1: raise ValueError('Positive shortlist size required')
    out=dataset/'verification'; out.mkdir(exist_ok=True)
    ranked=sorted(((key,item) for key,item in state['archive'].items() if item.get('fitness_source')=='surrogate_tt' and item['fitness']>=0),key=lambda pair:(-pair[1]['fitness'],pair[0]))[:size]
    if not ranked: raise ValueError('No valid predicted candidates')
    rows=[dict(predicted_rank=i,config_hash=k,scenario=x['scenario'],predicted_fitness=x['fitness'],generation=x['created_generation'],budget_used_m=x['budget_used_m'],**{'predicted_'+c['mode']+'_score':c['mode_score'] for c in x['components']}) for i,(k,x) in enumerate(ranked,1)]
    selection=out/f'shortlist_{size}.json'
    payload=dict(evaluation_provenance=state['evaluation_provenance'],rows=rows)
    if selection.exists() and ga._json(selection)!=payload: raise ValueError('Frozen shortlist differs')
    for f in ('dataset_manifest.json','street_segments.csv.gz'):
        if not (out/f).exists(): shutil.copy2(dataset/f,out/f)
        elif trial.sha(out/f)!=trial.sha(dataset/f): raise ValueError(f'Verification dataset mismatch: {f}')
    for r in rows:
        source=dataset/r['scenario']; dest=out/r['scenario']; dest.mkdir(exist_ok=True)
        if ga._json(source/'scenario.json')['config_hash']!=r['config_hash']: raise ValueError('Scenario fingerprint mismatch')
        for f in SCENARIO_FILES:
            if not (dest/f).exists(): shutil.copy2(source/f,dest/f)
            elif trial.sha(dest/f)!=trial.sha(source/f): raise ValueError(f'Verification scenario mismatch: {dest/f}')
    ga._write(selection,payload)
    (out/f'shortlist_{size}.txt').write_text(''.join(r['scenario']+'\n' for r in rows))
    print(f'Exported {len(rows)} scenarios to {out}',flush=True)


def verify_one(task):
    scenario, spatial, ref, expected = task
    stage=ga._status_for(scenario)
    if stage!='completed': return stage,None,None
    status=ga._json(scenario/'run_status.json')
    for f,v in expected.items():
        if v is not None and status.get(f)!=v: return 'settings_mismatch',None,f
    score,error=warm._score_worker((scenario,spatial,ref,False))
    return ('verified',score,None) if error is None else ('scoring_error',None,str(error))


def collect(dataset,state,size,workers):
    out=dataset/'verification'
    payload=ga._json(out/f'shortlist_{size}.json')
    if payload['evaluation_provenance']!=state['evaluation_provenance']: raise ValueError('Shortlist provenance mismatch')
    ref=Path(state['reference']); spatial=Path(state['spatial_dir'])
    if trial.sha(ref)!=state['reference_sha256'] or trial.sha(trial.mask_path(ref))!=state['attachment_sha256']: raise ValueError('Reference changed')
    trial.validate_reference(ref,spatial)
    rows=payload['rows']
    for row in rows:
        for f in SCENARIO_FILES:
            if trial.sha(out/row['scenario']/f)!=trial.sha(dataset/row['scenario']/f): raise ValueError('Verification scenario inputs changed')
    tasks=[(out/r['scenario'],spatial,ref,state['expected_simulation']) for r in rows]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row,(status,score,error) in zip(rows,pool.map(verify_one,tasks)):
            row.update(status=status,error=error,verified_fitness=None,fitness_error=None,verified_rank=None)
            if score is not None:
                row.update(verified_fitness=score['fitness'],fitness_error=row['predicted_fitness']-score['fitness'],**{'verified_'+c['mode']+'_score':c['mode_score'] for c in score['components']})
    ranked=sorted([r for r in rows if r['status']=='verified'],key=lambda r:(-r['verified_fitness'],r['config_hash']))
    for i,r in enumerate(ranked,1): r['verified_rank']=i
    fields=list(dict.fromkeys(k for r in rows for k in r))
    path=out/f'verified_fitness_{size}.csv'; tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)
    ga._write(out/f'verification_summary_{size}.json',dict(selected=len(rows),verified=len(ranked),status_counts={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})},best_verified=ranked[0] if ranked else None))
    print(path,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['export','collect']); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--size',type=int,default=80); p.add_argument('--workers',type=int,default=16); a=p.parse_args()
    state=ga._json(a.dataset/ga.STATE_FILE)
    if state.get('evaluation_backend')!='surrogate_tt': raise ValueError('Not a surrogate GA')
    if a.action=='export': export(a.dataset,state,a.size)
    else: collect(a.dataset,state,a.size,a.workers)

if __name__=='__main__': main()
