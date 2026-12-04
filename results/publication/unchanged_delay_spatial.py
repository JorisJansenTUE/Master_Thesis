"""Unchanged-delay ablation of travel_time_spatial.py. No neural inference, no truth routing.
Same Trial08 routing and free-flow floor as the existing TT comparison.
"""
from __future__ import annotations
import argparse, csv, json, sqlite3, fcntl, hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from accessibility.calculations.evaluate import calculate_accessibility
from accessibility.inputs.links.linkstats import LinkTravelTimes
from optimization import fitness_trial08 as trial
from gnn_surrogate.evaluation.evaluate_fitness_trial08 import _graph_nodes, _prediction_data, _paired_times, ref_and_mask, scenario_inputs
from gnn_surrogate.direct_accessibility.prepare import arrays
from gnn_surrogate.direct_accessibility.metrics import fitness_from_jobs

CTX=None

def init(g,e,s,r,hexids,maxjobs,floor):
    global CTX
    ref,mask=ref_and_mask(str(r),str(s))
    CTX=(g,e,s,ref,mask,hexids,maxjobs,floor)

def work(task):
    sid,source,old_provenance,previous=task
    g,e,s,ref,mask,hexids,maxjobs,floor=CTX
    predfile=e/'predictions'/f'{sid}.npz'
    hashes=scenario_inputs(source,predfile)
    if old_provenance is not None and hashes!=old_provenance:
        raise ValueError(f'Raw data or prediction changed since ranking: {sid}')
    if previous==hashes: return None
    t=perf_counter()
    observed=LinkTravelTimes.from_linkstats(source/'targets/linkstats.txt.gz',hour_start=trial.ROUTING['hour_start'],statistic=trial.ROUTING['linkstats_statistic'])
    pred=_prediction_data(str(e),sid)
    # Keep baseline congestion delay constant. The free-flow change is deterministic
    # and was saved by delay_reconstruction.py; never use observed delay as input.
    valid=pred['valid_mask']
    with np.load(g/'gnn_static/baseline_tt.npz',allow_pickle=False) as z:
        baseline_tt=z['baseline_tt_s'].astype(np.float32).astype(np.float64)
    ff_change=pred['freeflow_change_s'].astype(np.float64)
    if baseline_tt.shape!=valid.shape or ff_change.shape!=valid.shape or not np.isfinite(ff_change[valid]).all():
        raise ValueError(f'Invalid baseline/free-flow arrays: {sid}')
    pred['predicted_tt_s']=np.where(valid,baseline_tt+ff_change,np.nan)
    _,surrogate,_=_paired_times(source,_graph_nodes(str(g/'gnn_static/dual_nodes.csv.gz')),pred,observed,floor=floor)
    reconstruct=perf_counter()-t
    t=perf_counter()
    d=calculate_accessibility(source,s,thresholds_min=trial.THRESHOLDS,linkstats_override=surrogate,**trial.ROUTING)
    route=perf_counter()-t
    t=perf_counter()
    v,m=arrays(d,s,hexids,maxjobs)
    _,_,score=trial.score_rows(d,ref,mask,s)
    post=perf_counter()-t
    return sid,json.dumps(hashes,sort_keys=True),v.astype('<f8').tobytes(),m.tobytes(),score['fitness'],reconstruct,route,post

def read(p): return json.loads(p.read_text())
def write(p,x):
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');temp.replace(p)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('gnn-dir','evaluation','ranking','checkpoint','spatial','reference','labels','out'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=32);a=p.parse_args()
    g,e,r,ck,s,ref,l,o=(x.resolve() for x in (a.gnn_dir,a.evaluation,a.ranking,a.checkpoint,a.spatial,a.reference,a.labels,a.out))
    if a.workers<1: raise ValueError('Workers must be positive')
    if o in (g,e,r,ck,s,ref,l) or o.is_relative_to(e) or o.is_relative_to(r) or o.is_relative_to(l): raise ValueError('Use separate output directory')
    ids=read(g/'splits.json')['test']; cfg=read(r/'evaluation_config.json'); ec=read(e/'evaluation_config.json'); rm=read(r/'ranking_metrics.json') if (r/'ranking_metrics.json').is_file() else {}; lp=read(l/'provenance.json'); ls=read(l/'summary.json')
    if len(set(ids))!=len(ids) or not ids: raise ValueError('Invalid split')
    if cfg['truth_policy']!='production' or rm.get('pilot',False) or cfg['fitness_version']!=trial.FITNESS_VERSION or cfg['settings']!=trial.SETTINGS: raise ValueError('Require full production Trial08 ranking')
    if cfg['checkpoint_sha256']!=trial.sha(ck) or cfg['evaluation_config_sha256']!=trial.sha(e/'evaluation_config.json') or cfg['split_sha256']!=trial.sha(g/'splits.json') or cfg['manifest_sha256']!=trial.sha(g/'preparation_metadata/source_manifest.csv') or cfg['reference_sha256']!=trial.sha(ref) or cfg['mask_sha256']!=trial.sha(trial.mask_path(ref)): raise ValueError('Ranking provenance mismatch')
    if ec['scenario_ids']!=ids or ec['checkpoint_sha256']!=trial.sha(ck) or Path(ec['gnn_dir']).resolve()!=g or not ec['save_predictions']: raise ValueError('Saved predictions mismatch')
    if any(trial.sha(g/name)!=h for name,h in cfg['fixed_files'].items()): raise ValueError('Fixed files changed')
    if lp['fitness_version']!=trial.FITNESS_VERSION or lp['settings']!=trial.SETTINGS or lp['reference_sha256']!=trial.sha(ref) or lp['attachment_sha256']!=trial.sha(trial.mask_path(ref)) or lp['spatial_sha256']!=trial.spatial_hashes(s) or lp['splits_sha256']!=trial.sha(g/'splits.json') or ls['targets_sha256']!=trial.sha(l/'targets.npz'): raise ValueError('Ground-truth provenance mismatch')
    with np.load(l/'targets.npz',allow_pickle=False) as z:
        ix={sid:i for i,sid in enumerate(z['scenario_ids'].astype(str))}; take=[ix[sid] for sid in ids]
        actual=z['jobs'][take]; att=z['attached'][take]; fitness=z['fitness'][take]; baseline=z['baseline']; pop=z['population']; hexids=z['hex_ids']; modes=z['modes']
    if list(modes)!=list(trial.MODES) or actual.shape!=(len(ids),len(hexids),len(modes)): raise ValueError('Unexpected label shape/modes')
    ranking=pd.read_csv(r/'scenario_fitness.csv',dtype={'scenario':str}).set_index('scenario',verify_integrity=True)
    if set(ranking.index)!=set(ids) or not np.allclose(ranking.loc[ids,'fitness_matsim'],fitness,atol=1e-10,rtol=0): raise ValueError('Ground truth differs from ranking')
    if not np.allclose(fitness_from_jobs(actual,pop,lp['threshold_jobs']),fitness,atol=1e-10,rtol=0): raise ValueError('Ground truth scoring mismatch')
    if cfg['floor']!='freeflow': raise ValueError('Require the established TT free-flow floor')
    provenance=dict(version=1,method='unchanged_delay',ranking_sha256=trial.sha(r/'scenario_fitness.csv'),ranking_config_sha256=trial.sha(r/'evaluation_config.json'),labels_sha256=ls['targets_sha256'],code_sha256=trial.sha(Path(__file__)),routing_code_sha256=trial.sha(Path(calculate_accessibility.__code__.co_filename)),fitness_code_sha256=trial.sha(Path(trial.__file__)))
    o.mkdir(parents=True,exist_ok=True)
    with (o/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pp=o/'provenance.json'
        if pp.exists() and read(pp)!=provenance: raise ValueError('Output provenance changed: choose fresh output')
        if not pp.exists(): write(pp,provenance)
        with sqlite3.connect(o/'records.sqlite3') as db:
            db.execute('CREATE TABLE IF NOT EXISTS records(sid TEXT PRIMARY KEY, hashes TEXT, jobs BLOB, attached BLOB, fitness REAL, reconstruct REAL, route REAL, post REAL)')
            previous={sid:json.loads(h) for sid,h in db.execute('SELECT sid,hashes FROM records')}
            tasks=[]; no_old=0
            for sid in ids:
                src=Path(cfg['source_paths'][sid]); rec=r/'records'/f'{sid}.json'; old=read(rec)['input_sha256'] if rec.is_file() else None
                no_old+=old is None
                tasks.append((sid,src,old,previous.get(sid)))
            print(f'{len(ids)} cases; {len(previous)} previous records; {no_old} old per-case ranking records missing (ground truth and score implementation cross-checked)',flush=True)
            with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(g,e,s,ref,hexids.tolist(),lp['max_jobs'],cfg['floor'])) as pool:
                futures={pool.submit(work,t):t[0] for t in tasks}
                for i,future in enumerate(as_completed(futures),1):
                    try: row=future.result()
                    except Exception as exc:
                        db.commit(); raise RuntimeError(f'{futures[future]}: {exc}') from exc
                    if row is not None: db.execute('INSERT OR REPLACE INTO records VALUES (?,?,?,?,?,?,?,?)',row)
                    if i%50==0 or i==len(tasks): db.commit();print(f'{i}/{len(tasks)} checked',flush=True)
            if {r[0] for r in db.execute('SELECT sid FROM records')}!=set(ids): raise ValueError('Output coverage mismatch')
            predicted=np.empty_like(actual); attached=np.empty_like(att); timing=[]; scored=[]
            for i,sid in enumerate(ids):
                v,m,fit,t1,t2,t3=db.execute('SELECT jobs,attached,fitness,reconstruct,route,post FROM records WHERE sid=?',(sid,)).fetchone()
                predicted[i]=np.frombuffer(v,dtype='<f8').reshape(actual.shape[1:]);attached[i]=np.frombuffer(m,dtype=bool).reshape(actual.shape[1:]);scored.append(fit);timing.append((sid,t1,t2,t3,t1+t2+t3))
        if not np.allclose(fitness_from_jobs(predicted,pop,lp['threshold_jobs']),scored,atol=1e-10,rtol=0): raise ValueError('Predicted arrays do not reproduce fitness')
        tmp=o/'accessibility_predictions.tmp.npz'; np.savez_compressed(tmp,scenario_ids=np.asarray(ids),hex_ids=hexids,modes=modes,actual=actual,predicted=predicted,actual_attached=att,predicted_attached=attached,baseline=baseline,population=pop);tmp.replace(o/'accessibility_predictions.npz')
        pd.DataFrame(dict(scenario=ids,fitness_actual=fitness,fitness_predicted=scored)).to_csv(o/'fitness_predictions.csv',index=False)
        pd.DataFrame(timing,columns=['scenario','reconstruction_seconds','routing_seconds','scoring_seconds','total_postprocessing_seconds']).to_csv(o/'routing_timings.csv',index=False)
        write(o/'summary.json',dict(method='unchanged_delay',count=len(ids),floor=cfg['floor'],workers=a.workers,mean_routing_seconds=float(np.mean([x[2] for x in timing])),mean_postprocessing_seconds=float(np.mean([x[4] for x in timing])),timing_note='Worker wall time, includes reconstruction and routing; parallel contention and I/O; not isolated matched latency',missing_old_records=no_old))
        print(f'PASS: {o}',flush=True)
if __name__=='__main__':main()
