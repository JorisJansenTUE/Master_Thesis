"""Route AM/PM production and predicted times using the original Trial08 objective.
No writes to source simulations or original datasets. Consolidated SQLite for
resumable routing; original ranking/plot functions reused for each period and both.
"""
from __future__ import annotations
import argparse,fcntl,json,sqlite3
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from accessibility.calculations.evaluate import calculate_accessibility
from accessibility.inputs.links.linkstats import LinkTravelTimes
from optimization import fitness_trial08 as trial
from gnn_surrogate.evaluation.evaluate_fitness import _graph_nodes,_paired_times
from gnn_surrogate.evaluation.evaluate_fitness_trial08 import ranking,plots,budget_group
from gnn_surrogate.evaluation.delay_reconstruction import reconstruct_road_travel_times
from gnn_surrogate.direct_accessibility.prepare import arrays
from gnn_surrogate.direct_accessibility.metrics import fitness_from_jobs
from accessibility.calculations.population_metrics import load_population
from .common import read,write,sha,sidecar,records,safe_new_root,fingerprint

_CTX=None
FIELDS=('mode_score','mean_squared_shortfall','sufficient_share','mean_accessible_jobs_population')


def init(root,folder,evaluation,spatial,reference,floor):
    global _CTX
    meta,ix,y,m=sidecar(root,folder,verify_arrays=False)
    pred=np.load(evaluation/'predicted_delay.npy',mmap_mode='r',allow_pickle=False)
    cfg=read(evaluation/'evaluation_config.json');pi={sid:i for i,sid in enumerate(cfg['scenario_ids'])}
    refs=[]
    for p in (root/'gnn_static/baseline_tt.npz',folder/'baseline_pm.npz'):
        with np.load(p,allow_pickle=False) as z:refs.append((z['baseline_tt_s'],z['baseline_freeflow_s']))
    ref,mask=trial.validate_reference(reference,spatial)
    pop=load_population(spatial).sort_values('hex_id');maxjobs=float(pd.read_csv(spatial/'jobs.csv')['jobs'].sum())
    _CTX=(root,meta,ix,y,m,pred,pi,cfg,refs,ref,mask,spatial,floor,_graph_nodes(str(root/'gnn_static/dual_nodes.csv.gz')),pop.hex_id.tolist(),pop.population.to_numpy(float),maxjobs)


def route(source,spatial,hour,times,ref,mask):
    d=calculate_accessibility(source,spatial,thresholds_min=trial.THRESHOLDS,linkstats_override=times,**dict(trial.ROUTING,hour_start=hour))
    _,_,score=trial.score_rows(d,ref,mask,spatial)
    return d,score


def source_identity(source,root,sid):
    return dict(raw={**trial.scenario_hashes(source),**{f:sha(source/f) for f in ('scenario.json','interventions.json','link_mapping.csv.gz')}},
                dynamic=sha(root/'dynamic'/sid/'x_dynamic.npy'),am_target=sha(root/'targets'/sid/'target_delta.npz'))


def work(task):
    r,previous=task
    root,meta,ix,y,m,pred,pi,cfg,refs,ref,mask,spatial,floor,nodes,hexids,pop,maxjobs=_CTX
    sid=r['scenario']; source=Path(r['source']);ident=source_identity(source,root,sid)
    if previous is not None:
        if previous!=ident:raise ValueError(f'Source changed since ranking: {sid}')
        return sid,None,None
    if fingerprint(source)!=r['fingerprint']:raise ValueError(f'Source identity mismatch: {sid}')
    sm=read(source/'scenario.json'); status=read(source/'run_status.json')
    if sm['id']!=sid or status.get('state',status.get('status')) not in ('complete','completed'):raise ValueError(f'Incomplete/wrong source {sid}')
    x=np.load(root/'dynamic'/sid/'x_dynamic.npy',allow_pickle=False)
    with np.load(root/'targets'/sid/'target_delta.npz',allow_pickle=False) as z:am=(z['y_delta'],z['valid_mask'])
    labels=(am,(y[ix[sid]],m[ix[sid]])); results=[]; spatial_stats=[]
    for k,(hour,base,(truth,valid)) in enumerate(zip(meta['hours'],refs,labels)):
        actual=LinkTravelTimes.from_linkstats(source/'targets/linkstats.txt.gz',hour_start=hour,statistic=trial.ROUTING['linkstats_statistic'])
        times=reconstruct_road_travel_times(baseline_tt_s=base[0],baseline_freeflow_s=base[1],x_dynamic=x,dynamic_feature_names=cfg['dynamic_feature_names'],predicted_delay_delta_s=pred[pi[sid],:,k:k+1],valid_mask=valid,actual_delay_delta_s=truth)
        _,surrogate,_=_paired_times(source,nodes,dict(valid_mask=valid,**times),actual,floor=floor,hour_start=hour)
        # Same production truth policy as existing Trial08 rankings.
        ad,at=route(source,spatial,hour,actual,ref,mask); pd_,pt=route(source,spatial,hour,surrogate,ref,mask)
        av,_=arrays(ad,spatial,hexids,maxjobs);pv,_=arrays(pd_,spatial,hexids,maxjobs)
        threshold=ref.threshold_jobs('jobs_20min','low')
        if not np.allclose([fitness_from_jobs(av,pop,threshold),fitness_from_jobs(pv,pop,threshold)],[at['fitness'],pt['fitness']],atol=1e-10,rtol=0):raise ValueError('Spatial arrays do not reproduce production score')
        err=pv-av
        spatial_stats.append(dict(n=len(av),population=float(pop.sum()),sum_a=av.sum(axis=0).tolist(),sum_a2=np.square(av).sum(axis=0).tolist(),sum_e2=np.square(err).sum(axis=0).tolist(),sum_pop_abs=(np.abs(err)*pop[:,None]).sum(axis=0).tolist()))
        row=dict(scenario=sid,source_group=r['group'],budget_used_m=sm.get('budget_used_m'),fitness_matsim=at['fitness'],fitness_gnn=pt['fitness'])
        e=times['predicted_tt_s'][valid]-times['actual_tt_s'][valid]; row.update(road_n=int(e.size),road_mae_s=float(np.abs(e).mean()),road_rmse_s=float(np.sqrt(np.square(e).mean())))
        for mode in trial.MODES:
            for name,sc in (('matsim',at),('gnn',pt)):
                c=next(v for v in sc['components'] if v['mode']==mode)
                for field in FIELDS: row[f'{mode}_{field}_{name}']=c[field]
        if not np.isclose(row['bike_mode_score_matsim'],row['bike_mode_score_gnn'],rtol=0,atol=1e-12):raise ValueError('Bike fitness should not depend on car link times')
        results.append(row)
    if not np.isclose(results[0]['bike_mode_score_matsim'],results[1]['bike_mode_score_matsim'],rtol=0,atol=1e-12):raise ValueError('Bike fitness varies by peak unexpectedly')
    return sid,ident,dict(rows=results,spatial=spatial_stats)


def spatial_metrics(items):
    n=sum(v['n'] for v in items);w=sum(v['population'] for v in items)
    sums={k:np.sum([v[k] for v in items],axis=0) for k in ('sum_a','sum_a2','sum_e2','sum_pop_abs')}
    var=sums['sum_a2']-sums['sum_a']**2/n
    return {m:dict(r2=float(1-sums['sum_e2'][i]/var[i]) if var[i]>0 else None,population_weighted_mae_jobs=float(sums['sum_pop_abs'][i]/w)) for i,m in enumerate(trial.MODES)}


def combined(a,b):
    row=dict(a)
    for k in row:
        if k.startswith('fitness_') or any(k.startswith(m+'_') for m in trial.MODES):row[k]=(a[k]+b[k])/2
    n=a['road_n']+b['road_n'];row.update(road_n=n,road_mae_s=(a['road_n']*a['road_mae_s']+b['road_n']*b['road_mae_s'])/n,road_rmse_s=np.sqrt((a['road_n']*a['road_rmse_s']**2+b['road_n']*b['road_rmse_s']**2)/n))
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('gnn-dir','sidecar','evaluation','spatial','reference','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=16);p.add_argument('--limit',type=int,default=0);p.add_argument('--floor',choices=('freeflow','positive'),default='freeflow');p.add_argument('--resume',action='store_true');p.add_argument('--no-plots',action='store_true');a=p.parse_args()
    root,folder,evaluation,spatial,reference,out=(v.resolve() for v in (a.gnn_dir,a.sidecar,a.evaluation,a.spatial,a.reference,a.out))
    if not out.is_relative_to(folder/'ranking') or out==folder/'ranking' or a.limit<0 or a.workers<1:raise ValueError('Use sidecar/ranking/<tag> and valid workers/limit')
    meta,_,_,_=sidecar(root,folder);cfg=read(evaluation/'evaluation_config.json');ids=read(root/'splits.json')['test']
    if cfg['dataset']!=meta['dataset'] or cfg['sidecar_sha256']!=sha(folder/'metadata.json') or cfg['hours']!=meta['hours'] or cfg['scenario_ids']!=ids or cfg['prediction_sha256']!=sha(evaluation/'predicted_delay.npy'):raise ValueError('Inference provenance mismatch')
    pred=np.load(evaluation/'predicted_delay.npy',mmap_mode='r',allow_pickle=False)
    if pred.shape!=(len(ids),meta['nodes'],2) or pred.dtype!=np.float32:raise ValueError('Invalid prediction array')
    del pred
    allrows=records(root,meta['external']);byid={r['scenario']:r for r in allrows};ids=ids[:a.limit] if a.limit else ids;selected=[byid[s] for s in ids]
    baseline=Path(meta['baseline']);protected=[root,baseline.parent,spatial,reference.parent,evaluation,Path(cfg['checkpoint']).parent]
    if meta['external']:protected.append(Path(meta['training_dataset']['root']))
    protected.extend({Path(r['source']).resolve().parent for r in selected});safe_new_root(out,protected)
    ref,mask=trial.validate_reference(reference,spatial)
    if trial.scenario_hashes(baseline)!=mask['baseline_scenario_sha256']:raise ValueError('Production baseline differs from reference')
    bscore=[]
    for hour in meta['hours']:
        _,score=route(baseline,spatial,hour,None,ref,mask);bscore.append(score['fitness'])
        if hour==8 and not np.isclose(score['car_constraint']['scenario_share'],mask['baseline_car_sufficient_share'],rtol=0,atol=1e-10):raise ValueError('Original AM reference mismatch')
    provenance=dict(version='trial08_dual_peak_v1',original_settings=trial.SETTINGS,hours=meta['hours'],weights=[.5,.5],threshold_jobs=ref.threshold_jobs('jobs_20min','low'),truth_policy='production',floor=a.floor,baseline_fitness=bscore,reference_sha256=sha(reference),mask_sha256=sha(trial.mask_path(reference)),spatial_sha256=trial.spatial_hashes(spatial),evaluation_sha256=sha(evaluation/'evaluation_config.json'),ids=ids,pilot=bool(a.limit))
    out.mkdir(parents=True,exist_ok=a.resume)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pp=out/'provenance.json'
        if pp.exists():
            if not a.resume or read(pp)!=provenance:raise ValueError('Ranking configuration mismatch')
        else:write(pp,provenance)
        with sqlite3.connect(out/'records.sqlite3') as db:
            db.execute('CREATE TABLE IF NOT EXISTS records(sid TEXT PRIMARY KEY,identity TEXT,payload TEXT)')
            prev={s:json.loads(h) for s,h in db.execute('SELECT sid,identity FROM records')}
            if not set(prev)<=set(ids):raise ValueError('Unexpected stored IDs')
            with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(root,folder,evaluation,spatial,reference,a.floor)) as pool:
                fs={pool.submit(work,(r,prev.get(r['scenario']))):r['scenario'] for r in selected}
                for i,future in enumerate(as_completed(fs),1):
                    try:sid,ident,payload=future.result()
                    except Exception as exc:db.commit();raise RuntimeError(f'Routing failed: {fs[future]}') from exc
                    if ident is not None:db.execute('INSERT INTO records VALUES (?,?,?)',(sid,json.dumps(ident),json.dumps(payload,allow_nan=False)))
                    if i%50==0 or i==len(fs):db.commit();print(f'Ranked {i}/{len(fs)}',flush=True)
            payloads=[json.loads(db.execute('SELECT payload FROM records WHERE sid=?',(sid,)).fetchone()[0]) for sid in ids]
        for k,name in enumerate(('am','pm','combined')):
            rows=[p['rows'][k] if k<2 else combined(*p['rows']) for p in payloads]
            ss=[p['spatial'][k] for p in payloads] if k<2 else [x for p in payloads for x in p['spatial']]
            df=pd.DataFrame(rows);df['budget_used_m']=pd.to_numeric(df['budget_used_m'],errors='coerce');df['budget_group']=df.budget_used_m.map(budget_group);df['fitness_error']=df.fitness_gnn-df.fitness_matsim
            for field in ('matsim','gnn'):
                order=df.sort_values([f'fitness_{field}','scenario'],ascending=[False,True]).index;df.loc[order,f'rank_{field}']=np.arange(1,len(df)+1);df[f'rank_{field}']=df[f'rank_{field}'].astype(int)
            df['rank_error']=df.rank_gnn-df.rank_matsim
            dest=out/name;dest.mkdir(exist_ok=True);df.to_csv(dest/'scenario_fitness.csv',index=False)
            metrics,curve=ranking(df);metrics.update(baseline_fitness=bscore[k] if k<2 else float(np.mean(bscore)),spatial_metrics=spatial_metrics(ss),fitness_definition='trial08_dual_peak_v1',truth_policy='production',prediction_floor=a.floor,pilot=bool(a.limit))
            curve.to_csv(dest/'screening_curve.csv',index=False);write(dest/'ranking_metrics.json',metrics)
            if not a.no_plots:plots(df,curve,dest)
        write(out/'summary.json',dict(scenarios=len(ids),baseline_fitness_am=bscore[0],baseline_fitness_pm=bscore[1],baseline_fitness_combined=float(np.mean(bscore))))
    print(f'COMPLETE {out}',flush=True)

if __name__=='__main__':main()
