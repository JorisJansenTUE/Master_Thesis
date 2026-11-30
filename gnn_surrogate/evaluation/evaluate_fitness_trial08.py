"""Read-only Trial 08 ranking from the 05/independent saved predictions.
Uses the exact production scoring function. MATSim truth uses original linkstats;
GNN uses predicted road TT + network free-flow for non-car links. No observed
non-car times leak into surrogate fitness. Optionally select paired car-only truth
for an ablation matching the old evaluator, not the production GA fitness.
"""
from __future__ import annotations
import argparse, csv, json, math, os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr, pearsonr
from accessibility.calculations.evaluate import calculate_accessibility
from accessibility.inputs.links.linkstats import LinkTravelTimes
from optimization import fitness_trial08 as trial
from gnn_surrogate.evaluation.evaluate_fitness import _graph_nodes, _prediction_data, _paired_times

VERSION='trial08_ranking_v1'
FIXED=('gnn_static/dual_nodes.csv.gz','gnn_static/dual_edge_index.npy','gnn_static/baseline_tt.npz','gnn_inputs/fixed_inputs.npz','gnn_inputs/input_metadata.json')
BINS=(0,10000,15000,20000,30000,40000,50000)


def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def read(path): return json.loads(Path(path).read_text())


@lru_cache(maxsize=2)
def ref_and_mask(ref,spatial): return trial.validate_reference(Path(ref),Path(spatial))


def score(source,spatial,times,ref,mask):
    data=calculate_accessibility(source,spatial,thresholds_min=trial.THRESHOLDS,linkstats_override=times,**trial.ROUTING)
    _,_,score=trial.score_rows(data,ref,mask,spatial)
    return score


def scenario_inputs(source,prediction):
    return {**trial.scenario_hashes(source), 'scenario.json':trial.sha(source/'scenario.json'), 'prediction':trial.sha(prediction)}


def worker(task):
    sid,source_s,group,graph,eval_s,spatial_s,ref_s,floor,truth_policy,record_s=task
    source,spatial,evaluation,record=map(Path,(source_s,spatial_s,eval_s,record_s))
    predfile=evaluation/'predictions'/f'{sid}.npz'
    provenance=scenario_inputs(source,predfile)
    if record.is_file():
        previous=read(record)
        if previous['input_sha256']!=provenance: raise ValueError(f'Stale cached ranking record: {sid}')
        return sid
    start=perf_counter()
    metadata=read(source/'scenario.json')
    status=read(source/'run_status.json')
    if metadata['id']!=sid or status.get('state',status.get('status')) not in ('complete','completed'):
        raise ValueError(f'Invalid source {source}')
    ref,mask=ref_and_mask(ref_s,spatial_s)
    actual=LinkTravelTimes.from_linkstats(source/'targets/linkstats.txt.gz',hour_start=trial.ROUTING['hour_start'],statistic=trial.ROUTING['linkstats_statistic'])
    pred=_prediction_data(eval_s,sid)
    paired, surrogate, diag=_paired_times(source,_graph_nodes(graph),pred,actual,floor=floor)
    true_times=actual if truth_policy=='production' else paired
    actual_score=score(source,spatial,true_times,ref,mask)
    predicted_score=score(source,spatial,surrogate,ref,mask)
    # Optional cross-check against already saved production GA fitness, only if
    # its complete provenance matches the files used here. Never use as truth.
    cache=source/trial.OUTPUT_DIR/'fitness.json'
    checked_cache=False
    if truth_policy=='production' and cache.is_file():
        old=read(cache)
        if (old.get('fitness_version')==trial.FITNESS_VERSION and old.get('reference_sha256')==trial.sha(Path(ref_s))
                and old.get('baseline_attachment_sha256')==trial.sha(trial.mask_path(Path(ref_s)))
                and old.get('provenance')==dict(settings=trial.SETTINGS,scenario_sha256={k:provenance[k] for k in trial.SCENARIO_FILES},spatial_sha256=mask['spatial_sha256'])):
            if not math.isclose(actual_score['fitness'],old['fitness'],abs_tol=1e-10):raise ValueError(f'Production fitness cache mismatch {sid}')
            checked_cache=True
    actual_components={c['mode']:c for c in actual_score['components']}
    predicted_components={c['mode']:c for c in predicted_score['components']}
    budget=metadata.get('budget_used_m')
    if budget is not None:
        budget=float(budget)
        if not math.isfinite(budget) or budget<0: raise ValueError(f'Invalid budget {sid}')
    row=dict(scenario=sid,source_group=group,budget_used_m=budget,intervention_count=metadata.get('intervention_count'),fitness_matsim=actual_score['fitness'],fitness_gnn=predicted_score['fitness'],fitness_error=predicted_score['fitness']-actual_score['fitness'],verified_production_cache=checked_cache,time_s=perf_counter()-start,**{k:v for k,v in diag.items() if isinstance(v,int)})
    for mode in trial.MODES:
        for field in ('mode_score','mean_squared_shortfall','sufficient_share','mean_accessible_jobs_population','n_attached','n_lost_attachment','n_newly_attached'):
            row[f'{mode}_{field}_matsim']=actual_components[mode][field]
            row[f'{mode}_{field}_gnn']=predicted_components[mode][field]
        if mode=='bike' and not math.isclose(actual_components[mode]['mode_score'],predicted_components[mode]['mode_score'],abs_tol=1e-12):
            raise AssertionError('Bike fitness should not depend on car link times')
    # Raw 05 link metrics, computed directly from the saved TT arrays; floor only
    # affects ranking. Keep raw and floored errors distinct.
    valid=pred['valid_mask']; t=pred['actual_tt_s'][valid].astype(float); y=pred['predicted_tt_s'][valid].astype(float)
    err=y-t
    row.update(road_n=int(len(t)),road_mae_s=float(np.abs(err).mean()),road_rmse_s=float(np.sqrt(np.mean(err**2))))
    write_json(record,dict(input_sha256=provenance,row=row,diagnostics=diag))
    return sid


def correlation(x,y,method):
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0: return None
    v=float(method(x,y)[0]); return v if math.isfinite(v) else None


def ranking(df):
    n=len(df); truth=df.fitness_matsim.to_numpy(float); pred=df.fitness_gnn.to_numpy(float)
    if not n or not np.isfinite(truth).all() or not np.isfinite(pred).all(): raise ValueError('Missing or nonfinite fitness')
    # Sort deterministically by descending fitness, then scenario ID. Tied scores
    # are not distinct quality levels; report best-fitness recovery separately.
    sids=df.scenario.to_numpy(str)
    a=np.lexsort((sids,-truth)); p=np.lexsort((sids,-pred)); pos=np.empty(n,dtype=int); pos[p]=np.arange(1,n+1)
    err=pred-truth; best=float(truth[a[0]])
    best_ties=np.flatnonzero(np.isclose(truth,best,rtol=0,atol=1e-12))
    cum=np.maximum.accumulate(truth[p]); targetks=[min(k,n) for k in (1,5,10)]; targetks=sorted(set(targetks))
    ks=sorted({1,n,*[k for k in (5,10,20,25,50,100,200,500,1000) if k<=n],*[max(1,math.ceil(n*f)) for f in (.01,.02,.05,.1,.2,.3,.5,.75)]})
    m=dict(scenarios=n,fitness_mae=float(np.abs(err).mean()),fitness_rmse=float(np.sqrt(np.mean(err**2))),fitness_bias=float(err.mean()),fitness_pearson=correlation(truth,pred,pearsonr),fitness_spearman=correlation(truth,pred,spearmanr),fitness_kendall_tau=correlation(truth,pred,kendalltau),best_matsim_scenario=str(sids[a[0]]),best_matsim_fitness=best,gnn_top_scenario=str(sids[p[0]]),gnn_top_actual_fitness=float(truth[p[0]]),best_selection_regret=float(best-truth[p[0]]),min_screen_to_recover_best_fitness=int(pos[best_ties].min()),n_tied_best=len(best_ties),min_screen_to_recover_all_true_top_k={str(k):int(pos[a[:k]].max()) for k in targetks},top_k={})
    for k in ks:
        selected=set(p[:k]); overlap=len(selected & set(a[:k])); chosen=float(cum[k-1]);
        m['top_k'][str(k)]=dict(selected_for_matsim=k,screening_fraction=k/n,overlap=overlap,overlap_fraction=overlap/k,best_actual_fitness_in_predicted_top_k=chosen,best_in_top_k_regret=best-chosen,captures_global_best_fitness=bool(math.isclose(best,chosen,rel_tol=0,abs_tol=1e-12)),recall_true_top={str(t):len(selected & set(a[:t]))/t for t in targetks})
    weights=df.road_n.to_numpy(float)
    m['road_links']=int(weights.sum()); m['road_mae_s']=float(np.average(df.road_mae_s,weights=weights)); m['road_rmse_s']=float(np.sqrt(np.average(df.road_rmse_s**2,weights=weights)))
    m['mode_metrics']={}
    for mode in trial.MODES:
        x=df[f'{mode}_mode_score_matsim'].to_numpy(float); y=df[f'{mode}_mode_score_gnn'].to_numpy(float)
        d=y-x
        m['mode_metrics'][mode]=dict(mae=float(np.abs(d).mean()),rmse=float(np.sqrt(np.mean(d*d))),bias=float(d.mean()),spearman=correlation(x,y,spearmanr),sufficient_share_mae_pp=float(100*np.mean(np.abs(df[f'{mode}_sufficient_share_gnn']-df[f'{mode}_sufficient_share_matsim']))),mean_accessible_jobs_mae=float(np.mean(np.abs(df[f'{mode}_mean_accessible_jobs_population_gnn']-df[f'{mode}_mean_accessible_jobs_population_matsim']))))
    curve=pd.DataFrame(dict(selected_for_matsim=np.arange(1,n+1),screening_fraction=np.arange(1,n+1)/n,best_retained_matsim_fitness=cum,regret=best-cum))
    for t in targetks: curve[f'recall_true_top_{t}']=np.cumsum(np.isin(p,a[:t]))/t
    return m,curve


def budget_group(v):
    if pd.isna(v):return 'unknown'
    for lo,hi in zip(BINS[:-1],BINS[1:]):
        if lo<=v<=hi and (lo==0 or v>lo):return f'{lo/1000:g}-{hi/1000:g} km'
    return '>50 km'


def plots(df,curve,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,6)); ax.scatter(df.fitness_matsim,df.fitness_gnn,c=df.budget_used_m.fillna(0)/1000,s=10,alpha=.55); lo=min(df.fitness_matsim.min(),df.fitness_gnn.min()); hi=max(df.fitness_matsim.max(),df.fitness_gnn.max()); ax.plot([lo,hi],[lo,hi],'k--'); ax.set(xlabel='MATSim fitness',ylabel='GNN fitness',title='Trial 08 fitness agreement'); fig.colorbar(ax.collections[0],ax=ax,label='Intervention length (km)'); fig.tight_layout(); fig.savefig(out/'fitness_scatter.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4)); ax.plot(curve.screening_fraction*100,curve.regret); ax.set(xlabel='Candidates retained (%)',ylabel='Best-fitness regret',title='Screening regret'); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/'screening_regret.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));
    for c in curve.columns:
        if c.startswith('recall_true_top_'): ax.plot(curve.screening_fraction*100,curve[c],label=c.replace('recall_true_top_','True top '))
    ax.set(xlabel='Candidates retained (%)',ylabel='Recall',ylim=(0,1.03),title='Recovery of best MATSim candidates'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/'screening_recall.png',dpi=180); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('gnn-dir','evaluation','checkpoint','historical','spatial-dir','reference','out'): p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--workers',type=int,default=16); p.add_argument('--limit',type=int,default=0)
    p.add_argument('--floor',choices=('freeflow','positive'),default='freeflow')
    p.add_argument('--truth-policy',choices=('production','paired_car_only'),default='production')
    p.add_argument('--resume',action='store_true'); p.add_argument('--no-plots',action='store_true')
    a=p.parse_args(); g,e,ck,h,s,r,o=(v.resolve() for v in (a.gnn_dir,a.evaluation,a.checkpoint,a.historical,a.spatial_dir,a.reference,a.out))
    if trial.FITNESS_VERSION!='trial08_statpop_multimodal_park0_low_v1':raise ValueError('Wrong production fitness version')
    if a.workers<1 or a.limit<0: raise ValueError('Bad workers or limit')
    if o in (g,e,ck,h,s,r) or o.is_relative_to(h) or o.is_relative_to(s):raise ValueError('Unsafe ranking output')
    ref,mask=trial.validate_reference(r,s)
    baseline=h/'baseline_00000'
    if trial.scenario_hashes(baseline)!=mask['baseline_scenario_sha256']:raise ValueError('Production baseline differs from reference')
    baseline_score=score(baseline,s,None,ref,mask)
    if not math.isclose(baseline_score['car_constraint']['scenario_share'],mask['baseline_car_sufficient_share'],abs_tol=1e-10):raise ValueError('Recomputed baseline car sufficient share differs from reference')
    print(f"Production baseline fitness: {baseline_score['fitness']:.8f}",flush=True)
    splits=g/'splits.json'; manifest=g/'preparation_metadata/source_manifest.csv'; ids=read(splits)['test']
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Invalid test IDs')
    cfg=read(e/'evaluation_config.json'); summary=read(e/'summary.json')
    if (cfg['split']!='test' or cfg['scenario_ids']!=ids or cfg['splits_sha256']!=trial.sha(splits) or Path(cfg['gnn_dir']).resolve()!=g or cfg['checkpoint_sha256']!=trial.sha(ck) or not cfg['save_predictions'] or summary['scenarios']!=len(ids) or summary['hour']!=trial.ROUTING['hour_start'] or summary['target_type']!='road_congestion_delay_change'):
        raise ValueError('05 predictions do not match test split, checkpoint, or Trial 08 hour/target')
    if {p.stem for p in (e/'predictions').glob('*.npz')}!=set(ids):raise ValueError('Incomplete or unexpected saved predictions')
    with manifest.open(newline='') as f: rows=list(csv.DictReader(f))
    by_id={x['scenario']:x for x in rows}
    if len(by_id)!=len(rows) or not set(ids)<=set(by_id):raise ValueError('Invalid source manifest')
    base_hashes=read(baseline/'scenario.json')['baseline_hashes']; complete_hashes={'network':trial.sha(baseline/'network.xml.gz'),'schedule':trial.sha(baseline/'transit_schedule.xml.gz')}
    ids=ids[:a.limit] if a.limit else ids
    selected=[]
    for sid in ids:
        item=by_id[sid]; src=Path(item['source']).resolve(strict=True)
        if src.name!=sid or item['split']!='test':raise ValueError(f'Source/split mismatch: {sid}')
        if read(src/'scenario.json')['baseline_hashes'] not in (base_hashes,complete_hashes):raise ValueError(f'Source baseline mismatch: {sid}')
        if o==src or o.is_relative_to(src):raise ValueError('Ranking may not write inside scenario')
        selected.append((sid,src,item.get('group','unknown')))
    config=dict(version=VERSION,fitness_version=trial.FITNESS_VERSION,settings=trial.SETTINGS,truth_policy=a.truth_policy,floor=a.floor,checkpoint_sha256=trial.sha(ck),evaluation_config_sha256=trial.sha(e/'evaluation_config.json'),split_sha256=trial.sha(splits),manifest_sha256=trial.sha(manifest),reference_sha256=trial.sha(r),mask_sha256=trial.sha(trial.mask_path(r)),fixed_files={f:trial.sha(g/f) for f in FIXED},source_paths={sid:str(src) for sid,src,_ in selected},code_sha256={'ranking':trial.sha(Path(__file__)),'production_fitness':trial.sha(Path(trial.__file__)), 'paired_time_helper':trial.sha(Path(__file__).with_name('evaluate_fitness.py'))})
    if o.exists():
        if not a.resume or not (o/'evaluation_config.json').is_file() or read(o/'evaluation_config.json')!=config:raise ValueError('Output exists; use fresh output or identical --resume')
    else:
        o.mkdir(parents=True); write_json(o/'evaluation_config.json',config)
    records=o/'records'; records.mkdir(exist_ok=True)
    tasks=[(sid,str(src),group,str(g/'gnn_static/dual_nodes.csv.gz'),str(e),str(s),str(r),a.floor,a.truth_policy,str(records/f'{sid}.json')) for sid,src,group in selected]
    print(f'Ranking {len(tasks)} cases with {a.workers} workers; floor={a.floor}; truth={a.truth_policy}',flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(worker,t):t[0] for t in tasks}
        for i,future in enumerate(as_completed(futures),1):
            try:future.result()
            except Exception as exc:raise RuntimeError(f'Ranking failed for {futures[future]}: {exc}') from exc
            if i%50==0 or i==len(tasks):print(f'Ranked {i}/{len(tasks)}',flush=True)
    df=pd.DataFrame([read(records/f'{sid}.json')['row'] for sid in ids]); df['budget_group']=df.budget_used_m.map(budget_group)
    for field in ('matsim','gnn'):
        ordered=df.sort_values([f'fitness_{field}','scenario'],ascending=[False,True]).index
        df.loc[ordered,f'rank_{field}']=np.arange(1,len(df)+1)
        df[f'rank_{field}']=df[f'rank_{field}'].astype(int)
    df['rank_error']=df.rank_gnn-df.rank_matsim
    df.to_csv(o/'scenario_fitness.csv',index=False)
    m,curve=ranking(df); m.update(baseline_fitness=baseline_score['fitness'],verified_production_cache_count=int(df.verified_production_cache.sum()),fitness_definition=trial.FITNESS_VERSION,truth_policy=a.truth_policy,prediction_floor=a.floor,threshold_jobs=ref.threshold_jobs('jobs_20min','low'),test_size=len(read(splits)['test']),pilot=bool(a.limit),rank_tie_policy='descending fitness then scenario ID; best-fitness recovery accepts tied scores')
    curve.to_csv(o/'screening_curve.csv',index=False)
    groups={}; flat=[]
    for label,subset in df.groupby('budget_group',sort=False):
        gm,_=ranking(subset); groups[label]=gm; flat.append(dict(budget_group=label,**{k:v for k,v in gm.items() if not isinstance(v,dict)}))
    pd.DataFrame(flat).to_csv(o/'budget_metrics.csv',index=False); write_json(o/'budget_ranking_metrics.json',groups)
    if not a.no_plots:plots(df,curve,o)
    write_json(o/'ranking_metrics.json',m); print(f'COMPLETE {o}/ranking_metrics.json',flush=True)

if __name__=='__main__':main()
