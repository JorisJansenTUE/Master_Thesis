#!/usr/bin/env python3
"""Full-archive, read-only surrogate GA evaluation. Run on HPC after collect --size 5720.
Dependencies: numpy, pandas, matplotlib. No MATSim, routing, or inference.
Requires complete verified fitness; does not silently drop failures.
"""
import argparse
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, GREY = '#0072B2', '#D55E00', '#009E73', '#64748b'
COLORS = {'fitness_only':BLUE,'jaccard_085':'#56B4E9','jaccard_070':GREEN,'jaccard_060':ORANGE,'hybrid_20_60':'#CC79A7'}
LABELS = {'fitness_only':'Fitness only','jaccard_085':'Jaccard 0.85','jaccard_070':'Jaccard 0.70','jaccard_060':'Jaccard 0.60','hybrid_20_60':'Hybrid 20/60'}
MODES = ('car','bike','pt')
BUDGETS = (1,5,10,20,40,80,100,150,200)

def read(p): return json.loads(p.read_text())
def keys(records):
    return frozenset((str(i['segment_id']),i['intervention_type'],i.get('road_space_variant') or '',tuple(sorted(map(str,i.get('target_link_ids') or [])))) for i in records)
def save(fig,out,name,close=True):
    for ext in ('png','svg'): fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    if close: plt.close(fig)
    print('Saved',name,flush=True)
def axis(ax,x,y):
    ax.set(xlabel=x,ylabel=y); ax.grid(alpha=.18); ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
def corr(a,b):
    a,b=pd.Series(a),pd.Series(b)
    if len(a)<2 or a.nunique()<2 or b.nunique()<2: return np.nan
    return a.rank().corr(b.rank())
def metrics(p,y):
    p,y=np.asarray(p,float),np.asarray(y,float); e=p-y
    den=np.sum((y-y.mean())**2)
    return dict(n=len(y),bias_pp=100*e.mean(),mae_pp=100*np.abs(e).mean(),rmse_pp=100*np.sqrt(np.mean(e**2)),r2=1-np.sum(e**2)/den if den else np.nan,spearman=corr(p,y))
def pareto(d,col):
    z=d.sort_values(['budget_used_m',col,'config_hash'],ascending=[True,False,True]).copy()
    return z[z[col]>z[col].cummax().shift(fill_value=-np.inf)]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,required=True); ap.add_argument('--size',type=int,default=5720)
    ap.add_argument('--repetitions',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261205)
    ap.add_argument('--output',type=Path); a=ap.parse_args()
    if a.size<200 or a.repetitions<1: raise ValueError('Expected archive size >=200 and positive repetitions')
    root=a.dataset.resolve(); v=root/'verification'; out=a.output or root/'analysis_full_archive'; out.mkdir(parents=True,exist_ok=True)
    # Match the frozen manifest, archive, and progression export. Do not rank failed cases as zero.
    s=read(root/'optimization_state.json'); m=read(v/f'shortlist_{a.size}.json'); design=read(v/'jaccard_selection_design.json')
    if s.get('phase')!='complete' or s.get('evaluation_backend')!='surrogate_tt': raise ValueError('Expected completed surrogate_tt run')
    if not (s['evaluation_provenance']==m['evaluation_provenance']==design['evaluation_provenance']): raise ValueError('Provenance mismatch')
    d=pd.read_csv(v/f'verified_fitness_{a.size}.csv'); frozen=pd.DataFrame(m['rows']); n=a.size
    cols=['config_hash','scenario','predicted_rank','predicted_fitness','budget_used_m']+[f'predicted_{mode}_score' for mode in MODES]
    ranked=sorted(((k,e) for k,e in s['archive'].items() if e.get('fitness_source')=='surrogate_tt' and e.get('fitness') is not None and np.isfinite(e['fitness']) and e['fitness']>=0),key=lambda x:(-x[1]['fitness'],x[0]))
    if len(ranked)!=n or len(d)!=n or len(frozen)!=n or d.config_hash.duplicated().any() or frozen.config_hash.duplicated().any() or set(d.config_hash)!=set(frozen.config_hash): raise ValueError('Not a one-to-one full-archive match')
    d=d.sort_values('predicted_rank').reset_index(drop=True); frozen=frozen.sort_values('predicted_rank').reset_index(drop=True)
    for c in cols:
        ok=d[c].eq(frozen[c]).all() if c in ('config_hash','scenario','predicted_rank') else np.allclose(d[c],frozen[c],rtol=0,atol=1e-10)
        if not ok: raise ValueError(f'Collector/manifest mismatch: {c}')
    if d.predicted_rank.tolist()!=list(range(1,n+1)) or d.config_hash.tolist()!=[k for k,_ in ranked] or d.scenario.tolist()!=[e['scenario'] for _,e in ranked] or not np.allclose(d.predicted_fitness,[e['fitness'] for _,e in ranked],rtol=0,atol=1e-10): raise ValueError('Archive ranking differs from collector')
    valid=d.status.eq('verified') & np.isfinite(d.verified_fitness)
    if not valid.all():
        d.loc[~valid].to_csv(out/'unverified.csv',index=False)
        raise ValueError(f'{valid.sum()}/{n} verified. Inspect {out}/unverified.csv before claiming full-archive ground truth.')
    for mode in MODES:
        if not np.isfinite(d[f'verified_{mode}_score']).all(): raise ValueError(f'Missing verified {mode} score')
    for source in ('predicted','verified'):
        if not np.allclose(d[[f'{source}_{mode}_score' for mode in MODES]].mean(axis=1),d[f'{source}_fitness'],rtol=0,atol=1e-9): raise ValueError(f'Modal objective mismatch: {source}')
    f0=float(read(root/'analysis_progression/summary.json')['baseline_fitness'])
    if not 0<=f0<1: raise ValueError('Invalid baseline')
    ar=pd.read_csv(root/'analysis_progression/archive_scores.csv')
    if ar.config_hash.duplicated().any() or set(ar.config_hash)!=set(d.config_hash): raise ValueError('Progression archive mismatch')
    ar=ar.set_index('config_hash').loc[d.config_hash].reset_index()
    if not np.allclose(ar.fitness,d.predicted_fitness,rtol=0,atol=1e-10): raise ValueError('Progression predictions differ')
    d['evaluated_generation']=[int(e['evaluated_generation']) for _,e in ranked]
    if not np.array_equal(d.evaluated_generation,ar.generation): raise ValueError('Evaluated generation mismatch')
    for c in ['operator','interventions','floor_clip_pct']+[f'{t}_km' for t in ('protected_bike_lane','bicycle_street','dedicated_bus_lane','destination_only')]:
        if c in ar: d[c]=ar[c]
    for source in ('predicted','verified'): d[source+'_gain_pp']=100*(d[source+'_fitness']-f0)
    d['error_pp']=100*(d.predicted_fitness-d.verified_fitness)
    y=d.verified_fitness.to_numpy(); p=d.predicted_fitness.to_numpy()
    truth=np.lexsort((d.config_hash.to_numpy(),-y)); best=float(y[truth[0]]); opt_gain=best-f0
    if opt_gain<=0: raise ValueError('No verified improvement')
    actual_rank=np.empty(n,int); actual_rank[truth]=np.arange(1,n+1); d['archive_verified_rank']=actual_rank
    if 'verified_rank' in d and not np.array_equal(d.verified_rank.to_numpy(),actual_rank): raise ValueError('Collector verified ranking differs')
    d.to_csv(out/'full_archive.csv',index=False); d.iloc[truth[:100]].to_csv(out/'verified_top100.csv',index=False)
    print(f'Complete archive: {n} verified; optimum {best:.9f}; predicted rank {truth[0]+1}',flush=True)
    ranges=[(1,80),(81,200),(201,500),(501,1500),(1501,n)]
    tables=[]
    def add_metrics(label,z):
        for mode in ('overall',)+MODES:
            suffix='fitness' if mode=='overall' else mode+'_score'
            tables.append(dict(group=label,mode=mode,**metrics(z['predicted_'+suffix],z['verified_'+suffix])))
    add_metrics('All',d)
    for lo,hi in ranges:
        z=d.iloc[lo-1:hi]
        if len(z): add_metrics(f'{lo}-{hi}',z)
    for limit in (80,200,500,1000,1500): add_metrics(f'Top {limit}',d.iloc[:limit])
    pd.DataFrame(tables).to_csv(out/'prediction_metrics.csv',index=False)
    gen=[]
    for g,z in d.groupby('evaluated_generation'):
        q=z.sort_values('predicted_rank'); top=q.iloc[0]
        row=dict(generation=int(g),**metrics(z.predicted_fitness,z.verified_fitness),mean_predicted=float(z.predicted_fitness.mean()),mean_verified=float(z.verified_fitness.mean()),best_predicted=float(z.predicted_fitness.max()),best_verified=float(z.verified_fitness.max()),verified_of_predicted_best=float(top.verified_fitness),upper_third_spearman=corr(q.iloc[:len(q)//3].predicted_fitness,q.iloc[:len(q)//3].verified_fitness))
        for mode in MODES: row[mode+'_bias_pp']=100*(z['predicted_'+mode+'_score']-z['verified_'+mode+'_score']).mean()
        gen.append(row)
    g=pd.DataFrame(gen).sort_values('generation'); g.to_csv(out/'generation_summary.csv',index=False)
    # Exact unweighted Jaccard with the same keys as the original selection script.
    # Compute similarities to all candidates via inverted index, cache only selected vectors.
    vocabulary={}; sets=[]; inv=[]
    for _,e in ranked:
        ids=[]
        for k in keys(e['interventions']):
            if k not in vocabulary: vocabulary[k]=len(inv); inv.append([])
            ids.append(vocabulary[k])
        sets.append(np.array(ids,dtype=np.int32))
        for j in ids: inv[j].append(len(sets)-1)
    inv=[np.array(x,dtype=np.int32) for x in inv]; lengths=np.array([len(x) for x in sets])
    @lru_cache(maxsize=1024)
    def similarities(i):
        hits=np.bincount(np.concatenate([inv[j] for j in sets[i]]),minlength=n) if len(sets[i]) else np.zeros(n,int)
        den=lengths+lengths[i]-hits
        return np.divide(hits,den,out=np.ones(n,float),where=den!=0)
    def choose(cap,k=200,prefix=1):
        selected=list(range(min(prefix,k))); maxsim=np.zeros(n); last=selected[-1]
        for j in selected: np.maximum(maxsim,similarities(j),out=maxsim)
        while len(selected)<k:
            possible=np.flatnonzero(maxsim[last+1:]<=cap)
            if len(possible)==0: break
            last=last+1+int(possible[0]); selected.append(last)
            np.maximum(maxsim,similarities(last),out=maxsim)
        return np.array(selected,int)
    def measure(idx):
        actual=y[idx]; b=float(actual.max()); ranks=actual_rank[idx]
        return dict(selected=len(idx),best_fitness=b,best_gain_pp=100*(b-f0),regret_pp=100*(best-b),retained_improvement_pct=100*(b-f0)/opt_gain,recall_at1=float(np.any(ranks==1)),recall_at10=float(np.sum(ranks<=10)/10),mean_top10_gain_pp=100*(np.mean(np.sort(actual)[-10:])-f0) if len(idx)>=10 else np.nan,tenth_gain_pp=100*(np.sort(actual)[-10]-f0) if len(idx)>=10 else np.nan,max_predicted_rank=int(idx.max()+1),best_scenario=str(d.scenario.iloc[idx[np.argmax(actual)]]))
    lookup={h:i for i,h in enumerate(d.config_hash)}; strategy_rows=[]; recovery=[]; members=[]
    chosen={}
    for label,definition in design['strategies'].items():
        idx=np.array([lookup[r['config_hash']] for r in sorted(definition['rows'],key=lambda x:x['selection_order'])]); chosen[label]=idx
        if len(idx)!=80 or len(set(idx))!=80: raise ValueError(f'Invalid frozen strategy {label}')
        cap=definition['similarity_cap']; prefix=definition['unrestricted_prefix']
        regenerated=np.arange(80) if cap is None else choose(cap,80,prefix)
        if not np.array_equal(idx,regenerated): raise ValueError(f'Frozen Jaccard strategy differs: {label}')
        strategy_rows.append(dict(strategy=label,mean_pairwise_jaccard=definition['mean_pairwise_jaccard'],**measure(idx)))
        for k in range(1,len(idx)+1): recovery.append(dict(strategy=label,**measure(idx[:k])))
        for k,j in enumerate(idx,1): members.append(dict(strategy=label,selection_order=k,config_hash=d.config_hash.iloc[j],predicted_rank=j+1,verified_rank=actual_rank[j]))
    st=pd.DataFrame(strategy_rows); rec=pd.DataFrame(recovery); st.to_csv(out/'frozen_strategy_summary.csv',index=False); rec.to_csv(out/'frozen_strategy_recovery.csv',index=False); pd.DataFrame(members).to_csv(out/'frozen_strategy_members.csv',index=False)
    print('Frozen strategies verified against original membership',flush=True)
    sweep=[]
    for cap in np.round(np.arange(.30,1.001,.01),2):
        idx=choose(float(cap),200)
        for k in range(1,201):
            sweep.append(dict(jaccard_cap=cap,budget=k,feasible=len(idx)>=k,**(measure(idx[:k]) if len(idx)>=k else {})))
    sw=pd.DataFrame(sweep); sw.to_csv(out/'jaccard_sensitivity.csv',index=False)
    print('Jaccard sensitivity completed',flush=True)
    # Monte Carlo random baselines, plus a rank-matched control for each frozen diverse strategy.
    # Match each selection's rank block (width 50), truncating to its maximum rank.
    rng=np.random.default_rng(a.seed); random_rows=[]; random_curves=[]
    def random_report(label,draws):
        vals=y[draws]; rr=actual_rank[draws]; maxvals=np.maximum.accumulate(vals,axis=1); hits=np.cumsum(rr<=10,axis=1)/10; win=np.maximum.accumulate(rr==1,axis=1)
        for k in range(1,draws.shape[1]+1):
            gain=100*(maxvals[:,k-1]-f0); retained=gain/(best-f0)
            quant=np.quantile(gain,[.05,.5,.95]); random_curves.append(dict(strategy=label,budget=k,mean_gain_pp=gain.mean(),q05_gain_pp=quant[0],median_gain_pp=quant[1],q95_gain_pp=quant[2],mean_recall_at10=hits[:,k-1].mean(),prob_recover_best=win[:,k-1].mean(),mean_retained_pct=retained.mean()))
            if k in BUDGETS:
                for rep in range(a.repetitions): random_rows.append(dict(strategy=label,budget=k,repetition=rep,best_gain_pp=gain[rep],recall_at10=hits[rep,k-1],recover_best=int(win[rep,k-1])))
    for pool in (200,468,500,1000,1500,n):
        if pool>n: continue
        draws=np.stack([rng.choice(pool,size=min(pool,200),replace=False) for _ in range(a.repetitions)])
        random_report(f'Random top {pool}',draws)
    for label,idx in chosen.items():
        if label=='fitness_only': continue
        blocks=idx//50; limit=idx.max()+1; draws=np.empty((a.repetitions,len(idx)),int)
        for block in np.unique(blocks):
            pos=np.flatnonzero(blocks==block); pool=np.arange(block*50,min((block+1)*50,limit))
            draws[:,pos]=np.stack([rng.choice(pool,size=len(pos),replace=False) for _ in range(a.repetitions)])
        random_report('Rank-matched '+label,draws)
    rc=pd.DataFrame(random_curves); rc.to_csv(out/'random_recovery_summary.csv',index=False)
    rr=pd.DataFrame(random_rows); rr.to_csv(out/'random_repetitions.csv.gz',index=False,compression='gzip')
    controls=[]
    for label,idx in chosen.items():
        if label=='fitness_only': continue
        for k in (10,20,40,80):
            value=measure(idx[:k])['best_gain_pp']
            for ctrl in ('Rank-matched '+label,f'Random top {n}','Random top 468'):
                z=rr[(rr.strategy==ctrl)&(rr.budget==k)]
                if len(z): controls.append(dict(strategy=label,control=ctrl,budget=k,strategy_gain_pp=value,random_median_gain_pp=z.best_gain_pp.median(),random_q05_gain_pp=z.best_gain_pp.quantile(.05),random_q95_gain_pp=z.best_gain_pp.quantile(.95),random_share_at_least_as_good=float((z.best_gain_pp>=value-1e-12).mean())))
    pd.DataFrame(controls).to_csv(out/'random_control_comparison.csv',index=False)
    # Archive-specific frontier; do not imply a globally optimal network design.
    frontier=pareto(d,'verified_fitness'); frontier.to_csv(out/'verified_pareto_frontier.csv',index=False)
    pf=pareto(d,'predicted_fitness'); pf.to_csv(out/'predicted_pareto_frontier.csv',index=False)
    strata=[]; threshold=float(np.sort(y[:80])[-10])
    for lo,hi in ranges:
        z=d.iloc[lo-1:hi]
        if len(z): strata.append(dict(rank_from=lo,rank_to=hi,above_original_tenth=int((z.verified_fitness>threshold).sum()),above_original_best=int((z.verified_fitness>y[:80].max()).sum()),top10_count=int((z.archive_verified_rank<=10).sum()),**metrics(z.predicted_fitness,z.verified_fitness)))
    pd.DataFrame(strata).to_csv(out/'rank_strata_summary.csv',index=False)
    summary=dict(archive_size=n,verified=n,preflight_or_other_archive_entries=len(s['archive'])-n,baseline_fitness=f0,best_verified_fitness=best,best_verified_scenario=str(d.scenario.iloc[truth[0]]),best_verified_predicted_rank=int(truth[0]+1),best_verified_generation=int(d.evaluated_generation.iloc[truth[0]]),best_verified_budget_km=float(d.budget_used_m.iloc[truth[0]]/1000),best_relative_insufficiency_reduction_pct=100*opt_gain/(1-f0),global_prediction_metrics=metrics(p,y),random_seed=a.seed,random_repetitions=a.repetitions,rank_matching_block_width=50,reference='Complete successful surrogate-evaluated archive, not global road-space optimum')
    summary['global_prediction_metrics']={k:(None if not np.isfinite(v) else v) for k,v in summary['global_prediction_metrics'].items()}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    # Full range and elite zoom, both use observed data, no point filtering in metrics.
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for ax in axs:
        ax.scatter(d.predicted_gain_pp,d.verified_gain_pp,s=9,color=BLUE,alpha=.25,linewidths=0,rasterized=True)
        ax.scatter(d.predicted_gain_pp.iloc[truth[:10]],d.verified_gain_pp.iloc[truth[:10]],s=23,color=ORANGE,label='Verified top 10',zorder=4)
        ax.axline((0,0),slope=1,color=GREY,ls='--',lw=1); axis(ax,'Predicted fitness gain (pp)','Verified fitness gain (pp)'); ax.set_aspect('equal',adjustable='box')
    lo=min(d.predicted_gain_pp.min(),d.verified_gain_pp.min()); hi=max(d.predicted_gain_pp.max(),d.verified_gain_pp.max())
    axs[0].set(xlim=(lo-.1,hi+.1),ylim=(lo-.1,hi+.1),title='Full archive'); axs[1].set(xlim=(.4,hi+.05),ylim=(.4,hi+.05),title='High-fitness region'); axs[1].legend(fontsize=8); save(fig,out,'01_predicted_vs_verified')
    fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained'); r=d.predicted_rank
    ax.scatter(r,d.verified_gain_pp,s=8,color=GREY,alpha=.35,label='MATSim verified',rasterized=True); ax.plot(r,d.predicted_gain_pp,color=BLUE,lw=1.5,label='GNN predicted'); ax.scatter(r.iloc[truth[:10]],d.verified_gain_pp.iloc[truth[:10]],color=ORANGE,s=25,label='Verified top 10',zorder=4); ax.axvspan(1,80,color=BLUE,alpha=.07); ax.axvline(80,color=BLUE,ls=':',lw=1); ax.axhline(100*(threshold-f0),color=GREY,ls='--',label='Original top-80 tenth best'); ax.set_xscale('log'); axis(ax,'Global predicted rank (log scale)','Fitness gain (pp)'); ax.legend(fontsize=8,ncol=2); save(fig,out,'02_verified_vs_rank_full',close=False); ax.set_ylim(.4,hi+.05); save(fig,out,'02_verified_vs_rank_elite')
    fig,axs=plt.subplots(3,1,figsize=(7.4,8),sharex=True,layout='constrained'); x=g.generation
    for col,c,label in [('mean_predicted',BLUE,'GNN mean'),('mean_verified',ORANGE,'MATSim mean'),('best_predicted',BLUE,'GNN best'),('best_verified',ORANGE,'MATSim best')]: axs[0].plot(x,100*(g[col]-f0),color=c,ls='--' if col.startswith('best') else '-',label=label)
    axs[0].plot(x,100*(g.verified_of_predicted_best-f0),color=GREEN,lw=1,label='MATSim of GNN-best'); axs[0].legend(ncol=2,fontsize=8)
    for col,c,label in [('bias_pp',BLUE,'Mean bias'),('mae_pp',ORANGE,'MAE'),('car_bias_pp',GREY,'Car bias'),('pt_bias_pp',GREEN,'PT bias')]: axs[1].plot(x,g[col],color=c,label=label)
    axs[1].axhline(0,color=GREY,ls=':'); axs[1].legend(ncol=2,fontsize=8)
    axs[2].plot(x,g.spearman,color=BLUE,label='All new candidates'); axs[2].plot(x,g.upper_third_spearman,color=ORANGE,label='Upper predicted third'); axs[2].set_ylim(-1,1); axs[2].axhline(0,color=GREY,ls=':'); axs[2].legend(fontsize=8)
    for ax,ylabel in zip(axs,['Fitness gain (pp)','Prediction error (pp)','Spearman correlation']): axis(ax,'',ylabel)
    axs[-1].set_xlabel('First evaluation generation'); save(fig,out,'03_verified_progression')
    fig,axs=plt.subplots(3,1,figsize=(7.5,8),sharex=True,layout='constrained')
    for label,z in rec.groupby('strategy',sort=False):
        for ax,col in zip(axs,['retained_improvement_pct','recall_at10','mean_top10_gain_pp']): ax.step(z.selected,z[col]*(100 if col=='recall_at10' else 1),where='post',color=COLORS[label],label=LABELS[label],lw=1.6)
    axs[0].axhline(100,color=GREY,ls=':'); axs[0].legend(fontsize=8,ncol=2); axs[1].set_ylim(0,105)
    for ax,ylabel in zip(axs,['Retained archive improvement (%)','Archive top-10 recall (%)','Mean top-10 fitness gain (pp)']): axis(ax,'',ylabel)
    axs[-1].set_xlabel('MATSim verification budget'); save(fig,out,'04_frozen_selection_recovery')
    fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    for ax,col,label in zip(axs,['retained_improvement_pct','recall_at10'],['Retained improvement (%)','Archive top-10 recall (%)']):
        z=sw.pivot(index='jaccard_cap',columns='budget',values=col); vals=z.to_numpy()*(100 if col=='recall_at10' else 1); mesh=ax.pcolormesh(z.columns,z.index,vals,shading='nearest',cmap='viridis',vmax=100); fig.colorbar(mesh,ax=ax,label=label); ax.set(xlabel='Verification budget',ylabel='Maximum Jaccard similarity'); ax.set_facecolor('#eeeeee'); ax.axvline(80,ls='--',color='white',lw=.8)
    save(fig,out,'05_jaccard_sensitivity')
    fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout='constrained'); z=rc[rc.strategy.eq('Rank-matched jaccard_085')]; zz=rc[rc.strategy.eq('Random top 468')]
    for ax,q,title in [(axs[0],z,'Rank-matched random'),(axs[1],zz,'Random from top 468')]:
        q=q[q.budget<=80]; ax.fill_between(q.budget.to_numpy(float),q.q05_gain_pp.to_numpy(float),q.q95_gain_pp.to_numpy(float),color=GREY,alpha=.22,label='Random 5–95%'); ax.plot(q.budget,q.median_gain_pp,color=GREY,label='Random median')
        for label in ('fitness_only','jaccard_085'):
            zz2=rec[rec.strategy.eq(label)]; ax.step(zz2.selected,zz2.best_gain_pp,where='post',label=LABELS[label],color=COLORS[label])
        ax.axhline(100*opt_gain,color='black',ls=':',lw=1,label='Archive best'); axis(ax,'Verification budget','Best verified fitness gain (pp)'); ax.set_title(title); ax.legend(fontsize=8)
    save(fig,out,'06_random_selection_controls')
    fig,ax=plt.subplots(figsize=(7.5,4.4),layout='constrained'); ax.scatter(d.budget_used_m/1000,d.verified_gain_pp,color=GREY,s=8,alpha=.28,rasterized=True,label='Verified archive'); ax.step(frontier.budget_used_m/1000,frontier.verified_gain_pp,color=ORANGE,where='post',label='Verified frontier'); ax.step(pf.budget_used_m/1000,pf.predicted_gain_pp,color=BLUE,where='post',label='Predicted frontier'); axis(ax,'Intervention length (km)','Fitness gain (pp)'); ax.legend(fontsize=8); save(fig,out,'07_budget_fitness_frontier')
    print(st.to_string(index=False),flush=True); print(f'Outputs: {out}',flush=True)

if __name__=='__main__': main()
