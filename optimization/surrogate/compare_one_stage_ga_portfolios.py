#!/usr/bin/env python3
"""One-round GA verification screening and post-verification policy portfolios.
Reads completed GA states and full archive analysis; never runs simulations.
All screening uses predicted ranks and intervention sets only. Verified fitness
is used only to evaluate the shortlist and construct the final portfolio.
Requires numpy, pandas, matplotlib. Random controls use fixed rank pools.
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K = 80
SIZES = (5, 10)
PORT_CAPS = (.70, .80, .85, .90, .95, 1.0)

def keys(records):
    return frozenset((str(i['segment_id']), i['intervention_type'],
                      i.get('road_space_variant') or '',
                      tuple(sorted(map(str, i.get('target_link_ids') or []))))
                     for i in records)


def read(path):
    return json.loads(path.read_text())


def load(root, seed, expected):
    s = read(root/'optimization_state.json')
    base = root/'analysis_full_archive'
    summary = read(base/'summary.json')
    d = pd.read_csv(base/'full_archive.csv').sort_values('predicted_rank').reset_index(drop=True)
    if s['phase'] != 'complete' or s['evaluation_backend'] != 'surrogate_tt' or int(s['seed']) != seed:
        raise ValueError(f'Wrong completed GA state: {root}')
    ranked = sorted(((h,e) for h,e in s['archive'].items()
                     if e.get('fitness_source') == 'surrogate_tt' and e.get('fitness') is not None
                     and np.isfinite(e['fitness']) and e['fitness'] >= 0),
                    key=lambda x: (-x[1]['fitness'],x[0]))
    n = len(d)
    if not (n == expected == len(ranked) == summary['verified'] == summary['archive_size']
            and d.status.eq('verified').all() and not d.config_hash.duplicated().any()
            and d.config_hash.tolist() == [h for h,_ in ranked]
            and np.array_equal(d.predicted_rank, np.arange(1,n+1))
            and np.allclose(d.predicted_fitness, [e['fitness'] for _,e in ranked], atol=1e-10,rtol=0)):
        raise ValueError(f'Archive mismatch: {root}')
    p = d.predicted_fitness.to_numpy(float)
    y = d.verified_fitness.to_numpy(float)
    f0 = float(summary['baseline_fitness'])
    truth = np.lexsort((d.config_hash.to_numpy(),-y))
    rank = np.empty(n,int); rank[truth] = np.arange(1,n+1)
    if not (np.isfinite(y).all() and y.max()>f0 and np.array_equal(rank,d.archive_verified_rank)
            and np.isclose(y.max(),summary['best_verified_fitness'],atol=1e-10,rtol=0)):
        raise ValueError(f'Invalid verified fitness: {root}')
    # Inverted index, same unweighted exact intervention keys as prior scripts.
    vocab, inv, sets = {}, [], []
    for i,(_,e) in enumerate(ranked):
        ids=[]
        for k in keys(e['interventions']):
            if k not in vocab:
                vocab[k]=len(inv); inv.append([])
            ids.append(vocab[k])
        sets.append(np.asarray(ids,dtype=np.int32))
        for j in ids: inv[j].append(i)
    inv=[np.asarray(z,dtype=np.int32) for z in inv]
    lengths=np.array([len(z) for z in sets])

    @lru_cache(maxsize=1024)
    def sim(i):
        hits=np.bincount(np.concatenate([inv[j] for j in sets[i]]),minlength=n) if len(sets[i]) else np.zeros(n,int)
        den=lengths+lengths[i]-hits
        return np.divide(hits,den,out=np.ones(n,float),where=den!=0)

    def greedy(k,cap,prefix=1):
        selected=list(range(min(max(1,prefix),k)))
        maxsim=np.zeros(n)
        for j in selected: np.maximum(maxsim,sim(j),out=maxsim)
        last=selected[-1]
        while len(selected)<k:
            possible=np.flatnonzero(maxsim[last+1:]<=cap)
            if not len(possible): break
            last+=1+int(possible[0]); selected.append(last)
            np.maximum(maxsim,sim(last),out=maxsim)
        if len(selected)!=k:
            raise ValueError(f'Only {len(selected)}/{k} candidates at cap {cap}')
        return np.array(selected,int)

    frozen=pd.read_csv(base/'frozen_strategy_members.csv')
    ref=frozen[frozen.strategy=='jaccard_085'].sort_values('selection_order')
    if ref.config_hash.tolist()!=d.config_hash.iloc[greedy(K,.85)].tolist():
        raise ValueError('Pure Jaccard 0.85 membership differs from frozen analysis')
    return d,p,y,rank,f0,sim,greedy


def screening(n, greedy):
    """All memberships are fixed before any verified values are consulted."""
    choices = {'Fitness-only': np.arange(K)}
    for cap in (.70,.80,.83,.85,.89,.90,.95):
        choices[f'Jaccard {cap:.2f}'] = greedy(K,cap)
    for prefix,caps in ((20,(.70,.83,.85,.90)),(40,(.83,.85))):
        for cap in caps:
            choices[f'Forward F{prefix}/D{K-prefix} ({cap:.2f})'] = greedy(K,cap,prefix)
    for cap in (.83,.85):
        for m in (20,40,60):
            first = greedy(m,cap)
            rest = np.setdiff1d(np.arange(n),first,assume_unique=True)
            choices[f'Reverse D{m}/F{K-m} ({cap:.2f})'] = np.r_[first,rest[:K-m]]
    for name,ids in choices.items():
        if len(ids)!=K or len(set(ids))!=K:
            raise ValueError(f'Invalid screening {name}')
    return choices


def greedy_reference(rank,sim,cap):
    """Full archive greedy benchmark, not an optimal combinatorial portfolio."""
    order = np.argsort(rank)
    maxsim = np.zeros(len(rank))
    chosen = []
    for j in order:
        if maxsim[j] <= cap:
            chosen.append(j)
            if len(chosen)==max(SIZES): break
            np.maximum(maxsim,sim(int(j)),out=maxsim)
    return np.array(chosen,int)


def select_batch(ordered,J,lookup,cap):
    """Greedy verified-fitness ordering, all pairs constrained, no forced fill.
    ordered: (replications, pool size) global indices sorted by verified rank.
    Return global indices; -1 denotes a missing portfolio member.
    """
    r,w=ordered.shape
    result=np.full((r,max(SIZES)),-1,dtype=int)
    if not w: return result
    local=lookup[ordered]
    if (local<0).any(): raise ValueError('Missing similarity row')
    blocked=np.zeros((r,w),bool)
    cols=np.arange(w)[None,:]; rows=np.arange(r)
    for k in range(max(SIZES)):
        available=~blocked
        ok=available.any(axis=1)
        if not ok.any(): break
        pos=available.argmax(axis=1)
        chosen=ordered[rows,pos]
        result[ok,k]=chosen[ok]
        similarities=J[local[rows,pos,None],local]
        blocked |= (cols<=pos[:,None]) | (similarities>cap) | (~ok[:,None])
    return result


def metrics_batch(ids, gains, y, J, lookup, k):
    """Quality conditional on complete k-member portfolios; yield unconditional."""
    ids=ids[:,:k]
    valid=ids>=0; safe=np.maximum(ids,0)
    vals=gains[safe]; n=valid.sum(axis=1); complete=n==k
    sums=(vals*valid).sum(axis=1)
    avg=np.divide(sums,n,out=np.full(len(n),np.nan),where=n>0)
    worst=np.min(np.where(valid,vals,np.inf),axis=1); worst[n==0]=np.nan
    best=vals[:,0].copy(); best[n==0]=np.nan
    local=lookup[safe]; local=np.maximum(local,0)
    ji,jj=np.triu_indices(k,1)
    jv=J[local[:,ji],local[:,jj]]
    pair_valid=valid[:,ji]&valid[:,jj]; count=pair_valid.sum(axis=1)
    mj=np.divide((jv*pair_valid).sum(axis=1),count,out=np.full(len(n),np.nan),where=count>0)
    xj=np.max(np.where(pair_valid,jv,-np.inf),axis=1); xj[count==0]=np.nan
    return dict(size=n.astype(float),complete=complete.astype(float),
                mean_recovery_pct=np.where(complete,avg,np.nan),
                weakest_recovery_pct=np.where(complete,worst,np.nan),
                best_recovery_pct=best,
                mean_fitness=np.where(complete,np.mean(y[safe],axis=1),np.nan),
                mean_jaccard=np.where(complete,mj,np.nan),max_jaccard=np.where(complete,xj,np.nan),
                n_ge90=((vals>=90-1e-10)&valid).sum(axis=1).astype(float),
                n_ge95=((vals>=95-1e-10)&valid).sum(axis=1).astype(float),
                all_ge90=(complete&(worst>=90-1e-10)).astype(float),
                all_ge95=(complete&(worst>=95-1e-10)).astype(float))


def summarize(values):
    row={}
    for key,v in values.items():
        z=np.asarray(v,float); z=z[np.isfinite(z)]
        row[key]=float(z.mean()) if len(z) else np.nan
        if key in ('mean_recovery_pct','weakest_recovery_pct','mean_jaccard','max_jaccard','n_ge90','n_ge95'):
            q=np.quantile(z,[.05,.5,.95]) if len(z) else [np.nan]*3
            for suffix,a in zip(('q05','median','q95'),q): row[f'{key}_{suffix}']=a
    return row


def run(root,seed,expected,repetitions,random_seed):
    d,p,y,rank,f0,sim,greedy=load(root,seed,expected)
    n=len(d); gain=y.max()-f0; gains=100*(y-f0)/gain
    choices=screening(n,greedy)
    # Offline comparator has access to all MATSim results, never a screening method.
    refs={cap:greedy_reference(rank,sim,cap) for cap in PORT_CAPS}
    # Only materialize similarities among the candidates any tested method can use.
    union=np.unique(np.concatenate([np.arange(500),*choices.values(),*refs.values()]))
    lookup=np.full(n,-1,int); lookup[union]=np.arange(len(union))
    J=np.stack([sim(int(i))[union] for i in union])
    print(f'Seed {seed}: {len(choices)} deterministic screeners; similarity matrix {J.shape}',flush=True)
    if not (np.allclose(J,J.T,atol=1e-12,rtol=0) and np.allclose(np.diag(J),1)):
        raise ValueError('Invalid pairwise similarities')
    # All archive checks and selection use original exact-intervention Jaccard.
    # Segment-only similarity adds a location-based diagnostic for final portfolios.
    state=read(root/'optimization_state.json')
    seg={int(i):frozenset(str(a['segment_id']) for a in state['archive'][d.config_hash.iloc[i]]['interventions']) for i in union}
    del state
    def segment_stats(ids):
        v=[len(seg[a]&seg[b])/len(seg[a]|seg[b]) if seg[a]|seg[b] else 1.
           for j,a in enumerate(ids) for b in ids[j+1:]]
        return (np.mean(v),np.max(v)) if v else (np.nan,np.nan)
    rows=[]; members=[]; verification=[]; shortlist=[]
    def record(name,kind,cap,ids,k,draws=1):
        m=metrics_batch(ids,gains,y,J,lookup,k)
        row=dict(seed=seed,strategy=name,kind=kind,portfolio_cap=cap,portfolio_size=k,repetitions=draws,**summarize(m))
        if kind!='random':
            picked=ids[0,:k]; picked=picked[picked>=0]; z=d.iloc[picked]
            row['mean_segment_jaccard'],row['max_segment_jaccard']=segment_stats(picked)
            row['budget_min_km']=z.budget_used_m.min()/1000 if len(z) else np.nan
            row['budget_max_km']=z.budget_used_m.max()/1000 if len(z) else np.nan
            for mode in ('car','bike','pt'):
                c=f'verified_{mode}_score'
                row[f'{mode}_score_range_pp']=100*(z[c].max()-z[c].min()) if len(z) else np.nan
            for j,i in enumerate(picked,1):
                entry=d.iloc[i]
                member=dict(seed=seed,strategy=name,kind=kind,portfolio_cap=cap,portfolio_size=k,
                            selection_order=j,config_hash=entry.config_hash,scenario=entry.scenario,
                            predicted_rank=i+1,verified_rank=rank[i],verified_fitness=y[i],
                            recovery_pct=gains[i],gain_pp=100*(y[i]-f0),budget_used_m=entry.budget_used_m)
                for c in ('verified_car_score','verified_bike_score','verified_pt_score','protected_bike_lane_km','bicycle_street_km','dedicated_bus_lane_km','destination_only_km'):
                    if c in entry: member[c]=entry[c]
                members.append(member)
        rows.append(row)
    def report_screen(name,kind,draws):
        vals=gains[draws]; local=lookup[draws]
        # Per-draw pairwise similarity only for deterministic screeners; random
        # diversity of final portfolios is reported using exactly the same metric.
        fields=dict(best_recovery_pct=vals.max(axis=1),n_ge90=(vals>=90-1e-10).sum(axis=1),n_ge95=(vals>=95-1e-10).sum(axis=1),max_predicted_rank=draws.max(axis=1)+1)
        row=dict(seed=seed,strategy=name,kind=kind,repetitions=len(draws),**summarize(fields))
        if kind!='random':
            ij=np.triu_indices(K,1); vv=J[local[0,ij[0]],local[0,ij[1]]]
            row['mean_shortlist_jaccard']=vv.mean(); row['max_shortlist_jaccard']=vv.max()
            for k,i in enumerate(draws[0],1):
                shortlist.append(dict(seed=seed,strategy=name,selection_order=k,config_hash=d.config_hash.iloc[i],predicted_rank=i+1,verified_rank=rank[i],verified_fitness=y[i]))
        verification.append(row)
    for name,idx in choices.items():
        report_screen(name,'deterministic',idx[None,:])
        ordered=idx[np.argsort(rank[idx])][None,:]
        for cap in PORT_CAPS:
            ids=select_batch(ordered,J,lookup,cap)
            for k in SIZES: record(name,'deterministic',cap,ids,k)
    for cap,idx in refs.items():
        ids=np.full((1,max(SIZES)),-1,int); ids[0,:len(idx)]=idx
        for k in SIZES: record('Full archive greedy reference','reference',cap,ids,k)
    # Fixed independent pools; no rank ranges derived from Jaccard.
    rng=np.random.default_rng(np.random.SeedSequence([random_seed,seed]))
    for pool,prefix in ((200,0),(500,0),(200,20),(500,20)):
        name=f'Random top {pool}' if not prefix else f'Top 20 + random top {pool}'
        draws=np.stack([np.r_[np.arange(prefix),rng.choice(np.arange(prefix,pool),K-prefix,replace=False)] for _ in range(repetitions)])
        report_screen(name,'random',draws)
        ordered=np.take_along_axis(draws,np.argsort(rank[draws],axis=1),axis=1)
        for cap in PORT_CAPS:
            ids=np.concatenate([select_batch(ordered[a:a+256],J,lookup,cap) for a in range(0,repetitions,256)],axis=0)
            for k in SIZES: record(name,'random',cap,ids,k,repetitions)
        print(f'Seed {seed}: {name} complete',flush=True)
    print(f'Seed {seed}: finished portfolio evaluation',flush=True)
    return pd.DataFrame(rows),pd.DataFrame(members),pd.DataFrame(verification),pd.DataFrame(shortlist)


def combined(rows):
    keys=['strategy','kind','portfolio_cap','portfolio_size']
    cols=['complete','size','mean_recovery_pct','weakest_recovery_pct','best_recovery_pct','mean_fitness','mean_jaccard','max_jaccard','n_ge90','n_ge95','all_ge90','all_ge95']
    a,b=[rows.loc[rows.seed==s,keys+cols] for s in (123,321)]
    z=a.merge(b,on=keys,suffixes=('_123','_321'),validate='one_to_one')
    for c in cols:
        pair=z[[c+'_123',c+'_321']]
        z[c+'_mean']=pair.mean(axis=1,skipna=False)
        z[c+'_worst']=pair.max(axis=1,skipna=False) if c in ('mean_jaccard','max_jaccard') else pair.min(axis=1,skipna=False)
    return z


PLOT_NAMES=['Fitness-only','Jaccard 0.85','Jaccard 0.89','Forward F20/D60 (0.83)','Reverse D60/F20 (0.83)','Random top 200','Top 20 + random top 200','Full archive greedy reference']
COLORS=['#0072B2','#56B4E9','#E69F00','#009E73','#CC79A7','#777777','#D55E00','#111111']

def plots(rows,out):
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    for k in SIZES:
        fig,axs=plt.subplots(1,2,figsize=(10.2,4.4),sharey=True,layout='constrained')
        for seed,ax in zip((123,321),axs):
            for name,c in zip(PLOT_NAMES,COLORS):
                q=rows[(rows.seed==seed)&(rows.portfolio_size==k)&(rows.strategy==name)].sort_values('portfolio_cap')
                # Avoid misleading conditional averages for mostly infeasible random portfolios.
                vals=q.mean_recovery_pct.where(q.complete>=.95)
                ax.plot(q.portfolio_cap,vals,marker='o',ms=3,color=c,label=name,ls='--' if name.startswith('Full archive') else '-')
            ax.set(title=f'Seed {seed}',xlabel='Maximum portfolio Jaccard similarity',xticks=PORT_CAPS); ax.grid(alpha=.2)
        axs[0].set_ylabel('Mean portfolio improvement recovery (%)'); axs[1].legend(fontsize=7,loc='best')
        for ext in ('svg','png'): fig.savefig(out/f'portfolio_quality_diversity_k{k}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    # Completion probability is a separate outcome, not silently discarded.
    fig,axs=plt.subplots(1,2,figsize=(10.2,4.2),sharey=True,layout='constrained')
    for seed,ax in zip((123,321),axs):
        for name,c in zip(PLOT_NAMES,COLORS):
            q=rows[(rows.seed==seed)&(rows.portfolio_size==10)&(rows.strategy==name)].sort_values('portfolio_cap')
            ax.plot(q.portfolio_cap,100*q.complete,marker='o',ms=3,color=c,label=name)
        ax.set(title=f'Seed {seed}',xlabel='Maximum portfolio Jaccard similarity',xticks=PORT_CAPS,ylim=(-3,103)); ax.grid(alpha=.2)
    axs[0].set_ylabel('Complete ten-solution portfolios (%)'); axs[1].legend(fontsize=7,loc='best')
    for ext in ('svg','png'): fig.savefig(out/f'portfolio_completion_k10.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed123',type=Path,required=True); ap.add_argument('--seed321',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True); ap.add_argument('--repetitions',type=int,default=10000)
    ap.add_argument('--random-seed',type=int,default=20261206)
    a=ap.parse_args()
    if a.repetitions<1: raise ValueError('Positive repetitions required')
    a.output.mkdir(parents=True,exist_ok=True)
    parts=[run(a.seed123,123,5720,a.repetitions,a.random_seed),run(a.seed321,321,5705,a.repetitions,a.random_seed)]
    rows,members,verification,shortlists=[pd.concat([p[i] for p in parts],ignore_index=True) for i in range(4)]
    rows.to_csv(a.output/'portfolio_per_seed.csv',index=False)
    members.to_csv(a.output/'portfolio_members.csv',index=False)
    verification.to_csv(a.output/'verification_shortlist_summary.csv',index=False)
    shortlists.to_csv(a.output/'verification_shortlist_members.csv',index=False)
    z=combined(rows); z.to_csv(a.output/'portfolio_combined.csv',index=False)
    # Useful comparison slices, do not collapse across different caps or sizes.
    for cap in (.85,.90,1.):
        q=z[(z.portfolio_size==10)&np.isclose(z.portfolio_cap,cap)&(z.kind!='reference')].copy()
        q=q.sort_values(['complete_worst','mean_recovery_pct_worst','weakest_recovery_pct_worst'],ascending=False)
        q.to_csv(a.output/f'comparison_k10_cap{int(round(cap*100)):03d}.csv',index=False)
    (a.output/'settings.json').write_text(json.dumps(dict(verification_budget=K,portfolio_sizes=SIZES,portfolio_caps=PORT_CAPS,random_repetitions=a.repetitions,random_seed=a.random_seed,quality_reference='Maximum verified gain within each archive',selection='One parallel verification round; greedy verified-fitness portfolio after verification',incomplete='Quality and similarity metrics conditional on complete portfolios; completion and near-optimal yield unconditional',full_archive_reference='Greedy benchmark, not exact optimal portfolio',scope='Retrospective two-archive investigation'),indent=2)+'\n')
    plots(rows,a.output)
    cols=['strategy','complete_worst','mean_recovery_pct_123','mean_recovery_pct_321','mean_recovery_pct_worst','weakest_recovery_pct_worst','mean_jaccard_mean']
    for cap in (.85,.90,1.):
        print(f'\nTen-solution portfolios, cap={cap:.2f}')
        print(z[(z.portfolio_size==10)&np.isclose(z.portfolio_cap,cap)&(z.kind!='reference')].sort_values(['complete_worst','mean_recovery_pct_worst'],ascending=False)[cols].to_string(index=False),flush=True)
    print(f'Outputs: {a.output}',flush=True)

if __name__=='__main__': main()
