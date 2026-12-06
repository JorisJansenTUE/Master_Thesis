#!/usr/bin/env python3
"""Retrospective comparison of diversity-first and adaptive GA verification.
Read-only source data; no MATSim, routing, or inference. Requires numpy, pandas,
matplotlib. Stage two of the adaptive selector sees only stage-one observations.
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
CAPS = (.83, .85)
SPLITS = (20, 40, 60)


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

    @lru_cache(maxsize=256)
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


def adapt(p, stage1, observed, sim):
    """The only actual fitness inputs are stage-one observations.
    Ties in nearest similarity use earliest stage-one selection; ties in
    corrected fitness use original predicted rank (already hash-tiebroken).
    """
    sims=np.stack([sim(int(j)) for j in stage1])
    nearest=np.argmax(sims,axis=0)
    similarity=sims[nearest,np.arange(len(p))]
    residual=observed-p[stage1]
    adjustment=similarity*residual[nearest]
    corrected=p+adjustment
    remaining=np.ones(len(p),bool); remaining[stage1]=False
    candidates=np.flatnonzero(remaining)
    order=np.lexsort((candidates,-corrected[candidates]))
    tail=candidates[order[:K-len(stage1)]]
    return tail,corrected,stage1[nearest],similarity


def run(root,seed,expected,sweep,repetitions,random_seed):
    d,p,y,rank,f0,sim,greedy=load(root,seed,expected)
    best=y.max(); gain=best-f0; n=len(y)
    reports=[]; curves=[]; members=[]; diagnostics=[]; random_curves=[]
    def report(name,idx,stage1=0,cap=None,adaptive=False,corrected=None,nearest=None,similarity=None):
        if len(idx)!=K or len(set(idx))!=K: raise ValueError(f'Invalid selection: {name}')
        vals=y[idx]; running=np.maximum.accumulate(vals); rec=100*(running-f0)/gain
        best_i=idx[np.argmax(vals)]; hit=np.flatnonzero(rec>=95-1e-10)
        first=rec[stage1-1] if stage1 else np.nan
        reports.append(dict(seed=seed,strategy=name,stage1_size=stage1,cap=cap,adaptive=adaptive,
                            verification_rounds=2 if adaptive else 1,best_fitness=y[best_i],
                            recovery_pct=rec[-1],regret_pp=100*(best-y[best_i]),
                            stage1_recovery_pct=first,stage2_added_recovery_pct=rec[-1]-first,
                            recall_at1=int(np.any(rank[idx]==1)),recall_at10_pct=100*np.sum(rank[idx]<=10)/10,
                            n_to_95=int(hit[0]+1) if len(hit) else 81,
                            max_predicted_rank=idx.max()+1,best_scenario=d.scenario.iloc[best_i]))
        for k,j in enumerate(idx,1):
            curves.append(dict(seed=seed,strategy=name,budget=k,recovery_pct=rec[k-1]))
            row=dict(seed=seed,strategy=name,selection_order=k,stage=1 if not stage1 or k<=stage1 else 2,
                     config_hash=d.config_hash.iloc[j],scenario=d.scenario.iloc[j],predicted_rank=j+1,
                     verified_rank=rank[j],predicted_fitness=p[j],verified_fitness=y[j])
            if adaptive and k>stage1:
                row.update(corrected_fitness=corrected[j],nearest_stage1_rank=int(nearest[j])+1,
                           nearest_similarity=similarity[j])
            members.append(row)
    report('Fitness-only',np.arange(K))
    forward=greedy(K,.83,20)
    ref=sweep[(sweep.seed==seed)&(sweep.prefix==20)&np.isclose(sweep.cap,.83)&(sweep.budget==K)]
    if len(ref)!=1 or not bool(ref.iloc[0].feasible): raise ValueError('Missing prior hybrid result')
    r=ref.iloc[0]; winner=forward[np.argmax(y[forward])]
    if not (np.isclose(100*(y[winner]-f0)/gain,r.recovery_pct,rtol=0,atol=1e-8)
            and d.scenario.iloc[winner]==r.best_scenario and forward.max()+1==r.max_predicted_rank):
        raise ValueError('Forward hybrid differs from previous sweep')
    report('Forward 20/60 (0.83)',forward,20,.83)
    report('Pure Jaccard 0.85',greedy(K,.85),cap=.85)
    for cap in CAPS:
        for m in SPLITS:
            stage1=greedy(m,cap)
            remain=np.setdiff1d(np.arange(n),stage1)
            # A: no verification feedback; highest original predicted fitness.
            report(f'Reverse {m}/{K-m} ({cap:.2f})',np.r_[stage1,remain[:K-m]],m,cap)
            # C: same first-stage membership as A. No other y values enter adapt().
            tail,corrected,nearest,similarity=adapt(p,stage1,y[stage1].copy(),sim)
            name=f'Adaptive {m}/{K-m} ({cap:.2f})'
            report(name,np.r_[stage1,tail],m,cap,True,corrected,nearest,similarity)
            # Offline diagnostic ONLY: no unobserved values enter the selection.
            # Is residual transfer predictive for held-out candidates, especially elites?
            for group,idx in [('All unverified',remain),('Unverified predicted top 500',remain[remain<500])]:
                residual=y[idx]-p[idx]; correction=corrected[idx]-p[idx]
                raw=np.abs(residual); new=np.abs(y[idx]-corrected[idx])
                corr=(float(np.corrcoef(residual,correction)[0,1])
                      if len(idx)>1 and np.std(residual)>0 and np.std(correction)>0 else np.nan)
                diagnostics.append(dict(seed=seed,strategy=name,group=group,n=len(idx),
                                        raw_mae_pp=100*raw.mean(),corrected_mae_pp=100*new.mean(),
                                        raw_bias_pp=100*(p[idx]-y[idx]).mean(),
                                        corrected_bias_pp=100*(corrected[idx]-y[idx]).mean(),
                                        residual_correction_pearson=corr,mean_nearest_similarity=similarity[idx].mean()))
    # Independent random pools: fixed ranks, not derived from Jaccard membership.
    rng=np.random.default_rng(np.random.SeedSequence([random_seed,seed]))
    for pool,prefix in [(200,0),(500,0),(200,20),(500,20)]:
        label=f'Random top {pool}' if not prefix else f'Top 20 + random top {pool}'
        draws=np.stack([np.r_[np.arange(prefix),rng.choice(np.arange(prefix,pool),K-prefix,replace=False)] for _ in range(repetitions)])
        values=np.maximum.accumulate(y[draws],axis=1); rec=100*(values-f0)/gain
        for k in range(K):
            z=rec[:,k]; q=np.quantile(z,[.05,.5,.95])
            random_curves.append(dict(seed=seed,strategy=label,budget=k+1,repetitions=repetitions,
                                      mean_recovery_pct=z.mean(),q05_recovery_pct=q[0],median_recovery_pct=q[1],q95_recovery_pct=q[2],
                                      prob_at_least_95_pct=100*np.mean(z>=95-1e-10),
                                      prob_recover_best_pct=100*np.mean(np.any(rank[draws[:,:k+1]]==1,axis=1)),
                                      mean_top10_recall_pct=10*np.mean(np.sum(rank[draws[:,:k+1]]<=10,axis=1))))
    print(f'Seed {seed}: {len(reports)} deterministic strategies complete',flush=True)
    return reports,curves,members,diagnostics,random_curves


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed123',type=Path,required=True); ap.add_argument('--seed321',type=Path,required=True)
    ap.add_argument('--sweep',type=Path,required=True,help='Existing analysis_hybrid_comparison directory')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--repetitions',type=int,default=10000); ap.add_argument('--random-seed',type=int,default=20261206)
    a=ap.parse_args()
    if a.repetitions<1: raise ValueError('Positive repetitions required')
    a.output.mkdir(parents=True,exist_ok=True)
    sweep=pd.read_csv(a.sweep/'hybrid_per_seed.csv')
    results=[run(root,seed,n,sweep,a.repetitions,a.random_seed) for root,seed,n in [(a.seed123,123,5720),(a.seed321,321,5705)]]
    tables=[pd.DataFrame(results[0][i]+results[1][i]) for i in range(5)]
    s,c,m,d,r=tables
    for df,name in zip(tables,['strategy_summary','recovery_curves','selection_members','residual_diagnostics','random_recovery_curves']):
        df.to_csv(a.output/f'{name}.csv',index=False)
    pair=s.pivot(index='strategy',columns='seed',values='recovery_pct').rename(columns={123:'recovery_123_pct',321:'recovery_321_pct'})
    pair['mean_recovery_pct']=pair.mean(axis=1); pair['worst_recovery_pct']=pair[['recovery_123_pct','recovery_321_pct']].min(axis=1)
    pair=pair.sort_values(['worst_recovery_pct','mean_recovery_pct'],ascending=False)
    pair.to_csv(a.output/'combined_80.csv')
    # Direct paired adaptive-vs-reversed comparisons, same first-stage candidates.
    comp=[]
    for seed in (123,321):
        for cap in CAPS:
            for m1 in SPLITS:
                z=s[s.seed==seed].set_index('strategy')
                rev=z.loc[f'Reverse {m1}/{K-m1} ({cap:.2f})']; ad=z.loc[f'Adaptive {m1}/{K-m1} ({cap:.2f})']
                comp.append(dict(seed=seed,cap=cap,stage1_size=m1,stage1_recovery_pct=rev.stage1_recovery_pct,
                                 reverse_recovery_pct=rev.recovery_pct,adaptive_recovery_pct=ad.recovery_pct,
                                 adaptive_minus_reverse_pct=ad.recovery_pct-rev.recovery_pct,
                                 adaptive_minus_reverse_fitness_pp=100*(ad.best_fitness-rev.best_fitness)))
    pd.DataFrame(comp).to_csv(a.output/'adaptive_vs_reverse.csv',index=False)
    r[r.budget==K].to_csv(a.output/'random_summary_80.csv',index=False)
    print('\nDeterministic strategies (80 evaluations):\n',pair.to_string(float_format=lambda x:f'{x:.3f}'),flush=True)
    print('\nRandom controls (80 evaluations):\n',r[r.budget==K][['seed','strategy','mean_recovery_pct','q05_recovery_pct','q95_recovery_pct']].to_string(index=False),flush=True)
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    colors={'Fitness-only':'#0072B2','Forward 20/60 (0.83)':'#CC79A7','Reverse 60/20 (0.83)':'#009E73',
            'Reverse 40/40 (0.83)':'#56B4E9','Adaptive 40/40 (0.83)':'#D55E00'}
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),sharey=True,layout='constrained')
    for ax,seed in zip(axs,(123,321)):
        q=r[(r.seed==seed)&(r.strategy=='Random top 200')]
        ax.fill_between(q.budget.to_numpy(float),q.q05_recovery_pct.to_numpy(float),q.q95_recovery_pct.to_numpy(float),color='#777777',alpha=.16,label='Random top 200 (5–95%)')
        ax.plot(q.budget,q.mean_recovery_pct,color='#777777',lw=1,label='Random top 200 (mean)')
        for label,color in colors.items():
            z=c[(c.seed==seed)&(c.strategy==label)]
            ax.step(z.budget,z.recovery_pct,where='post',color=color,lw=1.6,label=label)
        ax.axhline(100,color='black',lw=.8,ls=':'); ax.axvline(40,color='#D55E00',lw=.8,ls=':')
        ax.set(title=f'Seed {seed}',xlabel='MATSim evaluations',xlim=(1,80)); ax.grid(alpha=.18)
    axs[0].set_ylabel('Retained archive improvement (%)'); axs[1].legend(fontsize=8,loc='lower right')
    for ext in ('svg','png'): fig.savefig(a.output/f'01_recovery_comparison.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    # Full budget comparison across stage splits; no post-hoc best-setting selection.
    fig,axs=plt.subplots(1,2,figsize=(9,4),sharey=True,layout='constrained')
    for ax,cap in zip(axs,CAPS):
        for typ,color in [('Reverse','#009E73'),('Adaptive','#D55E00')]:
            for seed,marker in [(123,'o'),(321,'s')]:
                z=s[(s.seed==seed)&(s.cap==cap)&s.strategy.str.startswith(typ)].sort_values('stage1_size')
                ax.plot(z.stage1_size,z.recovery_pct,marker=marker,color=color,alpha=1 if seed==123 else .65,label=f'{typ}, seed {seed}')
        ax.set(title=f'Jaccard cap {cap:.2f}',xlabel='Diversity-first evaluations',xticks=SPLITS); ax.grid(alpha=.18); ax.axhline(100,color='black',lw=.8,ls=':')
    axs[0].set_ylabel('Retained improvement after 80 (%)'); axs[1].legend(fontsize=8)
    for ext in ('svg','png'): fig.savefig(a.output/f'02_stage_split_comparison.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    (a.output/'settings.json').write_text(json.dumps(dict(total_budget=K,caps=CAPS,stage1_sizes=SPLITS,random_repetitions=a.repetitions,random_seed=a.random_seed,primary_reverse='Reverse 60/20 (0.83)',primary_adaptive='Adaptive 40/40 (0.83)',reference='Retrospective full-archive comparison; not independent validation. Adaptive curve intermediate positions are ordering diagnostics, not independent smaller-budget protocols.'),indent=2)+'\n')
    print(f'Outputs: {a.output}',flush=True)


if __name__=='__main__': main()
