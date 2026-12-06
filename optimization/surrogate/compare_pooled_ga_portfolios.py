#!/usr/bin/env python3
"""Pooled GA screening, one verification round of 80, five-alternative portfolio.
Run next to compare_one_stage_ga_portfolios.py. Reads existing results only.
Writes pooled comparisons, membership, and a single-column IEEE LaTeX table.
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from compare_one_stage_ga_portfolios import keys, select_batch

K, P, CAP = 80, 5, .85
METHODS = [('Fitness-only', 'Fitness'), ('Random top 200', 'Random 200'),
           ('Random top 500', 'Random 500'), ('Jaccard 0.85', 'Jaccard'),
           ('Reverse D60/F20 (0.85)', 'Hybrid'), ('Stratified hybrid', 'Strat. hybrid'),
           ('Full archive greedy reference', 'Full archive')]


def load(root, seed, n):
    s = json.loads((root/'optimization_state.json').read_text())
    folder = root/'analysis_full_archive'
    summary = json.loads((folder/'summary.json').read_text())
    d = pd.read_csv(folder/'full_archive.csv').sort_values('predicted_rank').reset_index(drop=True)
    ranked = sorted(((h,e) for h,e in s['archive'].items()
                     if e.get('fitness_source')=='surrogate_tt' and e.get('fitness') is not None
                     and np.isfinite(e['fitness']) and e['fitness']>=0), key=lambda x:(-x[1]['fitness'],x[0]))
    if not (s['phase']=='complete' and s['evaluation_backend']=='surrogate_tt' and int(s['seed'])==seed
            and len(d)==len(ranked)==n==summary['verified']==summary['archive_size']
            and d.status.eq('verified').all() and not d.config_hash.duplicated().any()
            and d.config_hash.tolist()==[h for h,_ in ranked]
            and np.array_equal(d.predicted_rank,np.arange(1,n+1))
            and np.allclose(d.predicted_fitness,[e['fitness'] for _,e in ranked],atol=1e-10,rtol=0)
            and np.isfinite(d.verified_fitness).all()
            and np.isclose(d.verified_fitness.max(),summary['best_verified_fitness'],atol=1e-10,rtol=0)):
        raise ValueError(f'Invalid archive {root}')
    d['seed']=seed
    d['local_predicted_rank']=d.predicted_rank
    d['intervention_keys']=[keys(e['interventions']) for _,e in ranked]
    provenance=s['evaluation_provenance']
    comparable={k:provenance[k] for k in ('checkpoint','fixed','baseline','reference','attachments','spatial','jar','floor','backend')}
    comparable['fitness_settings']=s['fitness_settings']
    comparable['budget_m']=s['budget_m']
    comparable['expected_simulation']=s['expected_simulation']
    return d,summary,comparable


def similarities(d):
    vocab,inv,sets={},{},[]
    for i,rec in enumerate(d.intervention_keys):
        ids=[]
        for k in rec:
            j=vocab.setdefault(k,len(vocab)); ids.append(j); inv.setdefault(j,[]).append(i)
        sets.append(np.array(ids,dtype=np.int32))
    inv=[np.array(inv[j],dtype=np.int32) for j in range(len(vocab))]
    lengths=np.array([len(z) for z in sets]); n=len(d)
    @lru_cache(maxsize=256)
    def sim(i):
        hits=np.bincount(np.concatenate([inv[j] for j in sets[i]]),minlength=n) if len(sets[i]) else np.zeros(n,int)
        den=lengths+lengths[i]-hits
        return np.divide(hits,den,out=np.ones(n,float),where=den!=0)
    return sim


def greedy(order,k,sim,n,cap=CAP):
    maxsim=np.zeros(n); picked=[]
    for j in order:
        if maxsim[j]<=cap:
            picked.append(int(j))
            if len(picked)==k: break
            np.maximum(maxsim,sim(int(j)),out=maxsim)
    return np.array(picked,int)


def hybrid(order,m,k,sim,n):
    first=greedy(order,m,sim,n)
    if len(first)!=m: raise ValueError(f'Could only select {len(first)}/{m} diverse candidates')
    rest=order[~np.isin(order,first)]
    return np.r_[first,rest[:k-m]]


def portfolio_summary(ids,gain,seed,sim=None,J=None,lookup=None):
    # ids is (repetitions,5); -1 means incomplete. Quality conditional on completion.
    valid=ids>=0; safe=np.maximum(ids,0); complete=valid.sum(axis=1)==P
    good=safe[complete]; a,b=np.triu_indices(P,1)
    if len(good):
        vals=gain[good]
        if J is None:
            j=np.array([[sim(int(row[x]))[row[y]] for x,y in zip(a,b)] for row in good])
        else:
            local=lookup[good]; j=J[local[:,a],local[:,b]]
        assert (j<=CAP+1e-12).all()
        mean=vals.mean(axis=1).mean(); low=vals.min(axis=1).mean(); best=vals.max(axis=1).mean(); mj=j.mean(); xj=j.max(axis=1).mean()
    else: mean=low=best=mj=xj=np.nan
    return dict(mean_gain_pp=mean,min_gain_pp=low,best_gain_pp=best,mean_jaccard=mj,max_jaccard=xj,
                complete=float(complete.mean()),mean_size=float(valid.sum(axis=1).mean()),
                portfolio_seed123=float(((seed[safe]==123)&valid).sum(axis=1).mean()),
                portfolio_seed321=float(((seed[safe]==321)&valid).sum(axis=1).mean()))


def make_table(rows,out):
    # Four numeric columns, abbreviated labels, no table* or resizebox.
    lines=[r'\begin{table}[t]',r'\centering',
           r'\caption{Quality and diversity of five-alternative portfolios. Each screening method uses 80 MATSim evaluations; full-archive references use exhaustive verification. Portfolio and screening Jaccard caps are 0.85 where applicable.}',
           r'\label{tab:portfolio_screening}',r'\footnotesize',r'\setlength{\tabcolsep}{3pt}',
           r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',
           r'Screening & Mean & Min. & Mean & Full \\',r' & (pp) & (pp) & $S_J$ & (\%) \\',r'\midrule']
    for group,title in [('123','Search 1'),('321','Search 2'),('pooled','Combined searches')]:
        q=rows[rows.group==group].set_index('strategy')
        if q.empty: continue
        lines.append(r'\multicolumn{5}{@{}l}{\textit{'+title+r'}} \\')
        for method,label in METHODS:
            if method not in q.index: continue
            r=q.loc[method]
            vals=[r.mean_gain_pp,r.min_gain_pp,r.mean_jaccard,100*r.complete]
            fmt=[f'{v:.3f}' if np.isfinite(v) else '--' for v in vals[:2]]+[f'{vals[2]:.2f}' if np.isfinite(vals[2]) else '--',f'{vals[3]:.1f}']
            lines.append(label+' & '+' & '.join(fmt)+r' \\')
        lines.append(r'\midrule' if group!='pooled' else r'\bottomrule')
    if lines[-1]==r'\midrule': lines[-1]=r'\bottomrule'
    lines.extend([r'\end{tabular}',r'\par\vspace{2pt}',r'\begin{minipage}{\columnwidth}',r'\footnotesize',
                  r'Mean and Min.: mean and minimum verified fitness gain over baseline within the portfolio (percentage points); $S_J$: mean pairwise exact-intervention Jaccard similarity; Full: portfolio completion rate. Random results are means over independent draws; quality and similarity are conditional on completion. Hybrid: 60 diversity-constrained and 20 unrestricted fitness-ranked selections. Stratified hybrid: 40 per search (30+10). Full archive: greedy reference, not an optimal portfolio.',
                  r'\end{minipage}',r'\end{table}'])
    out.write_text('\n'.join(lines)+'\n')


def single_rows(path,summaries):
    d=pd.read_csv(path)
    d=d[(d.portfolio_size==P)&np.isclose(d.portfolio_cap,CAP)].copy()
    d=d[d.strategy.isin([x[0] for x in METHODS])]
    d['group']=d.seed.astype(str)
    for metric,src in [('mean_gain_pp','mean_recovery_pct'),('min_gain_pp','weakest_recovery_pct')]:
        d[metric]=[float(v)*(summaries[int(s)]['best_verified_fitness']-summaries[int(s)]['baseline_fitness']) for v,s in zip(d[src],d.seed)]
    for s in (123,321):
        if len(d[d.seed==s])!=6: raise ValueError('Missing individual comparison rows')
    return d[['group','strategy','mean_gain_pp','min_gain_pp','mean_jaccard','complete','size']].rename(columns={'size':'mean_size'})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed123',type=Path,required=True); ap.add_argument('--seed321',type=Path,required=True)
    ap.add_argument('--single-results',type=Path,required=True,help='Existing portfolio_per_seed.csv')
    ap.add_argument('--output',type=Path,required=True); ap.add_argument('--repetitions',type=int,default=10000)
    ap.add_argument('--random-seed',type=int,default=20261206)
    a=ap.parse_args(); assert a.repetitions>0
    a.output.mkdir(parents=True,exist_ok=True)
    old,so,po=load(a.seed123,123,5720); new,sn,pn=load(a.seed321,321,5705)
    if po!=pn: raise ValueError('Different scientific evaluation provenance: '+str([k for k in po if po[k]!=pn[k]]))
    if not np.isclose(so['baseline_fitness'],sn['baseline_fitness'],atol=1e-12,rtol=0): raise ValueError('Different baselines')
    d=pd.concat([old,new],ignore_index=True).sort_values(['predicted_fitness','config_hash'],ascending=[False,True]).reset_index(drop=True)
    if d.config_hash.duplicated().any(): raise ValueError('Unexpected duplicate configuration hashes; inspect before pooling')
    n=len(d); order=np.arange(n); seed=d.seed.to_numpy(); y=d.verified_fitness.to_numpy(float)
    gain=100*(y-so['baseline_fitness']); truth=np.lexsort((d.config_hash.to_numpy(),-y)); rank=np.empty(n,int); rank[truth]=np.arange(n)
    sim=similarities(d)
    print(f'Pooled {n} configurations. Predicted top 80 by seed: {d.head(80).seed.value_counts().to_dict()}',flush=True)
    choices={'Fitness-only':order[:K], 'Jaccard 0.85':greedy(order,K,sim,n), 'Reverse D60/F20 (0.85)':hybrid(order,60,K,sim,n),
             'Stratified hybrid':np.r_[hybrid(order[seed==123],30,40,sim,n),hybrid(order[seed==321],30,40,sim,n)]}
    rows=[]; members=[]; shortlists=[]
    def deterministic(name,idx,reference=False):
        if not reference and (len(idx)!=K or len(set(idx))!=K): raise ValueError(f'Invalid shortlist {name}')
        picked=greedy(truth if reference else idx[np.argsort(rank[idx])],P,sim,n)
        ids=np.full((1,P),-1,int); ids[0,:len(picked)]=picked
        r=portfolio_summary(ids,gain,seed,sim=sim)
        r.update(group='pooled',strategy=name,repetitions=1,screen_seed123=int((seed[idx]==123).sum()),screen_seed321=int((seed[idx]==321).sum()))
        rows.append(r)
        for i,j in enumerate(picked,1):
            rec=d.iloc[j]; members.append(dict(strategy=name,order=i,seed=int(seed[j]),config_hash=rec.config_hash,scenario=rec.scenario,pooled_predicted_rank=int(j+1),local_predicted_rank=int(rec.local_predicted_rank),verified_fitness=y[j],gain_pp=gain[j],budget_used_m=rec.budget_used_m,**{f'{m}_score':rec[f'verified_{m}_score'] for m in ('car','bike','pt')}))
        if not reference:
            for i,j in enumerate(idx,1): shortlists.append(dict(strategy=name,order=i,seed=int(seed[j]),config_hash=d.config_hash.iloc[j],pooled_predicted_rank=int(j+1)))
        print(name, f'portfolio {len(picked)}/{P}, mean gain {r["mean_gain_pp"]:.4f} pp',flush=True)
    for name,idx in choices.items(): deterministic(name,idx)
    deterministic('Full archive greedy reference',order,True)
    # Random controls use fixed pools; compute only the top-500 similarity matrix.
    pool=order[:500]; J=np.stack([sim(int(i))[pool] for i in pool]); lookup=np.full(n,-1,int); lookup[pool]=np.arange(len(pool))
    if not np.allclose(J,J.T,atol=1e-12,rtol=0): raise ValueError('Asymmetric Jaccard')
    rng=np.random.default_rng(a.random_seed)
    for lim in (200,500):
        draws=np.stack([rng.choice(lim,K,replace=False) for _ in range(a.repetitions)])
        ordered=np.take_along_axis(draws,np.argsort(rank[draws],axis=1),axis=1)
        ids=np.concatenate([select_batch(ordered[i:i+256],J,lookup,CAP)[:,:P] for i in range(0,len(draws),256)])
        r=portfolio_summary(ids,gain,seed,J=J,lookup=lookup)
        r.update(group='pooled',strategy=f'Random top {lim}',repetitions=a.repetitions,screen_seed123=float((seed[draws]==123).sum(axis=1).mean()),screen_seed321=float((seed[draws]==321).sum(axis=1).mean()))
        rows.append(r); print(r['strategy'],'complete',r['complete'],flush=True)
    pooled=pd.DataFrame(rows); pooled.to_csv(a.output/'pooled_summary.csv',index=False)
    pd.DataFrame(members).to_csv(a.output/'pooled_portfolio_members.csv',index=False)
    pd.DataFrame(shortlists).to_csv(a.output/'pooled_shortlist_members.csv',index=False)
    singles=single_rows(a.single_results,{123:so,321:sn})
    allrows=pd.concat([singles,pooled],ignore_index=True)
    allrows.to_csv(a.output/'table_results.csv',index=False)
    make_table(allrows,a.output/'table_portfolio_screening.tex')
    print(pooled[['strategy','mean_gain_pp','min_gain_pp','mean_jaccard','complete','screen_seed123','portfolio_seed123']].to_string(index=False),flush=True)

if __name__=='__main__': main()
