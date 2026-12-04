#!/usr/bin/env python3
"""Analyse frozen generation-stratified MATSim verification (no simulations).
Means use inverse inclusion probabilities; rank correlation describes the sample.
All generations refer to newly scored candidates, not the full GA population.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT = Path.home() / 'locarno_ETH_Model/GA_surrogate/tt_v3_50km_seed123_parallel'
BLUE, ORANGE, GREY = '#0072B2', '#D55E00', '#64748b'
COLORS = {'high':BLUE, 'middle':GREY, 'low':ORANGE}
MODES = ('car','bike','pt')

def save(fig, out, stem):
    for ext in ('png','svg'):
        fig.savefig(out/f'{stem}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def style(ax, ylabel, xlabel='First evaluated generation'):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.18); ax.set_axisbelow(True)

def wmean(g, col):
    if g.empty or g[col].isna().any(): return np.nan
    return float(np.average(g[col], weights=g.weight))

def spearman(g):
    return g.predicted_fitness.rank().corr(g.verified_fitness.rank()) if len(g)>=3 else np.nan

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=DEFAULT)
    p.add_argument('--output',type=Path)
    p.add_argument('--size',type=int,default=400)
    p.add_argument('--benchmark',type=float,default=.9067532588)
    a=p.parse_args(); root=a.dataset; v=root/'verification'; prog=root/'analysis_progression'
    out=a.output or root/'analysis_generation_verification'
    manifest=json.loads((v/f'shortlist_{a.size}.json').read_text())
    if manifest.get('selection_method')!='stratified_newly_evaluated_generation':
        raise ValueError('Not the frozen generation-stratified shortlist')
    m=pd.DataFrame(manifest['rows']); d=pd.read_csv(v/f'verified_fitness_{a.size}.csv')
    if len(d)!=a.size or len(m)!=a.size or d.config_hash.duplicated().any() or m.config_hash.duplicated().any() or set(d.config_hash)!=set(m.config_hash):
        raise ValueError('Collected sample does not match frozen shortlist')
    # Use frozen design fields, not mutable status/collector fields.
    fields=['config_hash','scenario','generation','predicted_rank','predicted_fitness','generation_rank','generation_candidate_count','predicted_stratum','generation_best','inclusion_probability']
    d=d.merge(m[fields],on='config_hash',suffixes=('','_manifest'),validate='one_to_one')
    for c in fields[1:]:
        other=c+'_manifest'
        if other in d:
            if pd.api.types.is_numeric_dtype(d[c]):
                same=np.allclose(d[c].astype(float),d[other].astype(float),rtol=0,atol=1e-10)
            else: same=d[c].astype(str).eq(d[other].astype(str)).all()
            if not same: raise ValueError(f'Collector/manifest mismatch: {c}')
            d=d.drop(columns=other)
    f0=float(json.loads((prog/'summary.json').read_text())['baseline_fitness'])
    archive=pd.read_csv(prog/'archive_scores.csv',usecols=['config_hash','scenario','generation','fitness','archive_rank'])
    if archive.config_hash.duplicated().any(): raise ValueError('Duplicate archive configuration')
    arc=archive.rename(columns={'generation':'archive_generation'})
    d=d.merge(arc,on=['config_hash','scenario'],how='left',validate='one_to_one')
    if d.archive_rank.isna().any() or not (d.predicted_rank==d.archive_rank).all() or not (d.generation==d.archive_generation).all() or not np.allclose(d.predicted_fitness,d.fitness,rtol=0,atol=1e-10):
        raise ValueError('Mismatch against GA archive')
    checkpoints=manifest['checkpoints']
    if sorted(d.generation.unique())!=sorted(checkpoints): raise ValueError('Checkpoint mismatch')
    d['weight']=1/d.inclusion_probability
    d['ok']=d.status.eq('verified')
    d['predicted_gain_pp']=100*(d.predicted_fitness-f0)
    d['verified_gain_pp']=np.where(d.ok,100*(d.verified_fitness-f0),np.nan)
    d['error_pp']=d.predicted_gain_pp-d.verified_gain_pp
    if not np.isfinite(d.loc[d.ok,'verified_gain_pp']).all(): raise ValueError('Nonfinite verified fitness')
    for mode in MODES:
        d[f'{mode}_error_pp']=np.where(d.ok,100*(d[f'predicted_{mode}_score']-d[f'verified_{mode}_score']),np.nan)
    # Distinguish the certainty-selected best from the random upper-third sample.
    rows=[]; strata=[]
    for gen,g in d.groupby('generation',sort=True):
        pool=archive[archive.generation.eq(gen)].sort_values('archive_rank')
        n=len(pool); hi=(n+2)//3; mid=(2*n+2)//3
        if len(g)!=20 or not g.generation_candidate_count.eq(n).all() or not np.isclose(g.weight.sum(),n):
            raise ValueError(f'Invalid design weights or sample size for generation {gen}')
        # Verify ranks, strata, and exact sampling probabilities against the archived population.
        ranks=dict(zip(pool.config_hash,range(1,n+1)))
        for r in g.itertuples():
            j=ranks[r.config_hash]; cat='high' if j<=hi else 'middle' if j<=mid else 'low'
            prob=1 if j==1 else 6/(hi-1) if cat=='high' else 7/(mid-hi) if cat=='middle' else 6/(n-mid)
            if j!=r.generation_rank or cat!=r.predicted_stratum or bool(r.generation_best)!=(j==1) or not np.isclose(prob,r.inclusion_probability):
                raise ValueError(f'Invalid sample design: {r.scenario}')
        if g.predicted_stratum.value_counts().to_dict()!={'high':7,'middle':7,'low':6} or g.generation_best.sum()!=1:
            raise ValueError(f'Invalid stratum counts in generation {gen}')
        q=g[g.ok]; complete=len(q)==len(g); best=g[g.generation_best].iloc[0]
        row=dict(generation=int(gen),eligible=n,selected=len(g),verified=len(q),
                 archive_mean_predicted_gain_pp=100*(pool.fitness.mean()-f0),
                 weighted_sample_predicted_gain_pp=wmean(g,'predicted_gain_pp'),
                 weighted_verified_gain_pp=wmean(q,'verified_gain_pp') if complete else np.nan,
                 weighted_bias_pp=wmean(q,'error_pp') if complete else np.nan,
                 weighted_mae_pp=wmean(q.assign(abs_error=q.error_pp.abs()),'abs_error') if complete else np.nan,
                 best_predicted_gain_pp=best.predicted_gain_pp,
                 verified_gain_of_predicted_best_pp=best.verified_gain_pp,
                 best_sample_verified_gain_pp=q.verified_gain_pp.max(),
                 sample_spearman=spearman(q),
                 sample_mean_bias_pp=q.error_pp.mean())
        for mode in MODES:
            row[f'weighted_{mode}_bias_pp']=wmean(q,f'{mode}_error_pp') if complete else np.nan
        rows.append(row)
        for cat,h in g.groupby('predicted_stratum'):
            z=h[h.ok]; full=len(h)==len(z)
            strata.append(dict(generation=int(gen),stratum=cat,selected=len(h),verified=len(z),
                predicted_mean_gain_pp=wmean(h,'predicted_gain_pp'),
                verified_mean_gain_pp=wmean(z,'verified_gain_pp') if full else np.nan,
                bias_pp=wmean(z,'error_pp') if full else np.nan,
                best_verified_gain_pp=z.verified_gain_pp.max()))
    stats=pd.DataFrame(rows); bands=pd.DataFrame(strata); ok=d[d.ok].copy()
    if ok.empty: raise ValueError('No verified results')
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'legend.fontsize':9,'svg.fonttype':'none'})
    x=stats.generation
    # 1. Means and maxima kept separate; maxima compared on identical candidates.
    fig,axs=plt.subplots(2,1,figsize=(8,7.2),sharex=True,layout='constrained')
    ax=axs[0]; ax.plot(x,stats.archive_mean_predicted_gain_pp,color=BLUE,label='Archive mean (GNN)'); ax.plot(x,stats.weighted_sample_predicted_gain_pp,'o--',color=BLUE,alpha=.55,ms=3,label='Sample mean (GNN, weighted)'); ax.plot(x,stats.weighted_verified_gain_pp,'o-',color=ORANGE,ms=4,label='Estimated mean (MATSim, weighted)'); ax.axhline(0,color=GREY,ls=':',lw=1); style(ax,'Mean fitness gain (pp)',''); ax.legend()
    ax=axs[1]; ax.plot(x,stats.best_predicted_gain_pp,'o-',color=BLUE,ms=4,label='Highest GNN prediction'); ax.plot(x,stats.verified_gain_of_predicted_best_pp,'o--',color=ORANGE,ms=4,label='MATSim for GNN-best candidate'); ax.plot(x,stats.best_sample_verified_gain_pp,'s-',color=GREY,ms=3,label='Best verified in sample'); ax.axhline(100*(a.benchmark-f0),color='black',ls=':',lw=1,label='Historical MATSim GA best'); style(ax,'Fitness gain (pp)'); ax.legend(); save(fig,out,'01_verified_convergence')
    # 2. Bias and MAE; mode contributions to fitness error.
    fig,axs=plt.subplots(2,1,figsize=(8,7),sharex=True,layout='constrained'); ax=axs[0]
    ax.plot(x,stats.weighted_bias_pp,'o-',color=BLUE,ms=4,label='Weighted mean error'); ax.plot(x,stats.weighted_mae_pp,'s--',color=ORANGE,ms=3,label='Weighted MAE'); ax.axhline(0,color=GREY,ls=':'); style(ax,'Overall fitness error (pp)',''); ax.legend()
    ax=axs[1]
    for mode,color in zip(MODES,[GREY,'#009E73',BLUE]): ax.plot(x,stats[f'weighted_{mode}_bias_pp'],'o-',ms=3,color=color,label={'car':'Car','bike':'Bicycle','pt':'PT'}[mode])
    ax.axhline(0,color=GREY,ls=':'); style(ax,'Modal score bias (pp)'); ax.legend(); save(fig,out,'02_prediction_error')
    # 3. Within-checkpoint correlation and group separation.
    fig,axs=plt.subplots(2,1,figsize=(8,7),sharex=True,layout='constrained'); ax=axs[0]
    ax.plot(x,stats.sample_spearman,'o-',color=BLUE,ms=4); ax.axhline(0,color=GREY,ls=':'); ax.set_ylim(-1.05,1.05); style(ax,'Sample Spearman correlation','')
    ax=axs[1]
    for cat in ('high','middle','low'):
        g=bands[bands.stratum.eq(cat)]; ax.plot(g.generation,g.verified_mean_gain_pp,'o-',color=COLORS[cat],ms=4,label=cat.capitalize()+' predicted third')
    style(ax,'Estimated mean verified gain (pp)'); ax.legend(); save(fig,out,'03_ranking_and_screening')
    # 4. Every verified point with rank-group color, with no interpolation of outcomes.
    fig,ax=plt.subplots(figsize=(8,4.7),layout='constrained')
    for cat in ('high','middle','low'):
        g=ok[ok.predicted_stratum.eq(cat)]; ax.scatter(g.generation,g.verified_gain_pp,s=19,color=COLORS[cat],alpha=.6,label=cat.capitalize()+' predicted third')
    ax.axhline(100*(a.benchmark-f0),color='black',ls=':',lw=1,label='Historical MATSim GA best'); style(ax,'Verified fitness gain (pp)'); ax.legend(ncol=2); save(fig,out,'04_verified_candidate_distribution')
    stats.to_csv(out/'generation_summary.csv',index=False); bands.to_csv(out/'generation_strata_summary.csv',index=False); d.to_csv(out/'generation_verification.csv',index=False)
    # Observed best across previous rank audit and this sample, without using the
    # purposively sampled audit in the generation statistics above.
    observed=ok[['config_hash','scenario','archive_rank','verified_fitness','predicted_fitness','budget_used_m']].copy()
    audit=root/'analysis_rank_audit/combined_verification.csv'
    if audit.exists():
        old=pd.read_csv(audit); old=old[old.status.eq('verified')][observed.columns]
        overlap=observed.merge(old,on='config_hash',suffixes=('_new','_old'))
        if not np.allclose(overlap.verified_fitness_new,overlap.verified_fitness_old,rtol=0,atol=1e-10): raise ValueError('Conflicting results in previous audit; recollect')
        observed=pd.concat([observed,old]).drop_duplicates('config_hash')
    observed=observed.sort_values(['verified_fitness','config_hash'],ascending=[False,True]); observed.head(10).to_csv(out/'best_observed_10.csv',index=False)
    # JSON-safe null for unavailable estimates.
    def val(x): return float(x) if pd.notna(x) and np.isfinite(x) else None
    summary=dict(selected=len(d),verified=len(ok),status_counts=d.status.value_counts().to_dict(),checkpoints=checkpoints,complete_checkpoints=int((stats.verified==stats.selected).sum()),first_checkpoint=stats.iloc[0].to_dict(),last_checkpoint=stats.iloc[-1].to_dict(),best_generation_sample_scenario=str(ok.loc[ok.verified_fitness.idxmax(),'scenario']),best_generation_sample_fitness=val(ok.verified_fitness.max()),unique_observed_verified=len(observed),best_observed_scenario=str(observed.iloc[0].scenario),best_observed_fitness=val(observed.iloc[0].verified_fitness),mean_sample_spearman=val(stats.sample_spearman.mean()),note='Weighted means estimate newly evaluated candidate means at sampled generations; missing verified outcomes suppress weighted estimates for affected groups. Correlations and maxima are sample statistics, not archive-wide values. Previous audit used only for combined observed top ten.')
    for k in ('first_checkpoint','last_checkpoint'):
        summary[k]={name:val(x) for name,x in summary[k].items()}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n'); print(json.dumps(summary,indent=2,allow_nan=False)); print('Saved to',out)

if __name__=='__main__': main()
