#!/usr/bin/env python3
"""Read-only evaluation of the frozen rank audit and original diverse shortlist."""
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
COLORS = {'Top 80': BLUE, 'Rank audit': '#009E73', 'Diverse 40': ORANGE}

def save(fig, out, stem):
    for ext in ('png', 'svg'):
        fig.savefig(out / f'{stem}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def style(ax, x, y):
    ax.set(xlabel=x, ylabel=y)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.18)
    ax.set_axisbelow(True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=DEFAULT)
    p.add_argument('--output', type=Path)
    p.add_argument('--benchmark', type=float, default=.9067532588)
    a = p.parse_args()
    root = a.dataset; v = root/'verification'; prog = root/'analysis_progression'
    out = a.output or root/'analysis_rank_audit'
    f0 = float(json.loads((prog/'summary.json').read_text())['baseline_fitness'])
    archive = pd.read_csv(prog/'archive_scores.csv', usecols=['config_hash','scenario','fitness','archive_rank']).sort_values('archive_rank')
    if archive.config_hash.duplicated().any() or archive.archive_rank.tolist() != list(range(1,len(archive)+1)):
        raise ValueError('Invalid archive')
    def load(n):
        d = pd.read_csv(v/f'verified_fitness_{n}.csv')
        manifest = json.loads((v/f'shortlist_{n}.json').read_text())
        if len(d)!=n or d.config_hash.duplicated().any() or set(d.config_hash)!=set(r['config_hash'] for r in manifest['rows']):
            raise ValueError(f'Invalid collected shortlist {n}')
        d = d.merge(archive,on=['config_hash','scenario'],how='left',validate='one_to_one')
        if d.archive_rank.isna().any() or not (d.predicted_rank==d.archive_rank).all() or not np.allclose(d.predicted_fitness,d.fitness,atol=1e-10,rtol=0):
            raise ValueError(f'Archive mismatch {n}')
        good = d.status.eq('verified')
        if not np.isfinite(d.loc[good,'verified_fitness']).all():
            raise ValueError(f'Nonfinite verified score {n}')
        d['predicted_gain_pp']=100*(d.predicted_fitness-f0)
        d['verified_gain_pp']=np.where(good,100*(d.verified_fitness-f0),np.nan)
        d['error_pp']=d.predicted_gain_pp-d.verified_gain_pp
        return d
    audit=load(480); diverse=load(40)
    if set(audit.loc[audit.archive_rank<=200,'archive_rank'])!=set(range(1,201)):
        raise ValueError('Missing exhaustive ranks 1–200')
    if (diverse.archive_rank<=80).any():
        raise ValueError('Diverse shortlist overlaps top 80')
    overlap=audit.merge(diverse,on='config_hash',suffixes=('_a','_d'))
    both=overlap.status_a.eq('verified') & overlap.status_d.eq('verified')
    if not np.allclose(overlap.loc[both,'verified_fitness_a'],overlap.loc[both,'verified_fitness_d'],atol=1e-10,rtol=0):
        raise ValueError('Conflicting verified results; recollect both shortlists')
    audit['in_rank_audit']=True; audit['in_diverse40']=audit.config_hash.isin(diverse.config_hash)
    diverse['in_rank_audit']=diverse.config_hash.isin(audit.config_hash); diverse['in_diverse40']=True
    d=pd.concat([audit,diverse],ignore_index=True)
    # Prefer successful result for a duplicate; count each design just once.
    d['_ok']=d.status.eq('verified')
    d=d.sort_values(['_ok','in_rank_audit'],ascending=False,kind='stable').drop_duplicates('config_hash').drop(columns='_ok').sort_values('archive_rank')
    d['group']=np.where(d.archive_rank<=80,'Top 80',np.where(d.in_diverse40,'Diverse 40','Rank audit'))
    ok=d[d.status.eq('verified')].copy(); top=ok[ok.archive_rank<=80]
    if len(top)<10: raise ValueError('Need at least ten verified original candidates')
    threshold=float(top.verified_fitness.nlargest(10).iloc[-1]); best80=float(top.verified_fitness.max())
    threshold_pp=100*(threshold-f0); benchmark_pp=100*(a.benchmark-f0)
    ranked=ok.sort_values(['verified_fitness','config_hash'],ascending=[False,True]); best=ranked.iloc[0]
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'legend.fontsize':9,'svg.fonttype':'none'})
    # 1. Global rank versus fitness, zoomed around relevant verified scores.
    fig,ax=plt.subplots(figsize=(8,4.7),layout='constrained')
    ax.plot(archive.archive_rank,100*(archive.fitness-f0),color=GREY,lw=1.3,label='GNN archive predictions')
    ax.axvspan(1,80,color=BLUE,alpha=.06); ax.axvline(80,color=BLUE,ls='--',lw=1)
    for label,c in COLORS.items():
        g=ok[ok.group.eq(label)]; ax.scatter(g.archive_rank,g.verified_gain_pp,s=21,alpha=.75,color=c,label=f'{label} (n={len(g)})')
    ax.axhline(threshold_pp,color=ORANGE,ls='--',lw=1,label='Original top-80 tenth best')
    ax.axhline(benchmark_pp,color='black',ls=':',lw=1,label='Historical MATSim GA best')
    ax.set_xscale('log'); ax.set_xlim(1,len(archive)*1.04)
    ax.set_ylim(min(0.4,float(ok.verified_gain_pp.min())-.05),max(float(ok.verified_gain_pp.max()),float(100*(archive.fitness.max()-f0)))+.07)
    style(ax,'Global GNN archive rank (log scale)','Fitness gain (pp)'); ax.legend(ncol=2); save(fig,out,'01_verified_vs_global_rank')
    # 2. Matched prediction and verification.
    fig,ax=plt.subplots(figsize=(6.3,5.6),layout='constrained')
    vals=np.r_[ok.predicted_gain_pp,ok.verified_gain_pp,benchmark_pp]; lo=vals.min()-.05; hi=vals.max()+.05
    ax.plot([lo,hi],[lo,hi],ls='--',color=GREY,label='Perfect prediction')
    for label,c in COLORS.items():
        g=ok[ok.group.eq(label)]; ax.scatter(g.predicted_gain_pp,g.verified_gain_pp,s=20,alpha=.65,color=c,label=label)
    ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect='equal'); style(ax,'Predicted fitness gain (pp)','Verified fitness gain (pp)'); ax.legend(); save(fig,out,'02_predicted_vs_verified')
    # 3. Prefix of unique selected designs, in predicted rank order (not actual chronology).
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained'); seen=[]; b=[]; t=[]
    for y in d.verified_gain_pp:
        if np.isfinite(y): seen.append(y)
        b.append(max(seen) if seen else np.nan); t.append(sorted(seen,reverse=True)[9] if len(seen)>=10 else np.nan)
    x=np.arange(1,len(d)+1); ax.step(x,b,where='post',color=BLUE,label='Best verified'); ax.step(x,t,where='post',color=ORANGE,label='10th-best verified'); ax.axvline(80.5,color=GREY,ls='--',label='End of original top 80'); ax.axhline(benchmark_pp,color='black',ls=':',label='Historical MATSim GA best'); style(ax,'Unique selected configurations (GNN rank order)','Verified fitness gain (pp)'); ax.legend(); save(fig,out,'03_best_and_tenth_recovery')
    # 4. Verified Pareto frontier, over observed designs only.
    fig,ax=plt.subplots(figsize=(7.5,4.7),layout='constrained')
    for label,c in COLORS.items():
        g=ok[ok.group.eq(label)]; ax.scatter(g.budget_used_m/1000,g.verified_gain_pp,s=23,alpha=.65,color=c,label=label)
    frontier=[]; high=0.0 # baseline is feasible at zero intervention length
    for _,r in ok.sort_values(['budget_used_m','verified_fitness'],ascending=[True,False]).iterrows():
        if r.verified_gain_pp>high: frontier.append(r); high=r.verified_gain_pp
    if frontier:
        pf=pd.DataFrame(frontier); ax.step(np.r_[0,pf.budget_used_m/1000],np.r_[0,pf.verified_gain_pp],where='post',color='black',lw=1.6,label='Observed verified frontier'); pf.to_csv(out/'verified_pareto_frontier.csv',index=False)
    ax.axhline(benchmark_pp,color=GREY,ls=':',label='Historical MATSim GA best'); style(ax,'Intervention length (km)','Verified fitness gain (pp)'); ax.legend(); save(fig,out,'04_verified_budget_fitness')
    # 5. Stratum metrics: only the probability sample, not the purposive diverse 40.
    bands=[('1–80',1,80),('81–200',81,200),('201–500',201,500),('501–1500',501,1500),('1501–end',1501,len(archive))]
    rows=[]
    for label,lo,hi in bands:
        g=audit[audit.archive_rank.between(lo,hi)]; q=g[g.status.eq('verified')]; hits=int((q.verified_fitness>threshold).sum()); n=len(g)
        rows.append(dict(rank_interval=label,population=hi-lo+1,selected=n,verified=len(q),unverified=n-len(q),above_original_tenth=hits,hit_rate_verified=hits/len(q) if len(q) else np.nan,mean_error_pp=q.error_pp.mean(),mae_pp=q.error_pp.abs().mean(),best_verified=q.verified_fitness.max(),estimated_hits=hits*(hi-lo+1)/n if len(q)==n and n else np.nan))
    stats=pd.DataFrame(rows); stats.to_csv(out/'rank_strata_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(7.5,4.5),layout='constrained'); bars=ax.bar(stats.rank_interval,100*stats.hit_rate_verified,color=[BLUE]+['#009E73']*4)
    for bar,(_,r) in zip(bars,stats.iterrows()):
        if r.verified: ax.annotate(f'{int(r.above_original_tenth)}/{int(r.verified)}',(bar.get_x()+bar.get_width()/2,bar.get_height()),xytext=(0,4),textcoords='offset points',ha='center',fontsize=9)
    ax.set_ylim(0,max(5,float((100*stats.hit_rate_verified).max())*1.25)); style(ax,'Global GNN rank interval','Above original top-80 tenth best (%)'); save(fig,out,'05_missed_high_fitness_by_rank')
    d.to_csv(out/'combined_verification.csv',index=False); ranked.head(10).to_csv(out/'best_verified_10.csv',index=False)
    summary=dict(archive_size=len(archive),rank_audit_selected=len(audit),diverse_selected=len(diverse),overlap=len(overlap),unique_selected=len(d),unique_verified=len(ok),top80_verified=len(top),top80_best=best80,top80_tenth=threshold,best_verified=float(best.verified_fitness),best_verified_scenario=str(best.scenario),best_verified_archive_rank=int(best.archive_rank),best_verified_budget_m=float(best.budget_used_m),outside_top80_above_original_tenth=int(((ok.archive_rank>80)&(ok.verified_fitness>threshold)).sum()),observed_recall_at_10=float((ranked.head(10).archive_rank<=80).mean()),top80_regret_pp=100*(float(best.verified_fitness)-best80),retained_observed_gain_pct=100*(best80-f0)/(float(best.verified_fitness)-f0) if best.verified_fitness>f0 else None,note='Recall is relative to the deduplicated observed verified set only. Stratum rates use the frozen probability sample alone; with incomplete verification they are conditional on success. Estimated hits are simple expansion estimates, not guarantees. Prefix is rank order, not actual chronology or cost.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n'); print(json.dumps(summary,indent=2,allow_nan=False)); print('Saved to',out)

if __name__=='__main__': main()
