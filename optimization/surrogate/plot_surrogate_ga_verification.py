#!/usr/bin/env python3
"""Read-only plots of the completed surrogate GA verification shortlists.
Requires numpy, pandas, matplotlib. No simulations or routing are performed.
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
COLORS = {'Top 80': BLUE, 'Diverse 40': ORANGE}
BENCHMARK = 0.9067532588


def save(fig, out, stem):
    for ext in ('png', 'svg'):
        fig.savefig(out / f'{stem}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def style(ax, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=.18)
    ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=DEFAULT)
    p.add_argument('--output', type=Path)
    p.add_argument('--benchmark', type=float, default=BENCHMARK,
                   help='Historical best MATSim fitness; use same reference definition')
    a = p.parse_args()
    root = a.dataset
    out = a.output or root / 'analysis_verification_80_40'
    v = root / 'verification'
    prog = root / 'analysis_progression'
    f0 = float(json.loads((prog / 'summary.json').read_text())['baseline_fitness'])
    archive = pd.read_csv(prog / 'archive_scores.csv', usecols=['config_hash','scenario','fitness','archive_rank'])
    if archive.config_hash.duplicated().any():
        raise ValueError('Duplicate archive hashes')
    frames = []
    for size, name in [(80, 'Top 80'), (40, 'Diverse 40')]:
        d = pd.read_csv(v / f'verified_fitness_{size}.csv')
        if len(d) != size or d.config_hash.duplicated().any():
            raise ValueError(f'Unexpected shortlist size or duplicate hashes: {size}')
        d = d.merge(archive, on=['config_hash','scenario'], how='left', validate='one_to_one')
        if d.archive_rank.isna().any() or not np.allclose(d.predicted_fitness, d.fitness, atol=1e-10, rtol=0):
            raise ValueError(f'Shortlist {size} does not match the saved GA archive')
        if not (d.predicted_rank == d.archive_rank).all():
            raise ValueError(f'Shortlist {size} ranks do not match global archive ranks')
        d['group'] = name
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    if d.config_hash.duplicated().any():
        raise ValueError('The two shortlists overlap; expected disjoint 80 and 40')
    if sorted(frames[0].archive_rank.tolist()) != list(range(1,81)):
        raise ValueError('Top 80 does not contain archive ranks 1–80')
    d = d.sort_values('archive_rank').reset_index(drop=True)
    good = d.status.eq('verified')
    if not np.isfinite(d.loc[good, 'verified_fitness']).all():
        raise ValueError('Verified row with missing/nonfinite fitness')
    d['predicted_gain_pp'] = 100 * (d.predicted_fitness - f0)
    d['verified_gain_pp'] = np.where(good, 100*(d.verified_fitness-f0), np.nan)
    d['error_pp'] = d.predicted_gain_pp-d.verified_gain_pp
    ok = d.loc[good].copy()
    if ok.empty:
        raise ValueError('No verified results to plot')
    if not good.all():
        print('WARNING: some selected configurations are not verified; metrics are conditional on successful verification.')
    top = ok[ok.group.eq('Top 80')]
    threshold = top.verified_fitness.nlargest(10).iloc[-1] if len(top)>=10 else np.nan
    benchmark_pp = 100*(a.benchmark-f0)
    threshold_pp = 100*(threshold-f0)
    ranked = ok.sort_values(['verified_fitness','config_hash'], ascending=[False,True]).copy()
    ranked['combined_verified_rank'] = np.arange(1,len(ranked)+1)
    d = d.merge(ranked[['config_hash','combined_verified_rank']], on='config_hash',how='left')
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.labelsize':11,'legend.fontsize':9,'svg.fonttype':'none'})

    # 1. Matched prediction and actual fitness, on identical scales.
    fig, ax = plt.subplots(figsize=(6.3,5.6),layout='constrained')
    lims = np.r_[ok.predicted_gain_pp,ok.verified_gain_pp,benchmark_pp,0]
    lo, hi = lims.min(),lims.max(); pad=max(.04,.04*(hi-lo))
    lim=(lo-pad,hi+pad)
    ax.plot(lim,lim,'--',color=GREY,lw=1,label='Perfect prediction')
    for name,color in COLORS.items():
        g=ok[ok.group.eq(name)]
        ax.scatter(g.predicted_gain_pp,g.verified_gain_pp,s=25,alpha=.72,color=color,label=f'{name} (n={len(g)})')
    ax.axhline(benchmark_pp,color='black',ls=':',lw=1,label='Historical MATSim GA best')
    ax.set(xlim=lim,ylim=lim,aspect='equal')
    style(ax,'Predicted fitness gain (pp)','Verified fitness gain (pp)')
    ax.legend(loc='upper left'); save(fig,out,'01_predicted_vs_verified')

    # 2. Global archive rank: preserve the diverse shortlist's true rank.
    fig,ax=plt.subplots(figsize=(8,4.7),layout='constrained')
    ar=archive.sort_values('archive_rank')
    ax.plot(ar.archive_rank,100*(ar.fitness-f0),color=GREY,lw=1.5,label='GNN archive predictions')
    ax.axvspan(1,80,color=BLUE,alpha=.06)
    ax.axvline(80,color=BLUE,ls='--',lw=1)
    for name,color in COLORS.items():
        g=ok[ok.group.eq(name)]
        ax.scatter(g.archive_rank,g.verified_gain_pp,s=24,color=color,alpha=.78,label=f'{name}: MATSim')
    if np.isfinite(threshold):
        missed=ok[(ok.archive_rank>80)&(ok.verified_fitness>threshold)]
        ax.axhline(threshold_pp,color=ORANGE,ls='--',lw=1,label='10th-best verified top-80 fitness')
        ax.scatter(missed.archive_rank,missed.verified_gain_pp,facecolors='none',edgecolors='black',s=75,lw=1.2,label='Outside top 80, above threshold')
    ax.axhline(benchmark_pp,color='black',ls=':',lw=1,label='Historical MATSim GA best')
    ax.set_xscale('log'); ax.set_xlim(1,ar.archive_rank.max()*1.04)
    style(ax,'Global GNN archive rank (log scale)','Fitness gain (pp)')
    ax.legend(loc='best',ncol=2); save(fig,out,'02_verified_vs_global_rank')

    # 3. Prefix verification curve: fixed ordering, NOT completion chronology.
    fig,ax=plt.subplots(figsize=(7.5,4.5),layout='constrained')
    best=[]; tenth=[]; seen=[]
    for value in d.verified_gain_pp:
        if np.isfinite(value): seen.append(value)
        best.append(max(seen) if seen else np.nan)
        tenth.append(sorted(seen,reverse=True)[9] if len(seen)>=10 else np.nan)
    x=np.arange(1,len(d)+1)
    ax.step(x,best,where='post',color=BLUE,lw=2,label='Best verified fitness')
    ax.step(x,tenth,where='post',color=ORANGE,lw=2,label='10th-best verified fitness')
    ax.axvline(80.5,color=GREY,ls='--',lw=1,label='End of original top 80')
    ax.axhline(benchmark_pp,color='black',ls=':',lw=1,label='Historical MATSim GA best')
    style(ax,'Selected configurations (in GNN rank order)','Verified fitness gain (pp)')
    ax.legend(); save(fig,out,'03_best_and_tenth_recovery')

    # 4. Error distributions and modal errors (positive = overprediction).
    fig,axs=plt.subplots(1,2,figsize=(9,4.2),layout='constrained')
    for i,(name,color) in enumerate(COLORS.items(),1):
        g=ok[ok.group.eq(name)]
        if len(g):
            axs[0].boxplot(g.error_pp,positions=[i],widths=.48,showfliers=False)
            rng=np.random.default_rng(42+i)
            axs[0].scatter(i+rng.uniform(-.13,.13,len(g)),g.error_pp,color=color,s=15,alpha=.65)
    axs[0].set_xticks([1,2],list(COLORS)); axs[0].axhline(0,color=GREY,ls='--')
    style(axs[0],'Shortlist','Predicted − verified fitness (pp)')
    modes=['car','bike','pt']; xx=np.arange(3)
    modal=[]
    for i,(name,color) in enumerate(COLORS.items()):
        g=ok[ok.group.eq(name)]; vals=[]
        for m in modes:
            if {'predicted_'+m+'_score','verified_'+m+'_score'}.issubset(g.columns):
                e=100*(g['predicted_'+m+'_score']-g['verified_'+m+'_score'])
                vals.append(e.mean()); modal.append(dict(group=name,mode=m,n=int(e.count()),bias_pp=e.mean(),mae_pp=e.abs().mean()))
            else: vals.append(np.nan)
        axs[1].bar(xx+(i-.5)*.34,vals,.34,color=color,label=name)
    axs[1].set_xticks(xx,['Car','Bicycle','PT']); axs[1].axhline(0,color=GREY,ls='--')
    style(axs[1],'Mode','Mean modal score error (pp)'); axs[1].legend()
    save(fig,out,'04_prediction_errors')

    # Metrics. Spearman is Pearson on within-group ranks, no scipy needed.
    def stats(g):
        q=g[g.status.eq('verified')]; e=q.error_pp
        return dict(selected=len(g),verified=len(q),status_counts=g.status.value_counts().to_dict(),
                    bias_pp=float(e.mean()) if len(q) else None,mae_pp=float(e.abs().mean()) if len(q) else None,
                    rmse_pp=float(np.sqrt((e**2).mean())) if len(q) else None,
                    spearman=float(q.predicted_fitness.rank().corr(q.verified_fitness.rank())) if len(q)>1 and q.predicted_fitness.nunique()>1 and q.verified_fitness.nunique()>1 else None,
                    best_verified=float(q.verified_fitness.max()) if len(q) else None)
    s={name:stats(d[d.group.eq(name)]) for name in COLORS}; s['combined']=stats(d)
    best_all=float(ok.verified_fitness.max()); best80=float(top.verified_fitness.max()) if len(top) else None
    summary=dict(baseline_fitness=f0,historical_benchmark=a.benchmark,archive_size=len(archive),groups=s,
                 original_top80_tenth_verified=float(threshold) if np.isfinite(threshold) else None,
                 outside_top80_above_original_tenth=int(((ok.archive_rank>80)&(ok.verified_fitness>threshold)).sum()) if np.isfinite(threshold) else None,
                 observed_top10_recall=float(ranked.head(10).group.eq('Top 80').mean()) if len(ranked)>=10 else None,
                 best_verified_archive_rank=int(ranked.iloc[0].archive_rank),best_verified_scenario=str(ranked.iloc[0].scenario),
                 best_verified_fitness=best_all,regret_top80_pp=100*(best_all-best80) if best80 is not None else None,
                 retained_observed_gain_pct=100*(best80-f0)/(best_all-f0) if best80 is not None and best_all>f0 else None,
                 note='Observed recall is relative to verified 80+40 only, not the full GA archive. Exact ties broken by config_hash. Prefix uses selected candidates in global rank order, including unsuccessful selections, not chronological attempts or CPU cost. Historical benchmark used for context, not a controlled rerun.')
    d.to_csv(out/'combined_verification.csv',index=False)
    ranked.head(10).to_csv(out/'best_verified_10.csv',index=False)
    pd.DataFrame(modal).to_csv(out/'modal_errors.csv',index=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2,allow_nan=False))
    print('Saved analysis to',out)

if __name__=='__main__':
    main()
