#!/usr/bin/env python3
"""Presentation plots from the frozen TT v3 pooled Trial08 rankings.

Reads existing scenario_fitness.csv and provenance only. No inference or routing.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter, FixedLocator, NullFormatter

BASE = Path.home() / 'locarno_ETH_Model'
TAG = Path('runs/tt_delay_trial08_added/ranking_trial08_production_freeflow/scenario_fitness.csv')
DEFAULT = [BASE / d / TAG for d in ('gnn_training_tt_delay_expanded_v3',
                                    'gnn_training_tt_delay_trial08_seed123_test')]
INK = '#20303e'
MUTED = '#536575'
BLUE = '#1768a6'
PALE = '#dcecf6'
ORANGE = '#d67a16'
GREEN = '#007f70'


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ranking', type=Path, nargs='+', default=DEFAULT)
    p.add_argument('--output', type=Path, default=BASE/'tt_ranking_presentation')
    p.add_argument('--shortlist', type=int, default=80)
    return p.parse_args()


# The independent test graph was gzip-compressed separately. Its raw file
# hash can differ even when the CSV payload is identical to the training graph.
DUAL_NODES = 'gnn_static/dual_nodes.csv.gz'


def dual_nodes_payload(ranking_path, recorded_hash):
    # <dataset>/runs/<tag>/<ranking>/scenario_fitness.csv
    graph = ranking_path.parents[3] / DUAL_NODES
    raw = graph.read_bytes()
    if hashlib.sha256(raw).hexdigest() != recorded_hash:
        raise ValueError(f'Graph changed since ranking was recorded: {graph}')
    return gzip.decompress(raw)


def compatible_provenance(left, right, left_path, right_path):
    mismatches = []
    for key in left:
        if left[key] == right[key]:
            continue
        if key == 'fixed_files':
            first, other = left[key], right[key]
            for name in sorted(set(first) | set(other)):
                h1, h2 = first.get(name), other.get(name)
                if h1 == h2:
                    continue
                if name == DUAL_NODES and h1 is not None and h2 is not None:
                    if dual_nodes_payload(left_path, h1) == dual_nodes_payload(right_path, h2):
                        print('Verified: dual_nodes.csv.gz has identical decompressed content; '
                              'different gzip hashes accepted.', flush=True)
                        continue
                mismatches.append((f'{key}.{name}', h1, h2))
        else:
            mismatches.append((key, left[key], right[key]))
    if mismatches:
        for name, first, other in mismatches:
            print(f'{name}:\n  first: {first}\n  other: {other}', flush=True)
        raise ValueError(f'Incompatible ranking provenance: {right_path}')


def load(paths):
    frames, reference, seen = [], None, set()
    reference_path = None
    keys = ('fitness_version', 'settings', 'truth_policy', 'floor',
            'checkpoint_sha256', 'reference_sha256', 'mask_sha256', 'fixed_files')
    for i, path in enumerate(paths):
        config = json.loads((path.parent/'evaluation_config.json').read_text())
        meta = json.loads((path.parent/'ranking_metrics.json').read_text())
        signature = {k: config[k] for k in keys}
        if signature['fitness_version'] != 'trial08_statpop_multimodal_park0_low_v1' or signature['truth_policy'] != 'production' or signature['floor'] != 'freeflow':
            raise ValueError(f'Expected production Trial08 / free-flow floor: {path}')
        if reference is not None:
            compatible_provenance(reference, signature, reference_path, path)
        if reference is None:
            reference = signature
            reference_path = path
        d = pd.read_csv(path, dtype={'scenario': str})
        if meta.get('pilot') or len(d) != int(meta['test_size']):
            raise ValueError(f'Incomplete ranking: {path}')
        if d.scenario.isna().any() or d.scenario.duplicated().any():
            raise ValueError(f'Invalid scenario identifiers: {path}')
        if set(d.scenario) != set(config['source_paths']):
            raise ValueError(f'Ranking/source coverage mismatch: {path}')
        sources = {str(Path(config['source_paths'][sid]).resolve()) for sid in d.scenario}
        if len(sources) != len(d) or seen.intersection(sources):
            raise ValueError(f'Duplicate source scenario paths: {path}')
        seen.update(sources)
        cols = ['fitness_matsim', 'fitness_gnn']
        d[cols] = d[cols].apply(pd.to_numeric, errors='raise')
        if not np.isfinite(d[cols].to_numpy()).all() or not d[cols].apply(lambda x:x.between(0,1).all()).all():
            raise ValueError(f'Invalid fitness: {path}')
        d['dataset'] = i
        frames.append(d)
        print(f'{len(d):,} candidates: {path}')
    d = pd.concat(frames, ignore_index=True).sort_values(['scenario','dataset']).reset_index(drop=True)
    # Same deterministic tie policy as the production ranking evaluator,
    # with dataset index as final tie-break for coincident scenario names.
    y, p = d.fitness_matsim.to_numpy(), d.fitness_gnn.to_numpy()
    t, o = np.argsort(-y, kind='stable'), np.argsort(-p, kind='stable')
    n = len(d)
    if n < 10:
        raise ValueError('At least ten candidates required')
    r, s = np.empty(n, int), np.empty(n, int)
    r[t] = np.arange(1,n+1); s[o] = np.arange(1,n+1)
    d['pooled_rank_matsim'], d['pooled_rank_gnn'] = r,s
    best = np.isclose(y,y.max(),atol=1e-12,rtol=0)
    first_best = int(s[best].min())
    best_idx = int(o[first_best-1])
    k = np.arange(1,n+1)
    top10 = np.cumsum(r[o]<=10)/10
    broad_n = math.ceil(.1*n)
    broad = np.cumsum(r[o]<=broad_n)/broad_n
    curve = pd.DataFrame({'selected_for_matsim':k,'fraction_selected':k/n,
        'best_recovered':(k>=first_best).astype(int),'recall_true_top10':top10,
        'recall_true_top10pct':broad,'random_expected_recall':k/n,
        'best_verified_fitness':np.maximum.accumulate(y[o]),
        'best_fitness_regret_pp':100*(y.max()-np.maximum.accumulate(y[o]))})
    return d, curve, o, best_idx


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,
        'axes.labelsize':13,'axes.titlesize':15,'axes.titleweight':'bold',
        'axes.labelcolor':INK,'text.color':INK,'xtick.color':MUTED,'ytick.color':MUTED,
        'axes.edgecolor':'#c3cdd5','axes.spines.top':False,'axes.spines.right':False,
        'axes.axisbelow':True,'svg.fonttype':'none','savefig.facecolor':'white'})


def save(fig, out, stem):
    for ext in ('png','svg'):
        fig.savefig(out/f'{stem}.{ext}', dpi=300, facecolor='white')
    plt.close(fig)


def heading(fig, title, subtitle):
    fig.text(.055,.95,title,fontsize=25,fontweight='bold',va='top')
    fig.text(.057,.886,subtitle,fontsize=12,color=MUTED,va='top')


def ranking_plot(d,o,best_idx,k,out):
    n=len(d); x=d.pooled_rank_gnn.to_numpy(); y=d.pooled_rank_matsim.to_numpy()
    bx,by=x[best_idx],y[best_idx]
    fig=plt.figure(figsize=(12.8,7.2),facecolor='white')
    heading(fig,'AI identifies promising designs, not their exact order',
            f'Frozen travel-time AI model  |  {n:,} held-out designs  |  Rank 1 = best')
    ax=fig.add_axes([.09,.20,.38,.55]); z=fig.add_axes([.59,.20,.36,.55])
    ax.set_title('All evaluated designs',loc='left',pad=12)
    ax.scatter(x,y,s=8,alpha=.19,color=BLUE,edgecolors='none',rasterized=True)
    ax.plot([1,n],[1,n],ls='--',lw=1.3,color=MUTED,label='Perfect ranking')
    # Equal-sized groups of predicted ranks: median actual rank is an honest
    # summary of the overall trend rather than a fitted calibration curve.
    bins=np.array_split(o,min(24,n))
    ax.plot([np.median(x[b]) for b in bins],[np.median(y[b]) for b in bins],
            color=INK,lw=2.3,label='Median MATSim rank')
    ax.set(xlim=(0,n*1.015),ylim=(0,n*1.015),xlabel='AI rank',ylabel='MATSim rank')
    for axis in (ax.xaxis,ax.yaxis): axis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.0f}'))
    ax.grid(alpha=.18); ax.legend(loc='upper left',frameon=False,fontsize=10)
    rho=d[['pooled_rank_gnn','pooled_rank_matsim']].corr(method='pearson').iloc[0,1]
    ax.text(.98,.04,f'Rank correlation: {rho:.2f}',transform=ax.transAxes,ha='right',fontsize=11,color=INK)
    z.set_title(f'AI shortlist: best {k} designs',loc='left',pad=12)
    keep=x<=k; elite=y<=10
    z.axhspan(.85,10.5,color=PALE,zorder=0)
    z.scatter(x[keep & ~elite],y[keep & ~elite],s=27,color='#9aadb9',alpha=.9,edgecolors='white',linewidths=.35,label='Other shortlisted designs')
    z.scatter(x[keep & elite],y[keep & elite],s=48,color=BLUE,edgecolors='white',linewidths=.5,label='Actual top ten')
    if bx<=k:
        z.scatter([bx],[by],s=160,marker='*',color=ORANGE,edgecolors='white',linewidths=.8,zorder=6,label='Actual best design')
    z.set_yscale('log'); z.set(xlim=(0,k+max(1,k*.035)),ylim=(.85,max(12,y[keep].max()*1.25)),xlabel='AI rank',ylabel='MATSim rank (log scale)')
    z.grid(axis='y',which='major',alpha=.18); z.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.0f}' if v>=1 else ''))
    z.legend(loc='upper left',frameon=False,fontsize=9.5)
    actual_at_one=int(y[o[0]])
    fig.text(.09,.105,'Broad screening',fontsize=14,fontweight='bold',color=BLUE)
    fig.text(.09,.067,'Good and poor designs can be separated.',fontsize=11,color=MUTED)
    fig.text(.59,.105,'Detailed simulation decides the winner',fontsize=14,fontweight='bold',color=BLUE)
    fig.text(.59,.067,f'AI rank 1 is MATSim rank {actual_at_one:,}; actual best recovered at AI rank {bx:,}.',fontsize=11,color=MUTED)
    save(fig,out,'tt_ranking_presentation')


def recall_plot(d,c,k,out):
    n=len(d); x=c.selected_for_matsim.to_numpy(); best=int(x[c.best_recovered.eq(1)][0]); full=int(x[c.recall_true_top10.eq(1)][0]); recovered=int(round(10*c.recall_true_top10.iloc[k-1]))
    fig=plt.figure(figsize=(12.8,7.2),facecolor='white')
    heading(fig,'How many detailed simulations are needed?',f'AI ranks {n:,} designs; MATSim evaluates only the selected shortlist.')
    ax=fig.add_axes([.105,.245,.82,.52]); ax.set_xscale('log')
    ax.plot(x,c.random_expected_recall,color='#8b99a5',ls='--',lw=1.6,label='Random selection (expected recall)')
    ax.step(x,c.recall_true_top10pct,where='post',color=GREEN,lw=2,label='Actual top 10%')
    ax.step(x,c.recall_true_top10,where='post',color=BLUE,lw=2.8,label='Actual best 10 designs')
    ax.step(x,c.best_recovered,where='post',color=ORANGE,lw=2,ls='-.',label='Actual best design (recovered or not)')
    ax.axvline(k,color=BLUE,ls=':',lw=1.3,alpha=.8)
    ax.scatter([k],[recovered/10],s=78,color=BLUE,edgecolors='white',linewidths=1,zorder=6)
    ax.scatter([best],[1],s=100,color=ORANGE,marker='*',zorder=6)
    ax.set(xlim=(1,n*1.025),ylim=(-.025,1.055),xlabel='Number of designs retained for MATSim (log scale)',ylabel='Share of actual best designs recovered')
    ticks=[v for v in (1,5,10,20,50,100,200,500,1000,2000) if v<n]+[n]
    # Avoid a label too near the endpoint for non-default dataset sizes.
    ticks=[v for v in ticks[:-1] if v<n/1.18]+[n]
    ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.0f}')); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set_yticks(np.linspace(0,1,6)); ax.grid(axis='y',alpha=.23)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.19),ncol=2,frameon=False,fontsize=10.5,columnspacing=2)
    for xpos,val,sub,color in [(.10,f'{best:,}','to recover the best design',ORANGE),(.40,f'{recovered}/10',f'best designs recovered after {k:,}',BLUE),(.70,f'{full:,}','to recover all ten best designs',GREEN)]:
        fig.text(xpos,.145,val,fontsize=23,fontweight='bold',color=color)
        fig.text(xpos,.105,sub,fontsize=11,color=MUTED)
    fig.text(.10,.038,'Retrospective screening of held-out MATSim results; not a guarantee for newly optimised designs.',fontsize=10.5,color=MUTED)
    save(fig,out,'tt_recall_presentation')


def main():
    a=args(); style(); d,c,o,best_idx=load(a.ranking); n=len(d)
    if not 1<=a.shortlist<=n: raise ValueError('Shortlist outside candidate range')
    a.output.mkdir(parents=True,exist_ok=True)
    ranking_plot(d,o,best_idx,a.shortlist,a.output); recall_plot(d,c,a.shortlist,a.output)
    d.to_csv(a.output/'pooled_tt_ranks.csv',index=False); c.to_csv(a.output/'pooled_tt_recall.csv',index=False)
    print(f'Pooled candidates: {n:,}')
    print(f'Best recovered at {int(d.pooled_rank_gnn.iloc[best_idx])}')
    print(f'Top ten recall at {a.shortlist}: {c.recall_true_top10.iloc[a.shortlist-1]:.0%}')
    print(f'All top ten recovered at {int(c.loc[c.recall_true_top10.eq(1),"selected_for_matsim"].iloc[0])}')
    print(f'Output: {a.output}')


if __name__=='__main__': main()
