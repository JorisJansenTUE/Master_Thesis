#!/usr/bin/env python3
"""Retrospective hybrid selection sweep for the two fully verified GA archives.
Read-only inputs; no simulation, inference, or routing. Requires numpy, pandas,
matplotlib. Reproduces original frozen selection memberships before sweeping.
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

PREFIXES = (0, 10, 20, 30, 40, 50, 60, 70, 80)
CAPS = tuple(np.arange(60, 101) / 100)
BUDGETS = (10, 20, 40, 80)


def read(p):
    return json.loads(p.read_text())


def keys(records):
    # Identical to plot_surrogate_ga_full_archive.py.
    return frozenset((str(i['segment_id']), i['intervention_type'],
                      i.get('road_space_variant') or '',
                      tuple(sorted(map(str, i.get('target_link_ids') or []))))
                     for i in records)


def sweep(root, seed, expected):
    a = root / 'analysis_full_archive'
    state = read(root / 'optimization_state.json')
    summary = read(a / 'summary.json')
    d = pd.read_csv(a / 'full_archive.csv').sort_values('predicted_rank').reset_index(drop=True)
    if state['phase'] != 'complete' or state['evaluation_backend'] != 'surrogate_tt' or int(state['seed']) != seed:
        raise ValueError(f'Wrong run: {root}')
    ranked = sorted(((k, e) for k, e in state['archive'].items()
                     if e.get('fitness_source') == 'surrogate_tt' and e.get('fitness') is not None
                     and np.isfinite(e['fitness']) and e['fitness'] >= 0),
                    key=lambda x: (-x[1]['fitness'], x[0]))
    n = len(d)
    if not (n == expected == len(ranked) == summary['verified'] == summary['archive_size']):
        raise ValueError(f'Incomplete archive: {root}')
    if not (d.status.eq('verified').all() and d.config_hash.tolist() == [k for k, _ in ranked]
            and d.predicted_rank.tolist() == list(range(1, n+1))
            and np.allclose(d.predicted_fitness, [e['fitness'] for _, e in ranked], atol=1e-10, rtol=0)):
        raise ValueError(f'Archive ranking mismatch: {root}')
    y = d.verified_fitness.to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite verified fitness')
    f0 = float(summary['baseline_fitness'])
    truth = np.lexsort((d.config_hash.to_numpy(), -y))
    actual_rank = np.empty(n, int)
    actual_rank[truth] = np.arange(1, n+1)
    best = y[truth[0]]
    gain = best-f0
    if gain <= 0 or not np.isclose(best, summary['best_verified_fitness'], atol=1e-10, rtol=0):
        raise ValueError('Invalid archive optimum')
    if not np.array_equal(actual_rank, d.archive_verified_rank):
        raise ValueError('Verified rank mismatch')

    vocab, inv, sets = {}, [], []
    for i, (_, e) in enumerate(ranked):
        ids = []
        for k in keys(e['interventions']):
            if k not in vocab:
                vocab[k] = len(inv)
                inv.append([])
            ids.append(vocab[k])
        sets.append(np.asarray(ids, dtype=np.int32))
        for j in ids:
            inv[j].append(i)
    inv = [np.asarray(v, dtype=np.int32) for v in inv]
    lengths = np.asarray([len(x) for x in sets])

    @lru_cache(maxsize=2048)
    def similarities(i):
        hits = np.bincount(np.concatenate([inv[j] for j in sets[i]]), minlength=n) if len(sets[i]) else np.zeros(n, int)
        den = lengths + lengths[i] - hits
        return np.divide(hits, den, out=np.ones(n, float), where=den != 0)

    def choose(cap, prefix, k=80):
        # Exactly the existing greedy algorithm: unrestricted prefix, then
        # compare against EVERY selected member, including that prefix.
        selected = list(range(min(max(1, prefix), k)))
        if cap == 1 or len(selected) == k:
            return np.arange(k)
        maxsim = np.zeros(n)
        for j in selected:
            np.maximum(maxsim, similarities(j), out=maxsim)
        last = selected[-1]
        while len(selected) < k:
            possible = np.flatnonzero(maxsim[last+1:] <= cap)
            if not len(possible):
                break
            last += 1 + int(possible[0])
            selected.append(last)
            np.maximum(maxsim, similarities(last), out=maxsim)
        return np.asarray(selected, int)

    # Validate exactly against saved memberships, not just recovered fitness.
    frozen = pd.read_csv(a / 'frozen_strategy_members.csv')
    # Use the actual original design parameters, not an assumed hybrid cap.
    design = read(root / 'verification' / 'jaccard_selection_design.json')
    if design['evaluation_provenance'] != state['evaluation_provenance']:
        raise ValueError('Frozen design provenance mismatch')
    for name, spec in design['strategies'].items():
        z = frozen[frozen.strategy == name].sort_values('selection_order')
        cap = spec['similarity_cap']
        prefix = int(spec['unrestricted_prefix'])
        idx = np.arange(80) if cap is None else choose(float(cap), prefix)
        if len(idx) != 80 or z.config_hash.tolist() != d.config_hash.iloc[idx].tolist():
            raise ValueError(f'Original membership mismatch: {seed}, {name}')
        print(f'Seed {seed}: reproduced {name}, cap={cap}, prefix={prefix}', flush=True)

    rows, curves = [], []
    for prefix in PREFIXES:
        for cap in CAPS:
            idx = choose(cap, prefix)
            running = np.maximum.accumulate(y[idx])
            recovery = 100*(running-f0)/gain
            hit = np.flatnonzero(recovery >= 95-1e-10)
            need95 = int(hit[0]+1) if len(hit) else 81  # 81 means >80 / not reached
            for k in BUDGETS:
                row = dict(seed=seed, prefix=prefix, cap=cap, budget=k, feasible=len(idx)>=k)
                if len(idx)>=k:
                    chosen = idx[:k]
                    best_i = chosen[np.argmax(y[chosen])]
                    row.update(recovery_pct=float(recovery[k-1]), best_fitness=float(y[best_i]),
                               regret_pp=100*(best-y[best_i]), recall_at1=int(np.any(actual_rank[chosen]==1)),
                               recall_at10=float(np.sum(actual_rank[chosen]<=10)/10),
                               max_predicted_rank=int(chosen.max()+1),
                               best_scenario=d.scenario.iloc[best_i], n_to_95=need95)
                rows.append(row)
            for k, val in enumerate(recovery, 1):
                curves.append(dict(seed=seed, prefix=prefix, cap=cap, budget=k, recovery_pct=val))
        print(f'Seed {seed}: completed prefix {prefix}', flush=True)
    return pd.DataFrame(rows), pd.DataFrame(curves), {name: (int(spec['unrestricted_prefix']), spec['similarity_cap']) for name, spec in design['strategies'].items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed123', type=Path, required=True)
    p.add_argument('--seed321', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    results = [sweep(args.seed123, 123, 5720), sweep(args.seed321, 321, 5705)]
    if results[0][2] != results[1][2]:
        raise ValueError('Frozen strategy parameters differ across seeds')
    hybrid_prefix, hybrid_cap = results[0][2]['hybrid_20_60']
    hybrid_prefix, hybrid_cap = int(hybrid_prefix), float(hybrid_cap)
    if hybrid_prefix not in PREFIXES or hybrid_cap not in CAPS:
        raise ValueError('Original hybrid outside sweep grid')
    rows = pd.concat([r[0] for r in results], ignore_index=True)
    curves = pd.concat([r[1] for r in results], ignore_index=True)
    rows.to_csv(out/'hybrid_per_seed.csv', index=False)
    curves.to_csv(out/'hybrid_recovery_curves.csv.gz', index=False, compression='gzip')
    # Paired comparison: each run has equal weight; infeasible cases stay visible.
    a, b = [rows[rows.seed==s].drop(columns='seed') for s in (123,321)]
    z = a.merge(b, on=['prefix','cap','budget'], suffixes=('_123','_321'), validate='one_to_one')
    z['feasible_both'] = z.feasible_123 & z.feasible_321
    z['worst_recovery_pct'] = z[['recovery_pct_123','recovery_pct_321']].min(axis=1, skipna=False)
    z['mean_recovery_pct'] = z[['recovery_pct_123','recovery_pct_321']].mean(axis=1, skipna=False)
    z['worst_n_to_95'] = z[['n_to_95_123','n_to_95_321']].max(axis=1, skipna=False)
    # Local robustness: worst and average of the two-seed minimum over
    # neighboring caps (+/-0.02) and prefixes (+/-10), not an isolated optimum.
    z['neighborhood_min_pct'] = np.nan
    z['neighborhood_mean_pct'] = np.nan
    z['neighborhood_n'] = 0
    for k in BUDGETS:
        block = z[z.budget==k]
        for i, r in block.iterrows():
            if not r.feasible_both:
                continue
            q = block[(abs(block.cap-r.cap)<=.02000001) & (abs(block.prefix-r.prefix)<=10)]
            if q.feasible_both.all():
                z.loc[i,['neighborhood_min_pct','neighborhood_mean_pct','neighborhood_n']] = [q.worst_recovery_pct.min(),q.worst_recovery_pct.mean(),len(q)]
    z.to_csv(out/'hybrid_combined.csv', index=False)
    primary = z[(z.budget==80)&z.feasible_both].copy()
    cols = ['prefix','cap','recovery_pct_123','recovery_pct_321','worst_recovery_pct','mean_recovery_pct','worst_n_to_95','neighborhood_min_pct','neighborhood_mean_pct','neighborhood_n']
    # Report the best point and the broadest robust regions separately.
    point = primary.sort_values(['worst_recovery_pct','mean_recovery_pct','worst_n_to_95'],ascending=[False,False,True])
    # Interior points only: same 3x5 neighborhood for fair comparisons.
    stable = primary[primary.neighborhood_n==15].sort_values(['neighborhood_min_pct','neighborhood_mean_pct','worst_recovery_pct','mean_recovery_pct'],ascending=False)
    point[cols].to_csv(out/'ranked_point_optima_80.csv',index=False)
    stable[cols].to_csv(out/'ranked_robust_regions_80.csv',index=False)
    print('\nBest individual settings (exploratory):\n',point[cols].head(15).to_string(index=False),flush=True)
    print('\nRobust interior regions (exploratory):\n',stable[cols].head(15).to_string(index=False),flush=True)
    print('\nReference controls:\n',primary[((primary.prefix==0)&primary.cap.isin([.85,.89,1.]))|((primary.prefix==hybrid_prefix)&(primary.cap==hybrid_cap))][cols].to_string(index=False),flush=True)

    plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
    for metric, label, name in [('worst_recovery_pct','Minimum recovery across seeds (%)','01_worst_recovery'),('neighborhood_min_pct','Minimum recovery in neighborhood (%)','02_robustness')]:
        fig, ax = plt.subplots(figsize=(8,4.8), layout='constrained')
        q = primary.pivot(index='prefix',columns='cap',values=metric).reindex(index=PREFIXES,columns=CAPS)
        mesh = ax.pcolormesh(q.columns, q.index, q.to_numpy(), shading='nearest', cmap='viridis', vmin=80, vmax=100)
        fig.colorbar(mesh,ax=ax,label=label,extend='min')
        ax.set(xlabel='Maximum Jaccard similarity', ylabel='Unrestricted fitness-only prefix', yticks=PREFIXES)
        for ext in ('svg','png'):
            fig.savefig(out/f'{name}.{ext}', dpi=300, bbox_inches='tight',facecolor='white')
        plt.close(fig)
    # Curves for the fixed controls and the top robust interior setting.
    settings=[(0,1.,'Fitness-only','#0072B2'),(0,.85,'Jaccard 0.85','#56B4E9'),(hybrid_prefix,hybrid_cap,f'Hybrid 20/60 ({hybrid_cap:.2f})','#CC79A7')]
    if len(stable):
        r=stable.iloc[0]
        settings.append((int(r.prefix),float(r.cap),f'Exploratory: {int(r.prefix)}/{80-int(r.prefix)}, {r.cap:.2f}','#009E73'))
    fig, axs=plt.subplots(1,2,figsize=(10,4.2),sharey=True,layout='constrained')
    for seed,ax in zip((123,321),axs):
        for prefix,cap,label,color in settings:
            q=curves[(curves.seed==seed)&(curves.prefix==prefix)&(curves.cap==cap)]
            ax.step(q.budget,q.recovery_pct,where='post',label=label,color=color,lw=1.5)
        ax.axhline(95,color='#64748b',ls=':',lw=1)
        ax.set(xlim=(1,80),xlabel='MATSim verification budget',title=f'Seed {seed}')
        ax.grid(alpha=.18); ax.spines[['top','right']].set_visible(False)
    axs[0].set_ylabel('Retained archive improvement (%)')
    axs[1].legend(fontsize=8,loc='lower right')
    for ext in ('svg','png'):
        fig.savefig(out/f'03_recovery_comparison.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    print(f'\nOutputs: {out}',flush=True)


if __name__ == '__main__':
    main()
