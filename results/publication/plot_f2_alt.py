#!/usr/bin/env python3
"""F2: paired predicted and MATSim-verified GA discovery statistics.
Read-only analysis of a completed, fully verified surrogate archive.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

ROOT = Path.home() / 'locarno_ETH_Model'
DATASET = ROOT / 'GA_surrogate' / 'tt_v3_50km_seed123_parallel'
OUT = ROOT / 'publication_plots' / 'f2_revised'
COLUMN_WIDTH = 252 / 72.27


def read_json(path):
    return json.loads(path.read_text())


def load_archive(dataset, verified_path):
    state = read_json(dataset / 'optimization_state.json')
    if state.get('phase') != 'complete' or state.get('evaluation_backend') != 'surrogate_tt':
        raise ValueError('Expected a completed TT surrogate GA.')
    generations = sorted(int(h['generation']) for h in state['history'])
    if generations != list(range(int(state['generations']))):
        raise ValueError('Incomplete or duplicate generation history.')

    # The GA records the first evaluation generation separately from creation.
    # The full shortlist exporter uses created_generation in its generation field.
    rows = []
    for key, entry in state['archive'].items():
        if entry.get('fitness_source') != 'surrogate_tt':
            continue
        f = float(entry['fitness'])
        if not np.isfinite(f) or not 0 <= f <= 1:
            raise ValueError(f'Invalid surrogate fitness: {key}')
        rows.append(dict(config_hash=key, scenario=entry['scenario'],
                         created_generation=int(entry['created_generation']),
                         generation=int(entry['evaluated_generation']),
                         predicted_fitness=f))
    archive = pd.DataFrame(rows)
    if archive.empty or archive.config_hash.duplicated().any() or archive.scenario.duplicated().any():
        raise ValueError('Empty or duplicated surrogate archive.')
    if not archive.generation.isin(generations).all():
        raise ValueError('Evaluation generation outside completed history.')
    if (archive.created_generation > archive.generation).any():
        raise ValueError('Evaluation precedes candidate creation.')
    n = len(archive)

    if verified_path is None:
        preferred = dataset / 'verification' / f'verified_fitness_{n}.csv'
        if preferred.is_file():
            verified_path = preferred
        else:
            # Some full-archive exports use a requested size larger than n.
            # Only select files containing every archive fingerprint exactly once.
            matches = []
            for path in sorted((dataset / 'verification').glob('verified_fitness_*.csv')):
                keys = pd.read_csv(path, usecols=['config_hash'], dtype=str).config_hash
                if len(keys) == n and set(keys) == set(archive.config_hash):
                    matches.append(path)
            if len(matches) != 1:
                raise ValueError(f'Expected one full verification CSV; found {matches}. Use --verified.')
            verified_path = matches[0]

    v = pd.read_csv(verified_path, dtype={'config_hash': str, 'scenario': str})
    required = {'config_hash', 'scenario', 'generation', 'status',
                'predicted_fitness', 'verified_fitness'}
    if not required.issubset(v.columns):
        raise ValueError(f'Missing verification columns: {required - set(v.columns)}')
    if v.config_hash.duplicated().any() or v.scenario.duplicated().any():
        raise ValueError('Duplicate verification records.')
    if len(v) != n or set(v.config_hash) != set(archive.config_hash):
        raise ValueError(f'Verification does not cover the full archive: {len(v)} versus {n}.')
    if not v.status.eq('verified').all():
        raise ValueError(f'Not all candidates verified: {v.status.value_counts().to_dict()}')
    if not np.isfinite(v.verified_fitness).all() or not v.verified_fitness.between(0, 1).all():
        raise ValueError('Invalid verified fitness values.')

    d = archive.merge(v.rename(columns={'generation': 'verification_generation',
                                        'predicted_fitness': 'verification_prediction'}),
                      on=['config_hash', 'scenario'], how='left', validate='one_to_one')
    if d.verified_fitness.isna().any():
        raise ValueError('Verification scenario names do not match archive.')
    if not np.allclose(d.predicted_fitness, d.verification_prediction, rtol=0, atol=1e-10):
        raise ValueError('Verification predictions do not match frozen archive.')
    if not np.array_equal(d.created_generation, d.verification_generation):
        raise ValueError('Verification creation generations do not match archive.')
    if 'evaluated_generation' in d.columns and not np.array_equal(d.generation, d.evaluated_generation):
        raise ValueError('Verification evaluation generations do not match archive.')

    baseline_path = Path(state['baseline']) / 'accessibility_trial08' / 'fitness.json'
    baseline = read_json(baseline_path)
    for field in ('fitness_version', 'reference_sha256'):
        if baseline.get(field) != state.get(field) or not baseline.get(field):
            raise ValueError(f'Baseline cache differs from GA state: {field}')
    f0 = float(baseline['fitness'])
    if not 0 <= f0 < 1:
        raise ValueError('Invalid baseline fitness.')

    print(f'Archive: {n:,} unique surrogate evaluations; all MATSim-verified.')
    print(f'Verification: {verified_path}')
    print(f'Baseline fitness: {f0:.15f}')
    return d, generations, f0, verified_path, baseline_path


def aggregate(d, generations, f0):
    g = d.groupby('generation').agg(
        n_candidates=('config_hash', 'size'),
        predicted_best=('predicted_fitness', 'max'),
        predicted_mean=('predicted_fitness', 'mean'),
        verified_best=('verified_fitness', 'max'),
        verified_mean=('verified_fitness', 'mean'),
    ).reindex(generations)
    g.index.name = 'generation'
    g['n_candidates'] = g.n_candidates.fillna(0).astype(int)
    g['cumulative_candidates'] = g.n_candidates.cumsum()
    for col in ('predicted_best', 'predicted_mean', 'verified_best', 'verified_mean'):
        g[col + '_reduction_pct'] = 100 * (g[col] - f0) / (1 - f0)
    # Extra diagnostics in CSV only. The mean gap is a matched mean error;
    # the best gap may compare two different candidates.
    g['mean_prediction_error_pp'] = 100 * (g.predicted_mean - g.verified_mean)
    g['predicted_best_so_far'] = g.predicted_best.cummax().ffill()
    g['verified_best_so_far'] = g.verified_best.cummax().ffill()
    for col in ('predicted_best_so_far', 'verified_best_so_far'):
        g[col + '_reduction_pct'] = 100 * (g[col] - f0) / (1 - f0)
    return g.reset_index()


def exploitation_statistics(d, g, f0):
    # Both rankings and errors use matched candidate-level records.
    # Ties in predicted fitness are broken deterministically by config_hash.
    scale = 100 / (1 - f0)
    d = d.sort_values(['generation', 'config_hash']).copy()
    d['error_reduction_pp'] = scale * (d.predicted_fitness - d.verified_fitness)
    rows = []
    incumbent = None
    for generation in g.generation:
        q = d[d.generation == generation].sort_values(
            ['predicted_fitness', 'config_hash'], ascending=[False, True])
        if not q.empty:
            candidate = q.iloc[0]
            if incumbent is None or candidate.predicted_fitness > incumbent.predicted_fitness:
                incumbent = candidate
        top = q.head(10)
        rows.append(dict(
            generation=generation,
            incumbent_hash=None if incumbent is None else incumbent.config_hash,
            incumbent_predicted_reduction_pct=np.nan if incumbent is None else scale * (incumbent.predicted_fitness - f0),
            incumbent_verified_reduction_pct=np.nan if incumbent is None else scale * (incumbent.verified_fitness - f0),
            incumbent_error_reduction_pp=np.nan if incumbent is None else incumbent.error_reduction_pp,
            mean_error_reduction_pp=q.error_reduction_pp.mean(),
            top10_mean_error_reduction_pp=top.error_reduction_pp.mean() if len(top)==10 else np.nan,
            top10_count=len(top),
        ))
    result = g.merge(pd.DataFrame(rows), on='generation', validate='one_to_one')
    if not np.allclose(result.incumbent_predicted_reduction_pct,
                       result.predicted_best_so_far_reduction_pct,
                       atol=1e-10, rtol=0, equal_nan=True):
        raise ValueError('Incumbent predictions disagree with cumulative best.')
    valid = result.incumbent_verified_reduction_pct.notna()
    if (result.loc[valid, 'incumbent_verified_reduction_pct'] >
        result.loc[valid, 'verified_best_so_far_reduction_pct'] + 1e-10).any():
        raise ValueError('Verified incumbent exceeds best verified candidate.')
    return result


def plot(g, out, usetex):
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'text.usetex': usetex,
        'font.size': 9, 'axes.labelsize': 9,
        'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'legend.fontsize': 8, 'axes.linewidth': .6,
        'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
        'xtick.major.width': .6, 'ytick.major.width': .6,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': 600,
    })
    fig, (a, b) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 3.65), sharex=True)
    fig.subplots_adjust(left=.18, right=.95, bottom=.12, top=.86, hspace=.65)
    blue, black, gray = '#377EB8', '#222222', '#999999'
    x = g.generation
    a.step(x, g.verified_best_so_far_reduction_pct, where='post',
           color=gray, lw=1.1, label='Best verified')
    a.step(x, g.incumbent_predicted_reduction_pct, where='post',
           color=blue, lw=1.2, label='Predicted incumbent')
    a.step(x, g.incumbent_verified_reduction_pct, where='post',
           color=black, lw=1.2, label='Verified incumbent')
    a.set_ylabel(r'Reduction [\%]' if usetex else 'Reduction [%]')
    b.plot(x, g.mean_error_reduction_pp, color=gray, lw=1.1, label='All candidates')
    b.plot(x, g.top10_mean_error_reduction_pp, color=blue, lw=1.2, label='Top 10 predicted')
    b.axhline(0, color='.55', lw=.7, zorder=1)
    b.set_ylabel('Prediction error [pp]')
    b.set_xlabel('Generation')
    for i, ax in enumerate((a,b)):
        ax.grid(axis='y', color='.90', lw=.4)
        ax.set_axisbelow(True)
        ax.tick_params(pad=3)
        ax.text(0, 1.025, f'({chr(97+i)})', transform=ax.transAxes,
                va='bottom', ha='left', fontweight='bold', fontsize=8)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos: f'{y:g}'))
    # Set limits on major tick boundaries; preserve negative errors.
    for ax, cols in [(a, ['incumbent_predicted_reduction_pct','incumbent_verified_reduction_pct','verified_best_so_far_reduction_pct']),
                     (b, ['mean_error_reduction_pp','top10_mean_error_reduction_pp'])]:
        vals = g[cols].to_numpy(float)
        lo, hi = min(0., float(np.nanmin(vals))), max(0., float(np.nanmax(vals)))
        if lo == hi: hi = lo + 1.
        ticks = MaxNLocator(nbins=4, steps=[1,2,2.5,5,10]).tick_values(lo,hi)
        ax.set_ylim(ticks[0],ticks[-1]); ax.set_yticks(ticks)
    first,last = int(x.min()),int(x.max())
    if first < last:
        b.set_xlim(first,last)
        locator=MaxNLocator(nbins=5, integer=True, steps=[1,2,5,10])
        ticks=[int(t) for t in locator.tick_values(first,last)
               if first+.08*(last-first)<t<last-.08*(last-first)]
        b.set_xticks([first,*ticks,last])
    else:
        b.set_xlim(first-.5,first+.5); b.set_xticks([first])
    a.tick_params(axis='x',length=0,labelbottom=False)
    for ax in (a,b):
        ax.legend(loc='lower center',bbox_to_anchor=(.55,1.10),ncol=2,
                  frameon=False, handlelength=1.8, columnspacing=.9,
                  handletextpad=.4,borderaxespad=0)
    for ext in ('pdf','svg','png'):
        fig.savefig(out / f'f2_ga_convergence.{ext}')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=DATASET)
    p.add_argument('--verified', type=Path, default=None)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--usetex', action='store_true')
    a = p.parse_args()
    d, generations, f0, verified_path, baseline_path = load_archive(a.dataset, a.verified)
    g = exploitation_statistics(d, aggregate(d, generations, f0), f0)
    a.out.mkdir(parents=True, exist_ok=True)
    g.to_csv(a.out / 'f2_generation_statistics.csv', index=False)
    plot(g, a.out, a.usetex)
    summary = dict(dataset=str(a.dataset), verification_csv=str(verified_path),
                   baseline_source=str(baseline_path), baseline_fitness=f0,
                   candidates=len(d), completed_generations=len(generations),
                   empty_generations=g.loc[g.n_candidates.eq(0), 'generation'].tolist(),
                   grouping='first surrogate evaluation generation; unique candidates only',
                   best_predicted_fitness=float(d.predicted_fitness.max()),
                   best_verified_fitness=float(d.verified_fitness.max()),
                   incumbent_tie_policy='retain earlier incumbent on exact ties; config_hash within generation',
                   top10_policy='ten highest predicted fitness among newly evaluated candidates in each generation',
                   final_incumbent_hash=g.incumbent_hash.iloc[-1],
                   final_incumbent_predicted_reduction_pct=float(g.incumbent_predicted_reduction_pct.iloc[-1]),
                   final_incumbent_verified_reduction_pct=float(g.incumbent_verified_reduction_pct.iloc[-1]))
    (a.out / 'f2_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(g[['generation', 'n_candidates', 'predicted_best_reduction_pct',
             'verified_best_reduction_pct', 'mean_prediction_error_pp']].to_string(index=False))
    print(f'Output: {a.out}')


if __name__ == '__main__':
    main()
