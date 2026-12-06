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
from matplotlib.lines import Line2D

ROOT = Path.home() / 'locarno_ETH_Model'
OUT = ROOT / 'publication_plots' / 'f2_two_runs'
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


def resolve_run(root, seed, override):
    # Use the two designated experiment directories, never infer by seed.
    run_names = {
        123: 'tt_v3_50km_seed123_parallel',
        321: 'tt_v3_50km_seed321_fast',
    }
    run = Path(override) if override is not None else root / 'GA_surrogate' / run_names[seed]
    if not (run / 'optimization_state.json').is_file():
        raise FileNotFoundError(f'Seed {seed}: missing state at {run / "optimization_state.json"}')
    print(f'Seed {seed}: {run}', flush=True)
    return run


def generation_statistics(d, generations, f0, seed):
    scale = 100 / (1 - f0)
    rows = []
    for generation in generations:
        q = d.loc[d['generation'].eq(generation)].sort_values(
            ['predicted_fitness', 'config_hash'], ascending=[False, True])
        errors = scale * (q['predicted_fitness'] - q['verified_fitness'])
        row = dict(seed=seed, generation=generation, n_candidates=len(q),
                   top10_count=min(10, len(q)),
                   mean_error_reduction_pp=errors.mean(),
                   top10_mean_error_reduction_pp=(errors.iloc[:10].mean()
                                                   if len(q) >= 10 else np.nan))
        if len(q):
            best = q.iloc[0]
            row.update(best_predicted_hash=best['config_hash'],
                       best_predicted_fitness=best['predicted_fitness'],
                       best_predicted_verified_fitness=best['verified_fitness'],
                       best_predicted_reduction_pct=scale*(best['predicted_fitness']-f0),
                       best_predicted_verified_reduction_pct=scale*(best['verified_fitness']-f0),
                       best_predicted_error_pp=errors.iloc[0])
        rows.append(row)
    g = pd.DataFrame(rows)
    if g['n_candidates'].sum() != len(d):
        raise ValueError('Generation aggregation lost candidates.')
    return g


def plot(g, out, usetex, wide=False):
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Computer Modern Roman', 'STIXGeneral', 'DejaVu Serif'] if usetex else ['STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'text.usetex': usetex,
        'font.size': 9, 'axes.labelsize': 9,
        'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'legend.fontsize': 8, 'axes.linewidth': .6,
        'axes.spines.top': True, 'axes.spines.right': True,
        'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
        'xtick.major.width': .6, 'ytick.major.width': .6,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': 600,
    })
    # Hue identifies the seed; shade identifies the quantity. All curves solid.
    colors = {
        123: ('#0072B2', '#6BA6C8'),
        321: ('#D55E00', '#DD9769'),
    }
    specs = [
        [('best_predicted_reduction_pct', 'Predicted'),
         ('best_predicted_verified_reduction_pct', 'Verified')],
        [('top10_mean_error_reduction_pp', 'Top 10'),
         ('mean_error_reduction_pp', 'All candidates')],
    ]
    fig, axs = plt.subplots(2, 1, figsize=(516/72.27 if wide else COLUMN_WIDTH, 3.35), sharex=True)
    fig.subplots_adjust(left=.10 if wide else .18, right=.95, bottom=.135, top=.94, hspace=.28)
    x0, x1 = int(g.generation.min()), int(g.generation.max())
    for i, (ax, spec) in enumerate(zip(axs, specs)):
        # Draw secondary curves first so they do not obscure the primary curves.
        for j in (1, 0):
            col, label = spec[j]
            for seed in (123, 321):
                q = g.loc[g.seed.eq(seed)].sort_values('generation')
                ax.plot(q.generation, q[col], color=colors[seed][j], ls='-', lw=1.2,
                        solid_capstyle='butt', zorder=4-j, clip_on=False)
        ax.grid(axis='y', color='.90', lw=.4)
        ax.set_axisbelow(True)
        ax.tick_params(pad=3)
        ax.text(0, 1.018, f'({chr(97+i)})', transform=ax.transAxes,
                va='bottom', ha='left', fontweight='bold', fontsize=8)
        values = g[[s[0] for s in spec]].to_numpy(float)
        lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
        lo, hi = min(lo, 0), max(hi, 0)
        ax.axhline(0, color='.55', lw=.7, zorder=1)
        if lo == hi:
            lo, hi = lo-.5, hi+.5
        ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 4, 5, 10]).tick_values(lo, hi)
        ax.set_ylim(ticks[0], ticks[-1]); ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos: f'{y:g}'))
        # Conventional legend; order groups entries by seed.
        handles = [Line2D([0], [0], color=colors[seed][j], lw=1.2,
                          solid_capstyle='butt', label=f'Run {1 if seed == 123 else 2} – {"All" if label == "All candidates" else label}')
                   for seed in (123, 321) for j, (_, label) in enumerate(spec)]
        legend = ax.legend(handles=handles, loc='lower right' if i == 0 else 'upper right',
                           ncol=1, frameon=True, fancybox=False, shadow=False,
                           facecolor='white', edgecolor='.65', framealpha=1,
                           borderpad=.35, labelspacing=.24, handlelength=2.1,
                           handletextpad=.45, borderaxespad=.45)
        legend.get_frame().set_linewidth(.5)
    axs[0].set_ylabel(r'Reduction [\%]' if usetex else 'Reduction [%]')
    axs[1].set_ylabel('Mean error [pp]')
    axs[1].set_xlabel('Generation')
    if x0 < x1:
        ticks = MaxNLocator(nbins=5, integer=True, steps=[1,2,5,10]).tick_values(x0,x1)
        ticks = [int(t) for t in ticks if x0+.08*(x1-x0)<t<x1-.08*(x1-x0)]
        axs[1].set_xlim(x0,x1); axs[1].set_xticks([x0,*ticks,x1])
    else:
        axs[1].set_xlim(x0-.5,x0+.5); axs[1].set_xticks([x0])
    axs[0].tick_params(axis='x',length=0,labelbottom=False)
    for ext in ('pdf','svg','png'):
        fig.savefig(out / f'f2_ga_convergence_two_runs.{ext}')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    for seed in (123,321):
        p.add_argument(f'--run{seed}', type=Path)
        p.add_argument(f'--verified{seed}', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--usetex', action='store_true')
    p.add_argument('--wide', action='store_true', help='Use 516 pt instead of 252 pt width')
    a = p.parse_args()
    out = a.out or a.root/'publication_plots'/'f2_two_runs'
    frames, summaries, states = [], [], []
    for seed in (123,321):
        run = resolve_run(a.root, seed, getattr(a,f'run{seed}'))
        state = read_json(run/'optimization_state.json')
        if state.get('seed') != seed:
            raise ValueError(f'Wrong seed in {run}: {state.get("seed")}')
        d, generations, f0, verified, baseline = load_archive(run, getattr(a,f'verified{seed}'))
        g = generation_statistics(d, generations, f0, seed)
        frames.append(g); states.append(state)
        summaries.append(dict(seed=seed, dataset=str(run), verification_csv=str(verified),
                              baseline_source=str(baseline), baseline_fitness=f0,
                              candidates=len(d), completed_generations=len(generations),
                              empty_generations=g.loc[g.n_candidates.eq(0),'generation'].tolist(),
                              fewer_than_ten=g.loc[g.n_candidates.lt(10),'generation'].tolist(),
                              weighted_mean_error_pp=float(np.average(g.loc[g.n_candidates.gt(0),'mean_error_reduction_pp'],weights=g.loc[g.n_candidates.gt(0),'n_candidates']))))
    if not np.isclose(summaries[0]['baseline_fitness'],summaries[1]['baseline_fitness'],atol=1e-12,rtol=0):
        raise ValueError('Baseline fitness differs between runs.')
    for key in ('fitness_version','fitness_settings','reference_sha256','attachment_sha256','baseline_hashes','budget_m'):
        if key not in states[0] or states[0][key] != states[1].get(key):
            raise ValueError(f'GA comparability check failed: {key}')
    for key in ('checkpoint','fixed','baseline','reference','attachments','spatial','floor'):
        p0,p1 = [s['evaluation_provenance'] for s in states]
        if key not in p0 or p0[key] != p1.get(key):
            raise ValueError(f'Surrogate comparability check failed: {key}')
    for key in ('population_size','elites','immigrants','operator_version','generations'):
        if states[0].get(key) != states[1].get(key):
            print(f'NOTE: {key} differs between runs: {states[0].get(key)} vs {states[1].get(key)}')
    combined = pd.concat(frames, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out/'f2_generation_statistics.csv', index=False)
    for seed,g in zip((123,321),frames):
        g.to_csv(out/f'f2_seed{seed}_statistics.csv',index=False)
    (out/'f2_summary.json').write_text(json.dumps(dict(runs=summaries,
        grouping='new unique candidates by first surrogate evaluation generation',
        best_policy='highest predicted within generation, ties by config_hash; same candidate verified',
        top10_policy='ten highest predicted within generation; missing if fewer than ten',
        error_units='percentage points of baseline-relative insufficiency reduction; predicted minus verified'),indent=2)+'\n')
    plot(combined,out,a.usetex,a.wide)
    print(f'Output: {out}')


if __name__ == '__main__':
    main()
