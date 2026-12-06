#!/usr/bin/env python3
"""T3: single-column IEEE portfolio-screening table from existing results.

No simulations, inference, or portfolio selection are performed. Standard library only.
"""
import argparse
import csv
import json
import math
from pathlib import Path

METHODS = (
    ('Fitness-only', 'Fitness-only'),
    ('Jaccard 0.85', 'Jaccard'),
    ('Reverse D60/F20 (0.85)', 'Hybrid'),
    ('Random top 200', 'Random'),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path.home() / 'locarno_ETH_Model/GA_surrogate')
    parser.add_argument('--results', type=Path, help='Existing portfolio_per_seed.csv')
    parser.add_argument('--seed123-summary', type=Path)
    parser.add_argument('--seed321-summary', type=Path)
    parser.add_argument('--output', type=Path, default=Path('thesis_tables'))
    args = parser.parse_args()
    results = args.results or args.base / 'analysis_one_stage_portfolios/portfolio_per_seed.csv'
    summaries = {
        123: args.seed123_summary or args.base / 'tt_v3_50km_seed123_parallel/analysis_full_archive/summary.json',
        321: args.seed321_summary or args.base / 'tt_v3_50km_seed321_fast/analysis_full_archive/summary.json',
    }
    with results.open(newline='') as f:
        source = list(csv.DictReader(f))
    rows = []
    for run, (seed, path) in enumerate(summaries.items(), 1):
        summary = json.loads(path.read_text())
        baseline = float(summary['baseline_fitness'])
        max_gain = 100 * (float(summary['best_verified_fitness']) - baseline)
        n = int(summary['verified'])
        if max_gain <= 0 or n != int(summary['archive_size']):
            raise ValueError(f'Invalid full-archive summary: {path}')
        for strategy, label in METHODS:
            match = [r for r in source if int(r['seed']) == seed and r['strategy'] == strategy
                     and int(r['portfolio_size']) == 5 and math.isclose(float(r['portfolio_cap']), .85)]
            if len(match) != 1:
                raise ValueError(f'Expected one row for seed {seed}, {strategy}; found {len(match)}')
            r = match[0]
            if not math.isclose(float(r['complete']), 1., abs_tol=1e-12):
                raise ValueError(f'Incomplete portfolios for {seed}, {strategy}; report completion explicitly.')
            reps = int(r['repetitions'])
            if reps != (10000 if r['kind'] == 'random' else 1):
                raise ValueError(f'Unexpected repetitions: {seed}, {strategy}, {reps}')
            mean = 100 * (float(r['mean_fitness']) - baseline)
            if not math.isclose(mean, max_gain * float(r['mean_recovery_pct']) / 100, abs_tol=1e-9):
                raise ValueError(f'Inconsistent baseline or archive reference: {seed}, {strategy}')
            rows.append(dict(run=run, seed=seed, screening=label, source_strategy=strategy,
                             verification_budget=80,
                             mean_gain_pp=mean,
                             min_gain_pp=max_gain * float(r['weakest_recovery_pct']) / 100,
                             mean_jaccard=float(r['mean_jaccard']), n90=float(r['n_ge90']),
                             completion=float(r['complete']), repetitions=reps))

    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Quality of five-alternative portfolios under different screening strategies.}',
             r'\label{tab:portfolio_screening}', r'\footnotesize',
             r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
             r' & \multicolumn{2}{c}{Run 1} & \multicolumn{2}{c}{Run 2} \\',
             r'\cmidrule(lr){2-3} \cmidrule(l){4-5}',
             r'Screening & Gain (pp) & $N_{90}$ & Gain (pp) & $N_{90}$ \\', r'\midrule']
    lookup = {(r['run'], r['screening']): r for r in rows}
    best = {run: max(r['mean_gain_pp'] for r in rows if r['run']==run)
            for run in (1, 2)}
    best_n = {run: max(r['n90'] for r in rows if r['run']==run)
              for run in (1, 2)}
    for _, label in METHODS:
        fields = [label]
        for run in (1, 2):
            r = lookup[run, label]
            gain = f"{r['mean_gain_pp']:.2f}"
            n90 = f"{r['n90']:.1f}" if r['repetitions'] > 1 else f"{r['n90']:.0f}"
            if math.isclose(r['mean_gain_pp'], best[run], abs_tol=1e-10):
                gain = r'\textbf{' + gain + '}'
            if math.isclose(r['n90'], best_n[run], abs_tol=1e-10):
                n90 = r'\textbf{' + n90 + '}'
            fields.extend((gain, n90))
        lines.append(' & '.join(fields) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\par\smallskip',
        r'\begin{minipage}{\columnwidth}', r'\footnotesize',
        r'Gain: mean verified fitness gain over baseline; $N_{90}$: number of alternatives retaining at least 90\% of the maximum verified gain in the run. '
        r'All portfolios satisfy a Jaccard cap of 0.85. Screening uses 80 MATSim evaluations; random results average 10,000 draws from the predicted top 200.',
        r'\end{minipage}', r'\end{table}'])
    args.output.mkdir(parents=True, exist_ok=True)
    tex = args.output / 'T3.tex'
    tex.write_text('\n'.join(lines) + '\n')
    with (args.output / 'T3.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(tex)
    print(args.output / 'T3.csv')


if __name__ == '__main__':
    main()
