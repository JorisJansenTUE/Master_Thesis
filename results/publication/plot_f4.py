#!/usr/bin/env python3
"""Thesis F4: verified Run 2 policy portfolio maps, no simulations or inference.

Place next to plot_best_ga_solution_presentation.py. Reuses its checked Trial08
cache and physical-street readers, but uses publication-sized map layouts.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import geopandas as gpd
import numpy as np
import pandas as pd

from accessibility.calculations.plot_best_ga_solution_presentation import (
    accessibility_changes, physical_streets, boundary, study_area,
    read_json, sha, TYPES, MODES, CHANGE_COLORS, NO_RESIDENTS,
)

BASE = Path.home() / 'locarno_ETH_Model' / 'GA_surrogate'
TEXT_WIDTH = 516.0 / 72.27
STRATEGY = 'Reverse D60/F20 (0.85)'
TOL = 1e-12


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=BASE/'tt_v3_50km_seed321_fast')
    p.add_argument('--members', type=Path, default=BASE/'analysis_one_stage_portfolios/portfolio_members.csv')
    p.add_argument('--verification', type=Path, help='Override verification directory (e.g. scratch copy)')
    p.add_argument('--origins', type=Path, help='Default: spatial_dir/origins.gpkg from GA state')
    p.add_argument('--municipalities', type=Path, help='Optional polygon layer, with CRS')
    p.add_argument('--output', type=Path, default=Path('thesis_figures/F4'))
    p.add_argument('--formats', nargs='+', choices=['pdf', 'svg', 'png'], default=['pdf', 'svg', 'png'])
    p.add_argument('--usetex', action='store_true', help='Use LaTeX if installed; default STIX serif/mathtext')
    return p.parse_args()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(records):
    return frozenset((str(i['segment_id']), i['intervention_type'],
                      i.get('road_space_variant') or '',
                      tuple(sorted(map(str, i.get('target_link_ids') or []))))
                     for i in records)


def select(a, state):
    seed = int(state['seed'])
    require(state['phase'] == 'complete' and state['evaluation_backend'] == 'surrogate_tt',
            'Expected a completed surrogate GA')
    d = pd.read_csv(a.members, dtype={'config_hash': str, 'scenario': str})
    p = d[(d.seed == seed) & d.strategy.eq(STRATEGY) &
          np.isclose(d.portfolio_cap, .85) & d.portfolio_size.eq(5)].copy()
    p = p.sort_values('selection_order').reset_index(drop=True)
    require(len(p) == 5 and p.selection_order.tolist() == list(range(1, 6))
            and p.config_hash.is_unique, 'Expected exactly the frozen five-alternative hybrid portfolio')
    archive = pd.read_csv(a.run/'analysis_full_archive/full_archive.csv', dtype={'config_hash': str})
    require(archive.config_hash.is_unique, 'Duplicate verified archive rows')
    archive = archive.set_index('config_hash')
    for r in p.itertuples():
        entry = state['archive'][r.config_hash]
        v = archive.loc[r.config_hash]
        require(v.status == 'verified' and v.scenario == r.scenario and entry['scenario'] == r.scenario
                and np.isclose(v.verified_fitness, r.verified_fitness, atol=1e-10, rtol=0),
                f'Archive membership/fitness mismatch: {r.scenario}')
    return p


def load(a):
    state = read_json(a.run/'optimization_state.json')
    a.baseline = Path(state['baseline'])
    a.reference = Path(state['reference'])
    a.origins = a.origins or Path(state['spatial_dir'])/'origins.gpkg'
    a.verification = a.verification or a.run/'verification'
    require(sha(a.reference) == state['reference_sha256'], 'Sufficiency reference has changed')
    require(sha(a.reference.with_name(a.reference.stem+'_attachments.json')) == state['attachment_sha256'],
            'Attachment reference has changed')
    p = select(a, state)
    summary = read_json(a.run/'analysis_full_archive/summary.json')
    maps, records, sets, modal_stats = [], [], [], []
    for r in p.itertuples():
        source = a.verification/r.scenario
        for f in ('scenario.json', 'interventions.json', 'run_status.json',
                  'accessibility_trial08/fitness.json', 'accessibility_trial08/accessibility_by_hexagon.csv.gz',
                  'network.xml.gz', 'transit_schedule.xml.gz', 'targets/linkstats.txt.gz'):
            if not (source/f).is_file():
                raise FileNotFoundError(f'{source/f}\nRestore the original MATSim verification cache; do not use surrogate outputs.')
        scenario = read_json(source/'scenario.json')
        require(scenario['config_hash'] == r.config_hash, f'Scenario hash differs: {source}')
        status = read_json(source/'run_status.json')
        for field, value in state['expected_simulation'].items():
            if value is not None:
                require(status.get(field) == value, f'Verification setting {field} differs: {source}')
        interventions = read_json(source/'interventions.json')
        actual = keys(interventions)
        expected = keys(state['archive'][r.config_hash]['interventions'])
        require(actual == expected and len(actual) == len(interventions),
                f'Intervention set differs from archive: {source}')
        sets.append(actual)
        grid, stats, threshold, bf, sf = accessibility_changes(a, source, r.verified_fitness)
        streets, lines, budget = physical_streets(a, source, a.run)
        require(np.isclose(bf['fitness'], summary['baseline_fitness'], atol=1e-10, rtol=0),
                'Baseline cache differs from archive summary')
        gain = 100*(sf['fitness']-bf['fitness'])
        require(np.isclose(gain, r.gain_pp, atol=1e-8, rtol=0) and
                np.isclose(budget, r.budget_used_m, atol=1e-6, rtol=0),
                f'Portfolio gain/budget mismatch: {source}')
        for m in MODES:
            grid[f'{m}_jobs_change'] = grid[f'{m}_jobs_scenario']-grid[f'{m}_jobs_baseline']
            component = next(c for c in sf['components'] if c['mode'] == m)
            require(np.isclose(component['mode_score'], getattr(r, f'verified_{m}_score'), atol=1e-10, rtol=0),
                    f'Modal score mismatch: {source}/{m}')
        i = int(r.selection_order)
        stats.insert(0, 'alternative', i)
        stats.insert(1, 'scenario', r.scenario)
        modal_stats.append(stats)
        records.append(dict(alternative=i, scenario=r.scenario, config_hash=r.config_hash,
                            verified_fitness=sf['fitness'], gain_pp=gain, budget_km=budget/1000,
                            threshold_jobs=threshold, recovery_pct=r.recovery_pct,
                            **{f'{m}_contribution_pp': float(grid[f'{m}_improvement_pp'].sum()) for m in MODES}))
        maps.append((grid, streets, lines))
        print(f'A{i}: {r.scenario}, {gain:+.6f} pp, {budget/1000:.3f} km', flush=True)
    pairs = []
    for i, j in combinations(range(len(sets)), 2):
        sim = len(sets[i] & sets[j])/len(sets[i] | sets[j])
        require(sim <= .85+TOL, 'Final portfolio similarity constraint violated')
        pairs.append(dict(alternative_a=i+1, alternative_b=j+1, jaccard=sim))
    pd.DataFrame(pairs).to_csv(a.output/'F4_pairwise_jaccard.csv', index=False)
    pd.concat(modal_stats, ignore_index=True).to_csv(a.output/'F4_modal_summary.csv', index=False)
    pd.DataFrame(records).to_csv(a.output/'F4_portfolio_summary.csv', index=False)
    p.to_csv(a.output/'F4_portfolio_members.csv', index=False)
    return maps, records, state


def shared_extent(maps):
    # Include every displayed intervention (no corridor clipped by the origin extent).
    bounds = np.asarray([g.total_bounds for grid, _, lines in maps for g in (grid, lines)])
    lo, hi = bounds[:, :2].min(axis=0), bounds[:, 2:].max(axis=0)
    pad = .035*(hi-lo)
    return tuple(np.r_[lo-pad, hi+pad])


def breaks(maps, cols):
    values = np.concatenate([np.abs(g.loc[g.population > 0, c].to_numpy(float))
                             for g, _, _ in maps for c in cols])
    values = values[values > TOL]
    if not len(values):
        return 1., 2.
    a, b = [float(f'{q:.2g}') for q in np.quantile(values, [.5, .9])]
    return a, b if b > a else 2*a


def colors(grid, col, limits):
    v = grid[col].to_numpy(float).copy()
    v[np.abs(v) <= TOL] = 0.
    a, b = limits
    mag = np.abs(v)
    level = np.where(mag <= a, 1, np.where(mag <= b, 2, 3))
    out = np.asarray(CHANGE_COLORS, dtype=object)[3+np.sign(v).astype(int)*level]
    out[grid.population.to_numpy() <= 0] = NO_RESIDENTS
    return out


def frame(ax, bounds, decorate=False):
    x0, y0, x1, y1 = bounds
    ax.set(xlim=(x0,x1), ylim=(y0,y1), aspect='equal')
    ax.set_axis_off()
    if decorate:
        dx, dy = x1-x0, y1-y0
        length = max((x for x in (100,200,500,1000,2000,5000) if x <= .22*dx), default=100)
        x,y = x0+.04*dx,y0+.055*dy
        ax.plot([x,x+length],[y,y], color='black', lw=.8, zorder=20, solid_capstyle='butt')
        ax.text(x+length/2,y+.025*dy,f'{length/1000:g} km' if length>=1000 else f'{length} m',
                ha='center', va='bottom', fontsize=8, zorder=21,
                bbox=dict(facecolor='white',edgecolor='none',pad=.3,alpha=.9))
        ax.annotate('N', xy=(.96,.97), xytext=(.96,.82), xycoords='axes fraction',
                    ha='center', va='center', fontsize=8, zorder=21,
                    arrowprops=dict(arrowstyle='-|>',lw=.7,color='black'))


def outline(ax, grid, muni):
    if muni is not None:
        muni.boundary.plot(ax=ax, color='#8b9196', lw=.35, linestyle=':', zorder=6)
    gpd.GeoSeries([study_area(grid)], crs=grid.crs).boundary.plot(ax=ax,color='#929ba2',lw=.45,zorder=7)


def network_map(ax, grid, streets, lines, muni, bounds, decorate):
    gpd.GeoSeries([study_area(grid)], crs=grid.crs).plot(ax=ax, color='#f7f7f7', lw=0,zorder=1)
    # Street centre-lines reconstructed from the original MATSim endpoints.
    ax.add_collection(LineCollection([list(g.coords) for g in streets.geometry],
                                    colors='#c2c6c9',linewidths=.28,zorder=2))
    display = lines.drop_duplicates(['segment_id','intervention_type'])
    ax.add_collection(LineCollection([list(g.coords) for g in display.geometry],
                                    colors='white',linewidths=1.35,zorder=3))
    for typ, (_, c) in TYPES.items():
        d = display.loc[display.intervention_type.eq(typ)]
        if len(d):
            ax.add_collection(LineCollection([list(g.coords) for g in d.geometry],
                                            colors=c,linewidths=.85,zorder=4,capstyle='round'))
    outline(ax, grid, muni)
    frame(ax,bounds,decorate)


def hex_map(ax, grid, col, limits, muni, bounds, decorate):
    grid.plot(ax=ax, color=colors(grid,col,limits),edgecolor='white',linewidth=.15,zorder=2)
    outline(ax,grid,muni)
    frame(ax,bounds,decorate)


def fmt(v):
    return f'{v:.2g}'


def change_handles(limits):
    a,b = map(fmt,limits)
    labels = [fr'$x<-{b}$', fr'$-{b}\leq x<-{a}$', fr'$-{a}\leq x<0$', '$0$',
              fr'$0<x\leq {a}$', fr'${a}<x\leq {b}$', fr'$x>{b}$']
    return [Patch(facecolor=c,edgecolor='#a8a8a8',linewidth=.35,label=l)
            for c,l in zip(CHANGE_COLORS,labels)] + [Patch(facecolor=NO_RESIDENTS,edgecolor='#a8a8a8',linewidth=.35,label='No residents')]


def save(a, fig, stem):
    for ext in a.formats:
        fig.savefig(a.output/f'{stem}.{ext}', dpi=600, facecolor='white')
    plt.close(fig)
    print(f'Saved {stem}', flush=True)


def overview(a, maps, records, bounds, muni, limits):
    x0,y0,x1,y1 = bounds
    ratio=(y1-y0)/(x1-x0)
    # Full IEEE text width, with a height cap for a full-page figure.
    height=min(9.25, max(5.7, 5*(TEXT_WIDTH*.465*ratio+.22)+1.2))
    fig, axs = plt.subplots(5,2,figsize=(TEXT_WIDTH,height))
    fig.subplots_adjust(left=.025,right=.975,top=1-.48/height,bottom=1.16/height,hspace=.22,wspace=.05)
    fig.text(.26,1-.08/height,'Road-space allocation',ha='center',va='top',fontsize=9)
    fig.text(.74,1-.08/height,'Reduction in insufficiency',ha='center',va='top',fontsize=9)
    for i, ((grid, streets, lines),r) in enumerate(zip(maps,records)):
        network_map(axs[i,0],grid,streets,lines,muni,bounds,i==0)
        hex_map(axs[i,1],grid,'total_improvement_pp',limits,muni,bounds,False)
        axs[i,0].set_title(f'A{i+1}: {r["budget_km"]:.1f} km',loc='left',pad=1)
        axs[i,1].set_title(f'A{i+1}: {r["gain_pp"]:+.3f} pp',loc='left',pad=1)
    handles=[Line2D([0],[0],color=c,lw=1.8,label=l) for l,c in TYPES.values()]
    if muni is not None:
        handles.append(Line2D([0],[0],color='#8b9196',lw=.7,ls=':',label='Municipality boundary'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.65/height),
               ncol=2 if muni is None else 3, frameon=False, handlelength=1.6,columnspacing=1.1)
    fig.legend(handles=change_handles(limits),loc='lower center',bbox_to_anchor=(.5,.035/height),
               title='Contribution to fitness gain per hexagon [pp]',ncol=4,frameon=False,
               handlelength=1.3,columnspacing=1.15,handletextpad=.45)
    save(a,fig,'F4_portfolio')


def modal(a, grid, record, bounds, muni, limits, kind):
    x0,y0,x1,y1=bounds
    height=max(2.35,(TEXT_WIDTH*.31)*(y1-y0)/(x1-x0)+.95)
    fig, axs=plt.subplots(1,3,figsize=(TEXT_WIDTH,height))
    fig.subplots_adjust(left=.02,right=.98,top=1-.22/height,bottom=.78/height,wspace=.035)
    for j,(m,label) in enumerate(MODES.items()):
        col=f'{m}_improvement_pp' if kind=='weighted' else f'{m}_jobs_change'
        hex_map(axs[j],grid,col,limits,muni,bounds,j==0)
        if kind=='weighted':
            title=f'{label} ({grid[col].sum():+.3f} pp)'
        else:
            title=label
        axs[j].set_title(title,pad=2)
    label = ('Contribution to fitness gain per hexagon [pp]' if kind=='weighted'
             else 'Change in jobs accessible within 20 min [jobs]')
    fig.legend(handles=change_handles(limits),loc='lower center',bbox_to_anchor=(.5,.02/height),
               title=label,ncol=4,frameon=False,handlelength=1.3,columnspacing=1.15,handletextpad=.45)
    save(a,fig,f'F4_A{record["alternative"]}_{kind}')


def main():
    a=args()
    a.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
        'mathtext.fontset':'stix','text.usetex':a.usetex,'font.size':8,'axes.titlesize':9,
        'axes.labelsize':9,'legend.fontsize':8,'legend.title_fontsize':8,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
    maps, records, state=load(a)
    bounds=shared_extent(maps)
    muni=boundary(maps[0][0],a.municipalities)
    cols=[f'{m}_improvement_pp' for m in MODES]
    total=breaks(maps,['total_improvement_pp'])
    weighted=breaks(maps,cols)
    jobs=breaks(maps,[f'{m}_jobs_change' for m in MODES])
    settings=dict(seed=int(state['seed']),strategy=STRATEGY,portfolio_cap=.85,portfolio_size=5,
        crs='EPSG:2056',extent=list(bounds),break_rule='median and 90th percentile of pooled nonzero inhabited-cell absolute changes, rounded to 2 significant digits; symmetric open outer bins',
        total_breaks_pp=list(total),modal_breaks_pp=list(weighted),job_breaks=list(jobs),
        zero_tolerance=TOL,reference=str(a.reference),reference_sha256=sha(a.reference),
        origins_sha256=sha(a.origins),baseline=str(a.baseline),verification=str(a.verification),
        portfolio_csv_sha256=sha(a.members),display='Physical MATSim endpoint chords; directional interventions collapsed for display only; all budget records retained in statistics.')
    (a.output/'F4_map_settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    overview(a,maps,records,bounds,muni,total)
    for (grid,_,_),record in zip(maps,records):
        # Preserve numeric values, including both effective accessibility and attachment flags.
        pd.DataFrame(grid.drop(columns='geometry')).to_csv(a.output/f'F4_A{record["alternative"]}_hexagons.csv.gz',index=False,compression='gzip')
        modal(a,grid,record,bounds,muni,weighted,'weighted')
        modal(a,grid,record,bounds,muni,jobs,'jobs')


if __name__=='__main__':
    main()
