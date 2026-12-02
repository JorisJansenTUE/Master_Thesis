#!/usr/bin/env python3
"""Meeting figures from the saved MATSim Trial08 baseline (no new routing).

Run on HPC or locally with --baseline, --origins and --reference overrides.
Requires numpy, pandas, matplotlib, geopandas. Outputs PNG and SVG.
Thesis equations (11)-(14): accessibility itself is unweighted; the threshold
is half the resident-weighted baseline car mean; local FGT2 insufficiency is
squared relative shortfall; the aggregate objective weights residents equally
and assigns each of the three modes equal importance.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

BASE = Path.home() / 'locarno_ETH_Model'
MODES = {'car': 'Car', 'bike': 'Bicycle', 'pt': 'Public transport'}
COL = 'jobs_20min'
VERSION = 'trial08_statpop_multimodal_park0_low_v1'
RED, BLUE, GREY = '#b54343', '#276b9a', '#b9bec5'
FMT = FuncFormatter(lambda x, _: f'{x:,.0f}')
SIGNED = FuncFormatter(lambda x, _: f'{x:+,.0f}' if abs(x) > 1e-8 else '0')


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, default=BASE/'training_dataset_v4/baseline_00000')
    p.add_argument('--origins', type=Path, default=BASE/'spatial_baseline/origins.gpkg')
    p.add_argument('--reference', type=Path, default=BASE/'GA_Optimization/references/sufficiency_reference_20min_park0_low_statpop.json')
    p.add_argument('--output', type=Path, default=BASE/'baseline_accessibility_maps')
    p.add_argument('--municipalities', type=Path, help='Optional local municipality boundary file; any declared CRS')
    p.add_argument('--network', type=Path, help='Optional alternative MATSim network for road context (LV95)')
    p.add_argument('--no-network', action='store_true', help='Do not draw road context')
    p.add_argument('--inhabited-only', action='store_true', help='Additionally mask uninhabited cells in maps only (distribution still uses all cells)')
    return p.parse_args()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(a):
    folder = a.baseline/'accessibility_trial08'
    csv = folder/'accessibility_by_hexagon.csv.gz'
    ref = json.loads(a.reference.read_text())
    fitness = json.loads((folder/'fitness.json').read_text())
    if (fitness.get('scenario') != 'baseline_00000' or fitness.get('fitness_version') != VERSION
            or fitness.get('hexagon_sha256') != sha(csv)
            or fitness.get('reference_sha256') != sha(a.reference)):
        raise ValueError('Baseline Trial08 cache/reference provenance mismatch')
    if (ref.get('weighting') != 'statpop_residents' or ref.get('car_parking_penalty_s') != 0
            or ref.get('low_fraction') != .5):
        raise ValueError('Expected production Trial08 resident-weighted, zero-parking reference')
    mean_car = float(ref['mean_car_jobs'][COL])
    threshold = mean_car * float(ref['low_fraction'])
    if not np.isfinite(threshold) or threshold <= 0 or not np.isclose(threshold, fitness['threshold_jobs'], rtol=0, atol=1e-6):
        raise ValueError('Invalid or mismatched sufficiency threshold')

    raw = pd.read_csv(csv, dtype={'hex_id': str, 'mode': str})
    if raw.duplicated(['mode', 'hex_id']).any() or set(raw['mode']) != set(MODES):
        raise ValueError('Expected one row per mode and hexagon')
    flags = raw['attached'].astype(str).str.lower().map({'true': True, 'false': False})
    if flags.isna().any():
        raise ValueError('Invalid attachment flags')
    raw['attached'] = flags
    raw[COL] = pd.to_numeric(raw[COL], errors='raise')
    raw['population'] = pd.to_numeric(raw['population'], errors='raise')
    if (not np.isfinite(raw['population']).all() or (raw['population'] < 0).any()
            or not np.isfinite(raw.loc[flags, COL]).all() or (raw.loc[flags, COL] < 0).any()
            or raw.loc[~flags, COL].notna().any()):
        raise ValueError('Unexpected accessibility or population values')

    if not a.origins.is_file():
        raise FileNotFoundError(f'{a.origins} not found. Supply the original clipped origins.gpkg via --origins.')
    grid = gpd.read_file(a.origins, layer='origins').to_crs('EPSG:2056')
    grid['hex_id'] = grid['hex_id'].astype(str)
    if grid['hex_id'].duplicated().any() or grid.geometry.isna().any() or grid.geometry.is_empty.any():
        raise ValueError('Invalid origin polygons')
    grid = grid[['hex_id', 'geometry']].copy()
    summary = []
    for mode in MODES:
        rows = raw.loc[raw['mode'].eq(mode), ['hex_id', 'population', 'attached', COL]].copy()
        if set(rows['hex_id']) != set(grid['hex_id']):
            raise ValueError(f'{mode}: result and polygon IDs do not match')
        rows = rows.set_index('hex_id').loc[grid['hex_id']].reset_index()
        pop = rows['population'].to_numpy(float)
        attached = rows['attached'].to_numpy(bool)
        # Production Trial08: unattached origins have zero effective jobs for residents.
        jobs = rows[COL].fillna(0.).to_numpy(float)
        if mode == 'car':
            grid['population'] = pop
            if pop.sum() <= 0 or not np.isclose(np.average(jobs, weights=pop), mean_car, rtol=1e-10):
                raise ValueError('Baseline weighted mean does not match the saved reference')
        elif not np.array_equal(grid['population'].to_numpy(), pop):
            raise ValueError('Different population universe across modes')
        grid[f'{mode}_attached'] = attached
        grid[f'{mode}_jobs'] = jobs
        grid[f'{mode}_gap_jobs'] = jobs - threshold
        grid[f'{mode}_shortfall'] = np.maximum(0., 1.-jobs/threshold)**2
        # Eq. (13): local FGT2 insufficiency; Eq. (14): contribution to J.
        # Preserve the existing modal-normalised column for QGIS compatibility.
        grid[f'{mode}_afi_contribution'] = pop * grid[f'{mode}_shortfall'] / pop.sum()
        grid[f'{mode}_objective_contribution'] = grid[f'{mode}_afi_contribution'] / len(MODES)
        sufficient = jobs >= threshold
        summary.append(dict(mode=mode, threshold_jobs=threshold, n_hexagons=len(jobs),
                            n_unattached=int((~attached).sum()), n_sufficient=int(sufficient.sum()),
                            n_insufficient=int((~sufficient).sum()), population_total=pop.sum(),
                            population_insufficient=pop[~sufficient].sum(),
                            pct_population_sufficient=100*pop[sufficient].sum()/pop.sum(),
                            population_weighted_mean_jobs=np.average(jobs, weights=pop),
                            max_jobs=jobs.max(), max_surplus_jobs=max(0., (jobs-threshold).max()),
                            mode_score=1-np.average(grid[f'{mode}_shortfall'], weights=pop),
                            modal_insufficiency=float(grid[f'{mode}_afi_contribution'].sum()),
                            objective_contribution=float(grid[f'{mode}_objective_contribution'].sum())))
    summary = pd.DataFrame(summary)
    expected = {c['mode']: c['mode_score'] for c in fitness['components']}
    if any(not np.isclose(r.mode_score, expected[r.mode], rtol=0, atol=1e-10) for r in summary.itertuples()):
        raise ValueError('Map values do not reproduce the saved production modal fitness')
    grid['objective_contribution'] = sum(grid[f'{m}_objective_contribution'] for m in MODES)
    objective = float(grid['objective_contribution'].sum())
    if not np.isclose(objective, 1.-float(fitness['fitness']), rtol=0, atol=1e-10):
        raise ValueError('Equation (14) contributions do not reproduce 1 - saved fitness')
    summary['overall_objective'] = objective
    summary['overall_fitness'] = 1.-objective
    return grid, summary, mean_car, threshold


def road_lines(path):
    if not path.is_file():
        print(f'No network context: {path} (continuing without roads)')
        return []
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as f:
        root = ET.parse(f).getroot()
    nodes = {n.get('id'): (float(n.get('x')), float(n.get('y'))) for n in root.findall('.//node')}
    segments, seen = [], set()
    for link in root.findall('.//link'):
        lid = link.get('id', '')
        a, b = link.get('from'), link.get('to')
        if lid.startswith('pt_') or lid.endswith('_spec') or a not in nodes or b not in nodes or a == b:
            continue
        key = tuple(sorted((a, b)))
        if key not in seen:
            seen.add(key)
            segments.append([nodes[a], nodes[b]])
    return segments


def save(fig, output, stem):
    for ext in ('png', 'svg'):
        path = output/f'{stem}.{ext}'
        fig.savefig(path, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=.18)
    plt.close(fig)
    print(f'Saved {stem}.png / .svg')


def map_axis(ax, grid, mode, kind, norm, cmap, roads, municipalities, inhabited_only):
    col = {'accessibility': f'{mode}_jobs',
           'sufficiency': f'{mode}_gap_jobs',
           'weighted_insufficiency': f'{mode}_objective_pp'}[kind]
    # The objective is defined for populated origins. Grey = outside O.
    inhabited_only = inhabited_only or kind == 'weighted_insufficiency'
    visible = grid if not inhabited_only else grid.loc[grid['population'] > 0]
    if inhabited_only:
        grid.plot(ax=ax, color='#f3f3f3', edgecolor='#dddddd', linewidth=.20)
    # Absolute maps separate unavailable origin results from a genuine zero count.
    attached = visible[f'{mode}_attached']
    colored = visible.loc[attached] if kind == 'accessibility' else visible
    if not colored.empty:
        colored.plot(ax=ax, column=col, cmap=cmap, norm=norm, linewidth=.22, edgecolor='#ffffff')
    detached = visible.loc[~attached]
    if not detached.empty:
        detached.plot(ax=ax, facecolor=GREY if kind == 'accessibility' else 'none',
                      edgecolor='#747b83', linewidth=.20, hatch='///')
    if roads:
        ax.add_collection(LineCollection(roads, colors='#2f3a43', linewidths=.27, alpha=.22, zorder=3))
    if municipalities is not None:
        municipalities.boundary.plot(ax=ax, color='#303940', linestyle=':', linewidth=.7, zorder=4)
    x0,y0,x1,y1 = grid.total_bounds
    dx,dy = x1-x0,y1-y0
    ax.set_xlim(x0-.025*dx, x1+.025*dx)
    ax.set_ylim(y0-.035*dy, y1+.035*dy)
    ax.set_aspect('equal')
    ax.set_axis_off()
    # LV95 metre-based scale, same on each map.
    length = 2000 if dx >= 8000 else 1000 if dx >= 4000 else 500
    sx, sy = x0+.025*dx, y0-.020*dy
    ax.plot([sx,sx+length],[sy,sy], color='#263238', lw=2, solid_capstyle='butt', zorder=6)
    ax.text(sx+length/2, sy+.012*dy, f'{length/1000:g} km', ha='center', va='bottom', fontsize=8)
    ax.set_title(MODES[mode], fontsize=14, fontweight='semibold', pad=8)


def maps(a, grid, summary, threshold, roads, municipalities):
    max_jobs = max(float(grid[f'{m}_jobs'].max()) for m in MODES)
    max_surplus = max(1., threshold, max_jobs-threshold)
    # Percentage points of the dimensionless overall objective, not percent
    # of the total observed insufficiency. Summed across all cells and modes
    # these values equal 100 * J_AccSuff (and 100 * (1 - fitness)).
    for m in MODES:
        grid[f'{m}_objective_pp'] = 100. * grid[f'{m}_objective_contribution']
    max_contribution = max(float(grid[f'{m}_objective_pp'].max()) for m in MODES)
    settings = {
        'accessibility': (Normalize(0, max(1., max_jobs)), 'viridis',
                          'Jobs reachable within 20 minutes', FMT,
                          'No network attachment for this mode'),
        'sufficiency': (TwoSlopeNorm(vmin=-threshold, vcenter=0, vmax=max_surplus), 'RdBu',
                        'Accessible jobs minus sufficiency threshold', SIGNED,
                        'No network attachment (treated as zero jobs)'),
        'weighted_insufficiency': (Normalize(0, max_contribution if max_contribution > 0 else 1.), 'Reds',
                                   'Contribution to overall insufficiency (percentage points)',
                                   FuncFormatter(lambda x, _: f'{x:.3f}'.rstrip('0').rstrip('.') if x else '0'),
                                   'No network attachment (zero effective jobs)')}

    for kind, (norm, cmap, label, formatter, hatch_label) in settings.items():
        title = {'accessibility': 'Baseline job accessibility',
                 'sufficiency': 'Baseline accessibility deficit and surplus',
                 'weighted_insufficiency': 'Population-weighted accessibility insufficiency'}[kind]
        handles = [Patch(facecolor=GREY if kind == 'accessibility' else ('none' if kind == 'weighted_insufficiency' else matplotlib.colormaps[cmap](0.)),
                         edgecolor='#747b83', hatch='///', label=hatch_label)]
        if a.inhabited_only or kind == 'weighted_insufficiency':
            handles.append(Patch(facecolor='#f3f3f3', edgecolor='#dddddd', label='No residents (masked)'))
        if kind == 'sufficiency':
            handles += [Patch(facecolor=matplotlib.colormaps[cmap](.15), label='Below threshold'),
                        Patch(facecolor=matplotlib.colormaps[cmap](.85), label='Above threshold')]
        if municipalities is not None:
            handles.append(Line2D([0],[0], color='#303940', linestyle=':', label='Municipality boundary'))
        for modes in [(m,) for m in MODES] + [tuple(MODES)]:
            combined = len(modes) > 1
            fig, axes = plt.subplots(1,len(modes), figsize=(15.2,6.6) if combined else (8.5,7.0), squeeze=False)
            axes = axes.ravel()
            fig.subplots_adjust(left=.035,right=.965,top=.81,bottom=.27 if kind == 'weighted_insufficiency' else .22,wspace=.07)
            fig.suptitle(title, y=.96, fontsize=18, fontweight='bold')
            fig.text(.5,.905, f'Locarno study area  |  20-minute cutoff  |  Threshold: {threshold:,.0f} jobs', ha='center', fontsize=11, color='#475569')
            for ax, mode in zip(axes,modes):
                map_axis(ax,grid,mode,kind,norm,cmap,roads,municipalities,a.inhabited_only)
                if kind == 'sufficiency':
                    pct = summary.set_index('mode').loc[mode,'pct_population_sufficient']
                    ax.text(.5,-.025,f'{pct:.1f}% of residents meet the threshold',transform=ax.transAxes, ha='center',va='top',fontsize=10)
                elif kind == 'weighted_insufficiency':
                    row = summary.set_index('mode').loc[mode]
                    ax.text(.5,-.025,
                            f'Mode contribution: {100*row.objective_contribution:.2f} pp to J\n'
                            f'{100-row.pct_population_sufficient:.1f}% of residents below threshold',
                            transform=ax.transAxes, ha='center',va='top',fontsize=10)
            cax = fig.add_axes([.19,.115,.62,.028])
            cb = fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',format=formatter)
            if kind == 'sufficiency':
                cb.set_ticks([-threshold,-threshold/2,0,max_surplus/2,max_surplus])
                cb.set_label(label+' (0 = threshold)',fontsize=10)
            else:
                cb.set_label(label,fontsize=10)
            cb.outline.set_visible(False)
            fig.legend(handles=handles, loc='lower center',bbox_to_anchor=(.5,.018), ncol=2 if len(handles)>2 else len(handles),frameon=False,fontsize=9)
            save(fig,a.output,f'baseline_{kind}_{"all_modes" if combined else modes[0]}')


def distributions(a, grid, mean_car, threshold):
    jobs = grid['car_jobs'].to_numpy(float)
    attached = grid['car_attached'].to_numpy(bool)
    order = np.argsort(jobs,kind='stable')
    values = jobs[order]
    attached_sorted = attached[order]
    colors = np.where(values >= threshold,BLUE,RED)
    below = int((jobs < threshold).sum())
    n = len(jobs)
    n_detached = int((~attached).sum())
    fig,ax = plt.subplots(figsize=(11,5.5),layout='constrained')
    ax.bar(np.arange(1,n+1),values,width=1.,color=colors,linewidth=0)
    ax.scatter(np.arange(1,n+1)[~attached_sorted],np.zeros(n_detached),marker='|',color='#6b7280',s=55,clip_on=False,zorder=4)
    ax.axhline(threshold,color='#202a34',lw=1.6,ls='--',label=f'Sufficiency threshold ({threshold:,.0f} jobs)')
    ax.axhline(mean_car,color='#75818c',lw=1.2,ls=':',label=f'Resident-weighted baseline car mean ({mean_car:,.0f})')
    ax.set(xlim=(0,n+1),ylim=(0,max(jobs.max(),mean_car)*1.12),xlabel='Hexagons ordered by accessible jobs',ylabel='Jobs reachable within 20 minutes')
    ax.set_title('Baseline car accessibility by hexagon',loc='left',fontweight='bold',fontsize=17)
    ax.text(.01,.97,f'{below:,} of {n:,} hexagons below threshold ({100*below/n:.1f}%)',transform=ax.transAxes,va='top',fontsize=10)
    ax.yaxis.set_major_formatter(FMT)
    ax.legend(handles=[Patch(color=RED,label='Below threshold'),Patch(color=BLUE,label='At or above threshold'),Line2D([],[],marker='|',ls='',color='#6b7280',label=f'Unattached, counted as zero ({n_detached})'),*ax.get_legend_handles_labels()[0]],loc='upper left',bbox_to_anchor=(.0,.90),frameon=False,fontsize=9)
    ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True); ax.spines[['right','top']].set_visible(False)
    save(fig,a.output,'baseline_car_ranked_hexagons')

    # Split the bin boundaries at the exact threshold so no bin straddles it.
    upper = max(float(jobs.max()),mean_car,threshold+1)
    edges = np.unique(np.r_[np.linspace(0,upper,25),threshold])
    counts,_ = np.histogram(jobs[attached],bins=edges)
    detached_counts,_ = np.histogram(jobs[~attached],bins=edges)
    fig,ax = plt.subplots(figsize=(10,5.3),layout='constrained')
    ax.bar(edges[:-1],counts,width=np.diff(edges),align='edge',color=np.where(edges[:-1] < threshold,RED,BLUE),edgecolor='white',linewidth=.5)
    ax.bar(edges[:-1],detached_counts,bottom=counts,width=np.diff(edges),align='edge',color=GREY,edgecolor='white',linewidth=.5)
    ax.axvline(threshold,color='#202a34',lw=1.6,ls='--',label=f'Threshold: {threshold:,.0f} jobs')
    ax.axvline(mean_car,color='#75818c',lw=1.2,ls=':',label=f'Resident-weighted mean: {mean_car:,.0f}')
    ax.set(xlim=(0,upper*1.02),xlabel='Jobs reachable within 20 minutes',ylabel='Number of hexagons')
    ax.xaxis.set_major_formatter(FMT)
    ax.set_title('Distribution of baseline car accessibility',loc='left',fontweight='bold',fontsize=17)
    ax.legend(handles=[Patch(color=RED,label='Below threshold (attached)'),Patch(color=BLUE,label='At or above threshold'),Patch(color=GREY,label='Unattached (zero effective jobs)'),*ax.get_legend_handles_labels()[0]],frameon=False,fontsize=9)
    ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True); ax.spines[['right','top']].set_visible(False)
    save(fig,a.output,'baseline_car_distribution')


def weighted_distributions(a, grid, mean_car, threshold):
    """Distribute accessibility across residents, not across land area."""
    inhabited = grid.loc[grid['population'] > 0].copy()
    jobs = inhabited['car_jobs'].to_numpy(float)
    pop = inhabited['population'].to_numpy(float)
    attached = inhabited['car_attached'].to_numpy(bool)
    total = pop.sum()
    below = pop[jobs < threshold].sum()
    detached = pop[~attached].sum()
    order = np.argsort(jobs, kind='stable')
    values = jobs[order]
    widths = 100. * pop[order] / total
    right = np.cumsum(widths)
    left = np.r_[0., right[:-1]]
    fig,ax = plt.subplots(figsize=(11,5.5),layout='constrained')
    ax.bar(left, values, width=widths, align='edge',
           color=np.where(values >= threshold,BLUE,RED), linewidth=0)
    ax.axhline(threshold,color='#202a34',lw=1.6,ls='--',label=f'Sufficiency threshold ({threshold:,.0f} jobs)')
    ax.axhline(mean_car,color='#75818c',lw=1.2,ls=':',label=f'Resident-weighted baseline car mean ({mean_car:,.0f})')
    ax.set(xlim=(0,100),ylim=(0,max(jobs.max(),mean_car)*1.12),
           xlabel='Cumulative share of residents, ordered by car accessibility (%)',
           ylabel='Jobs reachable within 20 minutes')
    ax.set_title('Baseline car accessibility across residents',loc='left',fontweight='bold',fontsize=17)
    ax.text(.01,.97,f'{below:,.0f} residents below threshold ({100*below/total:.1f}%)',transform=ax.transAxes,va='top',fontsize=10)
    # Mark zero-access residents on the baseline, including unattached origins.
    ax.text(.99,.025,f'Unattached: {100*detached/total:.1f}% of residents (zero effective jobs)',
            transform=ax.transAxes,ha='right',va='bottom',fontsize=9,color='#475569')
    ax.yaxis.set_major_formatter(FMT)
    ax.legend(handles=[Patch(color=RED,label='Below threshold'),Patch(color=BLUE,label='At or above threshold'),*ax.get_legend_handles_labels()[0]],loc='upper left',bbox_to_anchor=(0,.90),frameon=False,fontsize=9)
    ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True); ax.spines[['right','top']].set_visible(False)
    save(fig,a.output,'baseline_car_ranked_population_weighted')

    # Use equal-width bins and stack below/above-threshold residents separately
    # when the threshold falls inside a bin. All unattached residents are at zero.
    upper = max(float(jobs.max()),mean_car,threshold+1)
    edges = np.linspace(0,upper,25)
    groups = [(attached & (jobs < threshold),RED,'Below threshold (attached)'),
              (attached & (jobs >= threshold),BLUE,'At or above threshold'),
              (~attached,GREY,'Unattached (zero effective jobs)')]
    fig,ax = plt.subplots(figsize=(10,5.3),layout='constrained')
    bottom = np.zeros(len(edges)-1)
    for mask,color,label in groups:
        counts,_ = np.histogram(jobs[mask],bins=edges,weights=pop[mask])
        ax.bar(edges[:-1],counts,bottom=bottom,width=np.diff(edges),align='edge',
               color=color,edgecolor='white',linewidth=.5,label=label)
        bottom += counts
    if not np.isclose(bottom.sum(),total):
        raise ValueError('Population histogram does not include all residents')
    ax.axvline(threshold,color='#202a34',lw=1.6,ls='--',label=f'Threshold: {threshold:,.0f} jobs')
    ax.axvline(mean_car,color='#75818c',lw=1.2,ls=':',label=f'Resident-weighted mean: {mean_car:,.0f}')
    ax.set(xlim=(0,upper*1.02),xlabel='Jobs reachable within 20 minutes',ylabel='Number of residents')
    ax.xaxis.set_major_formatter(FMT); ax.yaxis.set_major_formatter(FMT)
    ax.set_title('Population-weighted distribution of baseline car accessibility',loc='left',fontweight='bold',fontsize=15)
    ax.legend(frameon=False,fontsize=9)
    ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True); ax.spines[['right','top']].set_visible(False)
    save(fig,a.output,'baseline_car_distribution_population_weighted')


def main():
    a = args()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':'#263238','svg.fonttype':'none','hatch.linewidth':.45})
    grid,summary,mean_car,threshold = load(a)
    roads = [] if a.no_network else road_lines(a.network or a.baseline/'network.xml.gz')
    municipalities = None
    if a.municipalities:
        municipalities = gpd.read_file(a.municipalities).to_crs(grid.crs)
        municipalities = gpd.clip(municipalities, grid.geometry.union_all() if hasattr(grid.geometry,'union_all') else grid.geometry.unary_union)
        if municipalities.empty:
            municipalities = None
    a.output.mkdir(parents=True,exist_ok=True)
    maps(a,grid,summary,threshold,roads,municipalities)
    distributions(a,grid,mean_car,threshold)
    weighted_distributions(a,grid,mean_car,threshold)
    summary.to_csv(a.output/'baseline_summary.csv',index=False)
    # Optional QGIS use: exact original clipped hexagons and joined map values.
    grid.to_file(a.output/'baseline_accessibility.gpkg',layer='baseline_accessibility',driver='GPKG',index=False)
    print(f'\nResident-weighted baseline car mean: {mean_car:,.2f} jobs')
    print(f'Sufficiency threshold: {threshold:,.2f} jobs')
    print(f'Overall insufficiency (Eq. 14): {summary.overall_objective.iloc[0]:.10f}')
    print(f'Overall fitness (1 - J): {summary.overall_fitness.iloc[0]:.10f}')
    print(summary[['mode','n_hexagons','n_unattached','pct_population_sufficient','mode_score']].to_string(index=False))
    print(f'\nOutput: {a.output.resolve()}')


if __name__ == '__main__':
    main()
