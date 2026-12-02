#!/usr/bin/env python3
"""Presentation maps for the best MATSim-scored 50 km Trial08 GA candidate.

Uses existing saved accessibility caches and original physical street IDs.
No simulation, routing, GNN inference, or modification of GA outputs.
Requires numpy, pandas, matplotlib, geopandas and shapely.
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
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from shapely.geometry import LineString

BASE = Path.home() / 'locarno_ETH_Model'
VERSION = 'trial08_statpop_multimodal_park0_low_v1'
MODES = {'car': 'Car', 'bike': 'Bicycle', 'pt': 'Public transport'}
COL = 'jobs_20min'
GA_NAMES = ('ga_trial08_20min_park0_50km_seed42_explore',
            'ga_trial08_20min_park0_50km_seed123_test')
TYPES = {
    'protected_bike_lane': ('Protected bicycle lane', '#007f70'),
    'bicycle_street': ('Bicycle street', '#2664ae'),
    'dedicated_bus_lane': ('Dedicated bus lane', '#b52d82'),
    'destination_only': ('Destination-only street', '#d67a16'),
}
INK, MUTED = '#20303e', '#536575'
EMPTY = '#e9edf0'
CHANGE_CMAP = LinearSegmentedColormap.from_list('justice_change',
    ['#9e3029', '#de806c', '#fbfaf6', '#76b7a3', '#006b54'], N=257)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ga-runs', nargs='+', type=Path,
                   default=[BASE/'GA_Optimization'/name for name in GA_NAMES],
                   help='MATSim GA run directories, each with optimization_state.json')
    p.add_argument('--baseline', type=Path, default=BASE/'training_dataset_v4/baseline_00000')
    p.add_argument('--reference', type=Path, default=BASE/'GA_Optimization/references/sufficiency_reference_20min_park0_low_statpop.json')
    p.add_argument('--origins', type=Path, default=BASE/'spatial_baseline/origins.gpkg')
    p.add_argument('--output', type=Path, default=BASE/'best_ga_solution_maps')
    p.add_argument('--municipalities', type=Path, help='Optional municipality polygon layer with CRS')
    p.add_argument('--unweighted', action='store_true', help='Also plot the local squared insufficiency change (Eq. 13)')
    p.add_argument('--exclude-warm-start', action='store_true', help='Select only candidates simulated within the specified GA runs')
    return p.parse_args()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def choose_winner(a):
    """Use full archives, not just the final generation or best.json snapshot."""
    candidates = []
    for run in a.ga_runs:
        state = read_json(run/'optimization_state.json')
        if state.get('fitness_version') != VERSION or float(state['budget_m']) != 50000:
            raise ValueError(f'Not a production Trial08 50 km GA: {run}')
        if state.get('evaluation_backend', 'matsim') != 'matsim' or state.get('fitness_source', 'matsim') != 'matsim':
            raise ValueError(f'Not a MATSim GA: {run}')
        if state.get('reference_sha256') != sha(a.reference):
            raise ValueError(f'Different sufficiency reference: {run}')
        valid = []
        for key, entry in state['archive'].items():
            f = entry.get('fitness')
            if f is None or not np.isfinite(float(f)) or not 0 <= float(f) <= 1:
                continue
            if entry.get('fitness_source', 'matsim') != 'matsim':
                raise ValueError(f'Non-MATSim fitness in archive: {run}/{key}')
            historical = entry.get('source') == 'historical'
            if historical:
                if a.exclude_warm_start:
                    continue
                if not entry.get('historical_path'):
                    raise ValueError(f'Missing historical source path for {key}')
                source = Path(entry['historical_path'])
            else:
                if not entry.get('scenario'):
                    raise ValueError(f'Missing scenario for {key}')
                source = run/entry['scenario']
            valid.append((float(f), key, source, run, historical))
        if not valid:
            raise ValueError(f'No eligible verified evaluations in {run}')
        winner = max(valid, key=lambda x: (x[0], x[1]))
        print(f'{run.name}: {len(valid):,} scored entries; best={winner[0]:.10f} ({winner[2].name})')
        candidates.extend(valid)
    # Match the production controller's deterministic fitness/hash tie-break.
    result = max(candidates, key=lambda x: (x[0], x[1]))
    return result


def load_cache(path, reference, threshold):
    status = read_json(path/'run_status.json')
    if status.get('state', status.get('status')) not in ('complete','completed'):
        raise ValueError(f'MATSim did not complete: {path}')
    folder = path/'accessibility_trial08'
    datafile = folder/'accessibility_by_hexagon.csv.gz'
    score = read_json(folder/'fitness.json')
    if (score.get('fitness_version') != VERSION or score.get('scenario') != path.name
            or score.get('reference_sha256') != sha(reference)
            or score.get('hexagon_sha256') != sha(datafile)
            or not np.isclose(float(score['threshold_jobs']), threshold, rtol=0, atol=1e-6)
            or not score.get('feasible') or score.get('provisional')):
        raise ValueError(f'Invalid or incompatible Trial08 cache: {path}')
    maskfile = reference.with_name(reference.stem+'_attachments.json')
    if score.get('baseline_attachment_sha256') != sha(maskfile):
        raise ValueError(f'Attachment reference mismatch: {path}')
    for name, digest in score['provenance']['scenario_sha256'].items():
        if sha(path/name) != digest:
            raise ValueError(f'Changed scenario input: {path/name}')
    raw = pd.read_csv(datafile, dtype={'hex_id': str, 'mode': str})
    if raw.duplicated(['mode','hex_id']).any() or set(raw['mode']) != set(MODES):
        raise ValueError(f'Invalid modal origin rows: {path}')
    raw['attached'] = raw['attached'].astype(str).str.lower().map({'true': True, 'false': False})
    if raw['attached'].isna().any():
        raise ValueError('Invalid attachment flags')
    raw['population'] = pd.to_numeric(raw['population'], errors='raise')
    raw[COL] = pd.to_numeric(raw[COL], errors='raise')
    attached = raw['attached'].astype(bool)
    if (not np.isfinite(raw['population']).all() or (raw['population'] < 0).any()
            or not np.isfinite(raw.loc[attached,COL]).all()
            or (raw.loc[attached,COL] < 0).any() or raw.loc[~attached,COL].notna().any()):
        raise ValueError(f'Invalid population or accessibility values: {path}')
    raw['effective_jobs'] = raw[COL].fillna(0.)
    return raw, score


def accessibility_changes(a, source, expected):
    ref = read_json(a.reference)
    if ref.get('weighting') != 'statpop_residents' or ref.get('car_parking_penalty_s') != 0 or ref.get('low_fraction') != .5:
        raise ValueError('Expected production resident-weighted, zero-parking reference')
    threshold = .5*float(ref['mean_car_jobs'][COL])
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Invalid threshold')
    b, bf = load_cache(a.baseline, a.reference, threshold)
    s, sf = load_cache(source, a.reference, threshold)
    if not np.isclose(sf['fitness'], expected, rtol=0, atol=1e-10):
        raise ValueError('Winning archived fitness differs from saved verified fitness')
    for k in ('settings','spatial_sha256'):
        if bf['provenance'][k] != sf['provenance'][k]:
            raise ValueError(f'Baseline and scenario differ in {k}')
    original_hashes = read_json(
        a.baseline/'scenario.json'
    )['baseline_hashes']

    completed_hashes = {
        'network': sha(a.baseline/'network.xml.gz'),
        'schedule': sha(a.baseline/'transit_schedule.xml.gz'),
    }

    candidate_hashes = read_json(
        source/'scenario.json'
    )['baseline_hashes']

    if candidate_hashes not in (original_hashes, completed_hashes):
        raise ValueError('Scenario and baseline network provenance mismatch')
    grid = gpd.read_file(a.origins, layer='origins').to_crs('EPSG:2056')[['hex_id','geometry']].copy()
    grid['hex_id'] = grid['hex_id'].astype(str)
    if grid['hex_id'].duplicated().any() or grid.geometry.isna().any() or grid.geometry.is_empty.any():
        raise ValueError('Invalid hexagon polygons')
    stats = []
    for m in MODES:
        rows = []
        for raw in (b,s):
            r = raw.loc[raw['mode'].eq(m)].set_index('hex_id')
            if set(r.index) != set(grid['hex_id']):
                raise ValueError(f'Origin IDs differ for {m}')
            rows.append(r.loc[grid['hex_id']])
        r0,r1 = rows
        pop = r0['population'].to_numpy(float)
        if not np.array_equal(pop, r1['population'].to_numpy(float)) or pop.sum() <= 0:
            raise ValueError('Population universe differs')
        if m == 'car':
            grid['population'] = pop
            if not np.isclose(np.average(r0['effective_jobs'],weights=pop), 2*threshold, rtol=1e-10):
                raise ValueError('Baseline weighted mean differs from reference')
        elif not np.array_equal(pop, grid['population'].to_numpy(float)):
            raise ValueError('Different population universe across modes')
        j0,j1 = (r['effective_jobs'].to_numpy(float) for r in rows)
        u0,u1 = (np.maximum(0.,1.-j/threshold)**2 for j in (j0,j1))
        # Eq. 13 local insufficiency; Eq. 14 equal-mode population-weighted objective.
        # Positive difference = improvement. Multiply by 100 for percentage points.
        c0,c1 = (100.*pop*u/(3.*pop.sum()) for u in (u0,u1))
        grid[f'{m}_jobs_baseline'],grid[f'{m}_jobs_scenario'] = j0,j1
        grid[f'{m}_local_improvement'] = u0-u1
        grid[f'{m}_improvement_pp'] = c0-c1
        grid[f'{m}_attached_baseline'] = r0['attached'].to_numpy(bool)
        grid[f'{m}_attached_scenario'] = r1['attached'].to_numpy(bool)
        for cached, u in ((bf,u0),(sf,u1)):
            comp = next(x for x in cached['components'] if x['mode']==m)
            if not np.isclose(1.-np.average(u,weights=pop),comp['mode_score'],rtol=0,atol=1e-10):
                raise ValueError(f'{m}: equation (13) does not reproduce verified modal score')
        stats.append(dict(mode=m, objective_reduction_pp=float((c0-c1).sum()),
                          residents_in_improved_cells=float(pop[(u0-u1)>1e-12].sum()),
                          residents_in_worsened_cells=float(pop[(u1-u0)>1e-12].sum()),
                          baseline_sufficient_pct=100*pop[j0>=threshold].sum()/pop.sum(),
                          scenario_sufficient_pct=100*pop[j1>=threshold].sum()/pop.sum()))
    grid['total_improvement_pp'] = sum(grid[f'{m}_improvement_pp'] for m in MODES)
    gain = 100.*(sf['fitness']-bf['fitness'])
    if not np.isclose(grid['total_improvement_pp'].sum(), gain, rtol=0, atol=1e-8):
        raise ValueError('Mapped changes do not sum to the verified fitness improvement')
    return grid, pd.DataFrame(stats), threshold, bf, sf


def physical_streets(a, source, run):
    # Use the winning GA's fixed index (also used to represent warm-start candidates).
    index = run/'street_segments.csv.gz'
    if not index.is_file():
        index = source.parent/'street_segments.csv.gz'
    seg = pd.read_csv(index, dtype={'segment_id':str,'node_a':str,'node_b':str})
    if seg['segment_id'].duplicated().any():
        raise ValueError('Duplicate physical street IDs')
    with gzip.open(a.baseline/'network.xml.gz','rb') as f:
        root = ET.parse(f).getroot()
    nodes = {n.get('id'):(float(n.get('x')),float(n.get('y'))) for n in root.findall('.//node')}
    if not set(seg['node_a']).union(seg['node_b']).issubset(nodes):
        raise ValueError('Street index and baseline network nodes do not match')
    geometry = [LineString([nodes[r.node_a],nodes[r.node_b]]) for r in seg.itertuples()]
    streets = gpd.GeoDataFrame(seg, geometry=geometry, crs='EPSG:2056')
    records = read_json(source/'interventions.json')
    if not records:
        raise ValueError('Winning candidate has no interventions')
    interventions = pd.DataFrame(records)
    interventions['segment_id'] = interventions['segment_id'].astype(str)
    if not set(interventions['intervention_type']).issubset(TYPES):
        raise ValueError('Unknown intervention types')
    if not set(interventions['segment_id']).issubset(streets['segment_id']):
        raise ValueError('Intervention segment missing from baseline index')
    # Each record is one budget-counted intervention; keep both bus directions if present.
    match = streets.set_index('segment_id').loc[interventions['segment_id']].reset_index()
    if not np.allclose(match['length_m'],interventions['length_m'],rtol=0,atol=1e-6):
        raise ValueError('Intervention and street index lengths differ')
    interventions['target_link_ids'] = interventions['target_link_ids'].map(json.dumps)
    interventions = gpd.GeoDataFrame(interventions, geometry=list(match.geometry), crs=streets.crs)
    if (interventions.groupby('segment_id')['intervention_type'].nunique()>1).any():
        raise ValueError('Unexpected mixed intervention types on one physical street')
    budget = float(interventions['length_m'].sum())
    if not np.isclose(budget, float(read_json(source/'scenario.json')['budget_used_m']),rtol=0,atol=1e-6) or budget>50000+1e-6:
        raise ValueError('Intervention length does not match the saved scenario budget')
    return streets, interventions, budget


def boundary(grid, path):
    if path is None:
        return None
    shapes = gpd.read_file(path).to_crs(grid.crs)
    area = grid.geometry.union_all() if hasattr(grid.geometry,'union_all') else grid.geometry.unary_union
    shapes = gpd.clip(shapes, area)
    return shapes if not shapes.empty else None


def map_frame(ax, grid, municipalities):
    if municipalities is not None:
        municipalities.boundary.plot(ax=ax, color='#7d8992', linewidth=.75, linestyle=':', zorder=5)
    x0,y0,x1,y1 = grid.total_bounds
    dx,dy = x1-x0,y1-y0
    ax.set(xlim=(x0-.035*dx,x1+.035*dx),ylim=(y0-.055*dy,y1+.045*dy),aspect='equal')
    ax.set_axis_off()
    length = 2000 if dx>=8000 else 1000 if dx>=4000 else 500
    sx,sy=x0+.02*dx,y0-.026*dy
    ax.plot([sx,sx+length],[sy,sy],color=INK,lw=2,solid_capstyle='butt',zorder=8)
    ax.text(sx+length/2,sy+.015*dy,f'{length/1000:g} km',ha='center',va='bottom',fontsize=9,color=INK)
    ax.annotate('N',xy=(.965,.94),xytext=(.965,.83),xycoords='axes fraction',
                ha='center',va='center',fontsize=10,color=INK,
                arrowprops=dict(arrowstyle='-|>',color=INK,lw=1.1))


def save(fig, out, stem):
    for ext in ('png','svg'):
        fig.savefig(out/f'{stem}.{ext}',dpi=300,facecolor='white',bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
    print(f'Saved {stem}.png / .svg')


def change_map(a, grid, streets, muni, stats, threshold, bf, sf, weighted=True):
    suffix = 'improvement_pp' if weighted else 'local_improvement'
    inhabited = grid.loc[grid['population']>0]
    # Symmetric, common limits: same numeric change = same colour for all modes.
    bound = max(float(inhabited[f'{m}_{suffix}'].abs().max()) for m in MODES)
    bound = bound if bound>0 else 1.
    norm = TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound)
    fig,axes = plt.subplots(1,3,figsize=(17,7.0))
    fig.subplots_adjust(left=.025,right=.975,top=.79,bottom=.29,wspace=.065)
    title = 'Where accessibility insufficiency improves' if weighted else 'Change in local accessibility insufficiency'
    fig.suptitle(title,fontsize=23,fontweight='bold',color=INK,y=.97)
    gain = 100*(sf['fitness']-bf['fitness'])
    fig.text(.5,.91,f'Best verified 50 km GA candidate  |  20-minute job access  |  Threshold: {threshold:,.0f} jobs',ha='center',fontsize=12,color=MUTED)
    if weighted:
        fig.text(.5,.862,f'Overall insufficiency: {100*(1-bf["fitness"]):.2f}% → {100*(1-sf["fitness"]):.2f}%    |    Net improvement: {gain:+.3f} percentage points',ha='center',fontsize=12,fontweight='semibold',color=INK)
    else:
        fig.text(.5,.862,'Local squared shortfall (Eq. 13), without population weighting',ha='center',fontsize=12,color=MUTED)
    for ax,m in zip(axes,MODES):
        grid.plot(ax=ax,color=EMPTY,edgecolor='white',linewidth=.3,zorder=1)
        inhabited.plot(ax=ax,column=f'{m}_{suffix}',cmap=CHANGE_CMAP,norm=norm,edgecolor='white',linewidth=.3,zorder=2)
        ax.add_collection(LineCollection([list(g.coords) for g in streets.geometry],colors='#536575',linewidths=.32,alpha=.27,zorder=3))
        map_frame(ax,grid,muni)
        ax.set_title(MODES[m],fontsize=17,fontweight='semibold',color=INK,pad=10)
        row=stats.set_index('mode').loc[m]
        if weighted:
            ax.text(.5,-.05,f'Net contribution: {row.objective_reduction_pp:+.3f} pp',transform=ax.transAxes,ha='center',va='top',fontsize=12,fontweight='semibold',color=INK)
        ax.text(.5,-.14,f'Residents meeting threshold: {row.baseline_sufficient_pct:.1f}% → {row.scenario_sufficient_pct:.1f}%',transform=ax.transAxes,ha='center',va='top',fontsize=10.5,color=MUTED)
    cax=fig.add_axes([.29,.125,.42,.026])
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=CHANGE_CMAP),cax=cax,orientation='horizontal')
    cb.set_ticks([-bound,-bound/2,0,bound/2,bound])
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: '0' if abs(x)<1e-15 else f'{x:+.3g}'))
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10,length=0)
    fig.text(.275,.138,'Worsened',ha='right',va='center',fontsize=11,color='#9e3029',fontweight='bold')
    fig.text(.725,.138,'Improved',ha='left',va='center',fontsize=11,color='#006b54',fontweight='bold')
    cb.set_label('Change in contribution to overall insufficiency (percentage points)' if weighted else 'Reduction in local squared relative shortfall',fontsize=11,color=INK)
    handles=[Patch(facecolor=EMPTY,edgecolor='#d4dade',label='No residents'),Patch(facecolor='#fbfaf6',edgecolor='#d4dade',label='No change')]
    if muni is not None: handles.append(Line2D([0],[0],color='#7d8992',linestyle=':',label='Municipality boundary'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.025),ncol=len(handles),frameon=False,fontsize=10)
    save(fig,a.output,'best_ga_weighted_insufficiency_change' if weighted else 'best_ga_local_insufficiency_change')


def intervention_map(a,grid,streets,interventions,muni,budget):
    fig,ax=plt.subplots(figsize=(13.6,8.0))
    fig.subplots_adjust(left=.035,right=.72,top=.83,bottom=.10)
    fig.suptitle('Road-space interventions in the best verified design',fontsize=21,fontweight='bold',color=INK,y=.965)
    fig.text(.5,.91,f'{budget/1000:.2f} km of the 50 km intervention budget  |  {len(interventions):,} interventions',ha='center',fontsize=13,color=MUTED)
    area=grid.geometry.union_all() if hasattr(grid.geometry,'union_all') else grid.geometry.unary_union
    gpd.GeoSeries([area],crs=grid.crs).plot(ax=ax,color='#f3f5f4',edgecolor='#c4ccd0',linewidth=.8,zorder=1)
    ax.add_collection(LineCollection([list(g.coords) for g in streets.geometry],colors='#a7b0b5',linewidths=.66,alpha=.75,zorder=2))
    # White casing separates highlighted roads from surrounding grey network.
    display=interventions.drop_duplicates(['segment_id','intervention_type'])
    ax.add_collection(LineCollection([list(g.coords) for g in display.geometry],colors='white',linewidths=4.2,zorder=3,capstyle='round'))
    handles=[]
    for kind,(label,color) in TYPES.items():
        rr=interventions.loc[interventions['intervention_type'].eq(kind)]
        dd=display.loc[display['intervention_type'].eq(kind)]
        if not dd.empty:
            ax.add_collection(LineCollection([list(g.coords) for g in dd.geometry],colors=color,linewidths=2.65,zorder=4,capstyle='round'))
        handles.append(Line2D([0],[0],color=color,lw=3.5,label=f'{label}\n{len(rr)} interventions · {rr.length_m.sum()/1000:.2f} km'))
    handles.append(Line2D([0],[0],color='#a7b0b5',lw=1.3,label='Unmodified street network'))
    if muni is not None: handles.append(Line2D([0],[0],color='#7d8992',ls=':',label='Municipality boundary'))
    map_frame(ax,grid,muni)
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.735,.49),frameon=False,title='Intervention type',title_fontsize=13,fontsize=11,labelspacing=1.55,handlelength=2.7)
    fig.text(.5,.04,'Street centre-lines show intervention locations; lane direction is retained in the exported data.\nBudget counts each direction-specific bus-lane intervention separately.',ha='center',fontsize=10,color=MUTED)
    save(fig,a.output,'best_ga_interventions')


def main():
    a=arguments()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none','text.color':INK})
    score,key,source,run,historical=choose_winner(a)
    print(f'\nWinning scenario: {source}\nVerified fitness: {score:.10f}\nHistorical warm start: {historical}')
    grid,stats,threshold,bf,sf=accessibility_changes(a,source,score)
    streets,interventions,budget=physical_streets(a,source,run)
    muni=boundary(grid,a.municipalities)
    a.output.mkdir(parents=True,exist_ok=True)
    change_map(a,grid,streets,muni,stats,threshold,bf,sf)
    if a.unweighted:
        change_map(a,grid,streets,muni,stats,threshold,bf,sf,weighted=False)
    intervention_map(a,grid,streets,interventions,muni,budget)
    grid.to_file(a.output/'best_ga_insufficiency_change.gpkg',layer='insufficiency_change',driver='GPKG',index=False)
    interventions.to_file(a.output/'best_ga_interventions.gpkg',layer='interventions',driver='GPKG',index=False)
    stats.to_csv(a.output/'best_ga_mode_summary.csv',index=False)
    summary=dict(scenario=str(source),ga_run=str(run),config_hash=key,historical_warm_start=historical,
                 baseline_fitness=bf['fitness'],verified_fitness=sf['fitness'],threshold_jobs=threshold,
                 fitness_gain_pp=100*(sf['fitness']-bf['fitness']),budget_used_m=budget,
                 intervention_count=len(interventions),
                 interventions_by_type={k:dict(count=int(len(v)),length_m=float(v['length_m'].sum())) for k,v in interventions.groupby('intervention_type')})
    (a.output/'best_ga_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(stats.to_string(index=False)); print(json.dumps(summary,indent=2)); print(f'Output: {a.output.resolve()}')


if __name__=='__main__':
    main()
