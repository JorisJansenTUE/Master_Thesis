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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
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
    p.add_argument('--unweighted', action='store_true', help='Accepted for compatibility; both weighted and local maps are now always generated')
    p.add_argument('--zoom-bounds', nargs=4, type=float, metavar=('XMIN','YMIN','XMAX','YMAX'),
                   help='Optional manual detail-map extent in EPSG:2056 metres')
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
    # Match optimization/warm_start.py: historical candidates may reference
    # the original source files, whereas GA candidates reference the prepared
    # baseline network and schedule directly.
    mask = read_json(a.reference.with_name(a.reference.stem+'_attachments.json'))
    if mask['baseline_scenario_sha256'] != bf['provenance']['scenario_sha256']:
        raise ValueError('Baseline inputs differ from the fixed Trial08 reference')
    original_hashes = read_json(a.baseline/'scenario.json')['baseline_hashes']
    completed_hashes = {
        'network': sha(a.baseline/'network.xml.gz'),
        'schedule': sha(a.baseline/'transit_schedule.xml.gz'),
    }
    candidate_hashes = read_json(source/'scenario.json')['baseline_hashes']
    if candidate_hashes not in (original_hashes, completed_hashes):
        raise ValueError(
            'Scenario and baseline network provenance mismatch\n'
            f'Original baseline hashes: {original_hashes}\n'
            f'Prepared baseline hashes: {completed_hashes}\n'
            f'Candidate baseline hashes: {candidate_hashes}'
        )
    print('Baseline provenance verified: '+
          ('prepared baseline files' if candidate_hashes == completed_hashes else 'original baseline source files'))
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


def study_area(grid):
    geom = grid.geometry
    return geom.union_all() if hasattr(geom, 'union_all') else geom.unary_union


def padded_bounds(bounds, fraction=.035):
    x0, y0, x1, y1 = map(float, bounds)
    dx, dy = x1-x0, y1-y0
    return (x0-fraction*dx, y0-fraction*dy, x1+fraction*dx, y1+fraction*dy)


def map_frame(ax, bounds, *, north=False):
    """Fixed metric extent; decorations stay inside the axes."""
    x0,y0,x1,y1 = bounds
    dx,dy = x1-x0,y1-y0
    ax.set(xlim=(x0,x1),ylim=(y0,y1),aspect='equal')
    ax.set_axis_off()
    length = max((v for v in (100,200,500,1000,2000,5000) if v <= .19*dx), default=100)
    sx,sy=x0+.035*dx,y0+.045*dy
    ax.plot([sx,sx+length],[sy,sy],color=INK,lw=2,solid_capstyle='butt',zorder=10)
    ax.text(sx+length/2,sy+.015*dy,f'{length/1000:g} km' if length>=1000 else f'{length} m',
            ha='center',va='bottom',fontsize=9,color=INK,zorder=11,
            bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1))
    if north:
        ax.annotate('N',xy=(.965,.95),xytext=(.965,.86),xycoords='axes fraction',
                    ha='center',va='center',fontsize=9,color=INK,zorder=11,
                    arrowprops=dict(arrowstyle='-|>',color=INK,lw=1.1))


def save(fig, out, stem):
    # Preserve the designed aspect ratio and avoid unpredictable tight crops.
    for ext in ('png','svg'):
        fig.savefig(out/f'{stem}.{ext}',dpi=300,facecolor='white')
    plt.close(fig)
    print(f'Saved {stem}.png / .svg')


# Colour-blind-friendly, ordered magnitude classes. Zero and no residents
# are deliberately distinct; even a small nonzero change gets a visible colour.
CHANGE_COLORS = ['#9b410b','#da7621','#f5bc78','#f9f8f4','#9acde5','#3988bc','#174d80']
NO_RESIDENTS = '#e0e5e9'


def change_classes(grid, weighted):
    """Pool all modes to select one set of magnitude breaks per figure.

    Use median and 90th percentile of nonzero inhabited-cell magnitudes;
    round to readable values. The open outer classes retain extreme changes.
    Values are displayed in pp for both variants (100*delta u for local).
    """
    values = {}
    pop = grid['population'].to_numpy(float)
    magnitudes = []
    for m in MODES:
        local = grid[f'{m}_local_improvement'].to_numpy(float)
        changed = (pop>0) & (np.abs(local)>1e-12)
        v = grid[f'{m}_improvement_pp'].to_numpy(float).copy() if weighted else 100*local
        v[~changed] = 0.
        values[m] = v
        magnitudes.extend(np.abs(v[changed]))
    if magnitudes:
        q1,q2=np.quantile(magnitudes,[.5,.9])
        t1=float(f'{q1:.2g}')
        t2=float(f'{q2:.2g}')
        if t1<=0: t1=float(q2)/3
        if t2<=t1: t2=2*t1
    else:
        t1,t2=(.001,.01) if weighted else (1.,5.)
    return values,t1,t2


def plot_change_cells(ax, grid, values, t1, t2, muni):
    pop=grid['population'].to_numpy(float)
    mag=np.abs(values)
    severity=np.where(mag<=t1,1,np.where(mag<=t2,2,3))
    classes=3+np.sign(values).astype(int)*severity
    colors=np.array(CHANGE_COLORS,dtype=object)[classes]
    colors[pop<=0]=NO_RESIDENTS
    grid.plot(ax=ax,color=list(colors),edgecolor='white',linewidth=.32,zorder=2)
    if muni is not None:
        muni.boundary.plot(ax=ax,color='#75818a',linewidth=.6,linestyle=':',alpha=.8,zorder=4)
    gpd.GeoSeries([study_area(grid)],crs=grid.crs).boundary.plot(
        ax=ax,color='#b5c0c8',linewidth=.6,zorder=5)


def change_map(a, grid, streets, muni, stats, threshold, bf, sf, weighted=True):
    values,t1,t2=change_classes(grid,weighted)
    print(f'{"Weighted" if weighted else "Local"} improvement class breaks (pp): {t1:g}, {t2:g}')
    fig=plt.figure(figsize=(16,8),facecolor='white')
    fig.text(.035,.945,'Where accessibility improves',fontsize=27,fontweight='bold',color=INK,va='top')
    label='Population-weighted contribution to insufficiency' if weighted else 'Local accessibility insufficiency by neighbourhood'
    fig.text(.037,.877,label+'  |  20 min',fontsize=13,color=MUTED,va='top')
    j0,j1=1-bf['fitness'],1-sf['fitness']
    relative=100*(j0-j1)/j0 if j0>0 else None
    if relative is not None:
        headline=f'{abs(relative):.1f}% '+('less insufficiency' if relative>=0 else 'more insufficiency')
    else:
        headline=f'{100*(j0-j1):+.2f} pp reduction'
    fig.text(.965,.945,headline,ha='right',va='top',fontsize=23,fontweight='bold',
             color='#174d80' if j1<=j0 else '#9b410b')
    fig.text(.965,.877,f'Overall weighted insufficiency: {100*j0:.2f}% → {100*j1:.2f}%',ha='right',va='top',fontsize=13,color=MUTED)
    bounds=padded_bounds(grid.total_bounds,.035)
    indexed=stats.set_index('mode')
    for i,m in enumerate(MODES):
        left=.025+i*.325
        center=left+.15
        fig.text(center,.775,MODES[m],ha='center',fontsize=19,fontweight='bold',color=INK)
        ax=fig.add_axes([left,.31,.30,.445])
        plot_change_cells(ax,grid,values[m],t1,t2,muni)
        map_frame(ax,bounds,north=(i==2))
        row=indexed.loc[m]
        fig.text(center,.287,f'{row.baseline_sufficient_pct:.1f}% → {row.scenario_sufficient_pct:.1f}%',
                 ha='center',fontsize=19,fontweight='bold',color=INK)
        fig.text(center,.249,f'Residents reaching ≥ {threshold:,.0f} jobs',ha='center',fontsize=10.5,color=MUTED)
        if weighted:
            fig.text(center,.215,f'{row.objective_reduction_pp:+.3f} pp contribution to improvement',
                     ha='center',fontsize=11,color=MUTED)
        else:
            fig.text(center,.215,f'{row.residents_in_improved_cells:,.0f} residents in improved areas',
                     ha='center',fontsize=11,color=MUTED)
    # Compact, explicitly labelled discrete legend (open-ended extremes).
    fig.text(.5,.163,('Reduction in contribution to overall insufficiency (pp)' if weighted
             else 'Reduction in local squared insufficiency (percentage points)'),
             ha='center',fontsize=11.5,color=INK,fontweight='medium')
    def fmt(x): return f'{x:.2g}'
    labels=[f'< −{fmt(t2)}',f'−{fmt(t2)} to −{fmt(t1)}',f'−{fmt(t1)} to <0',
            'No change',f'>0 to +{fmt(t1)}',f'+{fmt(t1)} to +{fmt(t2)}',f'> +{fmt(t2)}']
    # Nonzero classes exclude zero; thresholds at the inner edge go to the
    # lower magnitude class. Legend describes the numeric intervals.
    ax=fig.add_axes([.19,.092,.62,.045]); ax.set_xlim(0,7); ax.set_ylim(0,1); ax.axis('off')
    for k,(c,lab) in enumerate(zip(CHANGE_COLORS,labels)):
        ax.add_patch(Rectangle((k+.015,.38),.97,.62,facecolor=c,edgecolor='#d4dade' if k==3 else 'none',linewidth=.5))
        ax.text(k+.5,.25,lab,ha='center',va='top',fontsize=9.0,color=INK)
    fig.text(.175,.125,'Worse',ha='right',va='center',fontsize=12,fontweight='bold',color=CHANGE_COLORS[0])
    fig.text(.825,.125,'Better',ha='left',va='center',fontsize=12,fontweight='bold',color=CHANGE_COLORS[-1])
    handles=[Patch(facecolor=NO_RESIDENTS,edgecolor='none',label='No residents')]
    if muni is not None: handles.append(Line2D([0],[0],color='#75818a',ls=':',label='Municipality boundary'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.012),ncol=len(handles),frameon=False,fontsize=10)
    save(fig,a.output,'best_ga_weighted_insufficiency_change' if weighted else 'best_ga_local_insufficiency_change')



# Both figures use the same physical canvas size for side-by-side slide placement.
PORTRAIT_SIZE = (7.2, 10.6)


def portrait_improvement_map(a, grid, muni, stats, threshold, bf, sf):
    # Use the same class limits, values and full three-mode denominator as the
    # landscape weighted map, even though only bicycle and PT are displayed.
    values, t1, t2 = change_classes(grid, weighted=True)
    fig = plt.figure(figsize=PORTRAIT_SIZE, facecolor='white')
    fig.text(.05, .969, 'Accessibility improvements', fontsize=22,
             fontweight='bold', color=INK, va='top')
    fig.text(.05, .929, 'Population-weighted change in insufficiency',
             fontsize=12, color=MUTED, va='top')
    j0, j1 = 1-bf['fitness'], 1-sf['fitness']
    relative = 100*(j0-j1)/j0 if j0>0 else None
    if relative is not None:
        headline = f'{abs(relative):.1f}% '+('less insufficiency' if relative>=0 else 'more insufficiency')
    else:
        headline = f'{100*(j0-j1):+.2f} pp reduction'
    fig.text(.05, .891, headline, fontsize=18, fontweight='bold',
             color='#174d80' if j1<=j0 else '#9b410b', va='top')
    fig.text(.05, .858, f'All three modes: {100*j0:.2f}% → {100*j1:.2f}%',
             fontsize=11, color=MUTED, va='top')

    bounds = padded_bounds(grid.total_bounds, .035)
    indexed = stats.set_index('mode')
    # Each row reserves separate space for the heading, map, and two captions.
    for i, (m, top) in enumerate((('bike', .814), ('pt', .478))):
        fig.text(.5, top, MODES[m], ha='center', va='top',
                 fontsize=17, fontweight='bold', color=INK)
        ax = fig.add_axes([.055, top-.260, .89, .228])
        plot_change_cells(ax, grid, values[m], t1, t2, muni)
        map_frame(ax, bounds, north=(i==1))
        row = indexed.loc[m]
        fig.text(.5, top-.268,
                 f'{row.baseline_sufficient_pct:.1f}% → {row.scenario_sufficient_pct:.1f}% of residents sufficient',
                 ha='center', va='top', fontsize=12, fontweight='bold', color=INK)
        fig.text(.5, top-.293, f'Contribution to improvement: {row.objective_reduction_pp:+.3f} pp',
                 ha='center', va='top', fontsize=10.5, color=MUTED)

    # Two-line interval labels prevent the long decimal ranges from colliding.
    # The bins themselves and their boundaries are not changed.
    f1, f2 = f'{t1:.2g}', f'{t2:.2g}'
    labels = [f'< −{f2}', f'−{f2}\nto −{f1}', f'−{f1}\nto <0',
              '0\nNo change', f'>0 to\n+{f1}', f'+{f1}\nto +{f2}', f'> +{f2}']
    fig.text(.5, .140, 'Change in contribution to overall insufficiency (pp)',
             ha='center', va='top', fontsize=11, color=INK)
    fig.text(.07, .111, 'Worse', ha='left', va='bottom',
             fontsize=10, fontweight='bold', color=CHANGE_COLORS[0])
    fig.text(.93, .111, 'Better', ha='right', va='bottom',
             fontsize=10, fontweight='bold', color=CHANGE_COLORS[-1])
    ax = fig.add_axes([.07, .087, .86, .021])
    ax.set_xlim(0,7); ax.set_ylim(0,1); ax.axis('off')
    for k,(c,lab) in enumerate(zip(CHANGE_COLORS, labels)):
        ax.add_patch(Rectangle((k+.015,0), .97,1, facecolor=c,
                     edgecolor='#d4dade' if k==3 else 'none', linewidth=.5))
        ax.text(k+.5, -.28, lab, ha='center', va='top', fontsize=8.2,
                color=INK, linespacing=1.1)
    handles = [Patch(facecolor=NO_RESIDENTS, edgecolor='none', label='No residents')]
    if muni is not None:
        handles.append(Line2D([0],[0],color='#75818a',ls=':',label='Municipality boundary'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5,.012),
               ncol=len(handles), frameon=False, fontsize=10)
    save(fig,a.output,'best_ga_weighted_insufficiency_change_bike_pt')


def detail_bounds(grid, display, explicit=None):
    """Find a compact window containing the most distinct intervention streets.

    Automatic zoom uses the actual intervention midpoint locations, not assumed
    municipality coordinates. Override with EPSG:2056 xmin ymin xmax ymax.
    """
    if explicit is not None:
        x0,y0,x1,y1=map(float,explicit)
        if not (x0<x1 and y0<y1): raise ValueError('Invalid --zoom-bounds')
        return x0,y0,x1,y1
    x0,y0,x1,y1=map(float,grid.total_bounds)
    dx,dy=x1-x0,y1-y0
    w=.46*dx
    h=min(.80*dy,w/1.65)
    points=np.array([(p.x,p.y) for p in display.geometry.interpolate(.5,normalized=True)])
    # Candidate centers on a regular grid, maximizing number of interventions.
    xs=np.linspace(x0+w/2,x1-w/2,45)
    ys=np.linspace(y0+h/2,y1-h/2,35)
    best=None
    for x in xs:
        for y in ys:
            inside=(np.abs(points[:,0]-x)<=w/2)&(np.abs(points[:,1]-y)<=h/2)
            n=int(inside.sum())
            if best is None or n>best[0]: best=(n,x,y)
    _,x,y=best
    return x-w/2,y-h/2,x+w/2,y+h/2


def intervention_panel(ax,grid,streets,display,muni,bounds,*,detail=False):
    gpd.GeoSeries([study_area(grid)],crs=grid.crs).plot(ax=ax,color='#f4f6f7',edgecolor='#b8c5ce',linewidth=.85,zorder=1)
    if muni is not None:
        muni.boundary.plot(ax=ax,color='#98a3aa',linewidth=.65,linestyle=':',zorder=2)
    ax.add_collection(LineCollection([list(g.coords) for g in streets.geometry],
                      colors='#b4bec5',linewidths=.65 if detail else .40,alpha=.72,zorder=3))
    # Draw a common casing below every coloured line; no white dots between links.
    width=3.0 if detail else 2.0
    ax.add_collection(LineCollection([list(g.coords) for g in display.geometry],
                      colors='white',linewidths=width+1.5,zorder=4,capstyle='round',joinstyle='round'))
    for kind,(label,color) in TYPES.items():
        dd=display.loc[display['intervention_type'].eq(kind)]
        if not dd.empty:
            ax.add_collection(LineCollection([list(g.coords) for g in dd.geometry],colors=color,
                              linewidths=width,zorder=5,capstyle='round',joinstyle='round'))
    map_frame(ax,bounds,north=detail)


def intervention_map(a,grid,streets,interventions,muni,budget):
    display = interventions.drop_duplicates(['segment_id','intervention_type'])
    zoom = detail_bounds(grid, display, a.zoom_bounds)
    print('Detail map bounds (EPSG:2056):', ' '.join(f'{v:.0f}' for v in zoom))
    fig = plt.figure(figsize=PORTRAIT_SIZE, facecolor='white')
    fig.text(.05,.969,'Road-space interventions',fontsize=22,fontweight='bold',color=INK,va='top')
    fig.text(.05,.929,'Best verified design  |  50 km maximum budget',fontsize=12,color=MUTED,va='top')
    fig.text(.05,.891,f'{budget/1000:.1f} km used  ·  {len(interventions):,} interventions',fontsize=18,fontweight='bold',color=INK,va='top')

    fig.text(.5,.814,'Study-area overview',ha='center',va='top',fontsize=17,fontweight='bold',color=INK)
    ax1 = fig.add_axes([.055,.54,.89,.242])
    full_bounds = padded_bounds(grid.total_bounds, .05)
    intervention_panel(ax1, grid, streets, display, muni, full_bounds, detail=False)
    x0,y0,x1,y1 = zoom
    ax1.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=INK,linewidth=1.2,linestyle='--',zorder=9))

    fig.text(.5,.478,'Intervention detail',ha='center',va='top',fontsize=17,fontweight='bold',color=INK)
    ax2 = fig.add_axes([.055,.204,.89,.242])
    intervention_panel(ax2, grid, streets, display, muni, zoom, detail=True)

    y0_leg = .156
    xs = [.06, .53, .06, .53]
    ys = [y0_leg, y0_leg, .093, .093]
    for (kind,(label,color)), x, y in zip(TYPES.items(), xs, ys):
        rr = interventions.loc[interventions['intervention_type'].eq(kind)]
        fig.add_artist(Line2D([x, x+.055], [y, y], transform=fig.transFigure, color=color, lw=4.5, solid_capstyle='round'))
        fig.text(x+.07, y+.006, label, va='center', fontsize=11, fontweight='semibold', color=INK)
        fig.text(x+.07, y-.016, f'{rr.length_m.sum()/1000:.2f} km  ·  {len(rr):,} interventions', va='center', fontsize=9.8, color=MUTED)

    handles = [Line2D([0],[0],color='#b4bec5',lw=1.5,label='Existing street network'),
               Line2D([0],[0],color=INK,lw=1.2,ls='--',label='Detail extent')]
    if muni is not None:
        handles.append(Line2D([0],[0],color='#98a3aa',ls=':',label='Municipality boundary'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5,.012), ncol=len(handles), frameon=False, fontsize=9.3)
    save(fig, a.output, 'best_ga_interventions')


def main():
    a = arguments()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none','text.color':INK})
    score, key, source, run, historical = choose_winner(a)
    print(f"\nWinning scenario: {source}\nVerified fitness: {score:.10f}\nHistorical warm start: {historical}")
    grid, stats, threshold, bf, sf = accessibility_changes(a, source, score)
    streets, interventions, budget = physical_streets(a, source, run)
    muni = boundary(grid, a.municipalities)
    a.output.mkdir(parents=True, exist_ok=True)
    change_map(a, grid, streets, muni, stats, threshold, bf, sf)
    change_map(a, grid, streets, muni, stats, threshold, bf, sf, weighted=False)
    portrait_improvement_map(a, grid, muni, stats, threshold, bf, sf)
    intervention_map(a, grid, streets, interventions, muni, budget)
    grid.to_file(a.output/'best_ga_insufficiency_change.gpkg', layer='insufficiency_change', driver='GPKG', index=False)
    interventions.to_file(a.output/'best_ga_interventions.gpkg', layer='interventions', driver='GPKG', index=False)
    stats.to_csv(a.output/'best_ga_mode_summary.csv', index=False)
    summary = dict(scenario=str(source), ga_run=str(run), config_hash=key, historical_warm_start=historical,
                   baseline_fitness=bf['fitness'], verified_fitness=sf['fitness'], threshold_jobs=threshold,
                   fitness_gain_pp=100*(sf['fitness']-bf['fitness']), budget_used_m=budget,
                   intervention_count=len(interventions),
                   interventions_by_type={k: dict(count=int(len(v)), length_m=float(v['length_m'].sum()))
                                          for k, v in interventions.groupby('intervention_type')})
    (a.output/'best_ga_summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
