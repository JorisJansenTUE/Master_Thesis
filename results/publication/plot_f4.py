#!/usr/bin/env python3
"""Thesis F4: verified Run 2 policy portfolio maps, no simulations or inference.

Run as python -m results.publication.plot_f4 from the repository root.
Standalone: reads the existing verified Trial08 caches and street index.
Requires numpy, pandas, matplotlib, geopandas and shapely.
"""
from __future__ import annotations

import argparse
import json
import gzip
import hashlib
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, Normalize, AsinhNorm
from matplotlib.cm import ScalarMappable
from shapely.geometry import LineString, box
import geopandas as gpd
import numpy as np
import pandas as pd

VERSION = 'trial08_statpop_multimodal_park0_low_v1'
MODES = {'car': 'Car', 'bike': 'Bicycle', 'pt': 'Public transport'}
COL = 'jobs_20min'
TYPES = {
    'protected_bike_lane': ('Protected bicycle lane', '#007f70'),
    'bicycle_street': ('Bicycle street', '#2664ae'),
    'dedicated_bus_lane': ('Dedicated bus lane', '#b52d82'),
    'destination_only': ('Destination-only', '#d67a16'),
}

NO_RESIDENTS = '#d5d9de'
CHANGE_CMAP = LinearSegmentedColormap.from_list('insufficiency_change',
    ['#9b410b','#da7621','#f5bc78','#ffffff','#9acde5','#3988bc','#174d80'], N=257)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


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
    p.add_argument('--output', type=Path, default=BASE.parent/'publication_plots/f4')
    p.add_argument('--formats', nargs='+', choices=['pdf', 'svg', 'png'], default=['pdf', 'svg', 'png'])
    p.add_argument('--appendix-metric', choices=['weighted','jobs','local','all'], default='weighted',
                   help='Weighted insufficiency by default; optional job gains or local insufficiency maps')
    p.add_argument('--pair', nargs=2, type=int, choices=range(1,6), metavar=('A','B'),
                   help='Override default main-paper pair A1 A3')
    p.add_argument('--network-extent', nargs=4, type=float, metavar=('XMIN','YMIN','XMAX','YMAX'),
                   help='Optional shared intervention-map bounds in EPSG:2056; hexagon extent is never changed')
    p.add_argument('--extent-layer', type=Path, help='QGIS extent polygon file; reprojected to EPSG:2056')
    p.add_argument('--water', type=Path, help='Optional water polygon GeoPackage (one layer) or other vector file')
    p.add_argument('--water-layer', help='Optional layer name inside water GeoPackage')
    p.add_argument('--water-source', help='Water data source and release for provenance')
    p.add_argument('--weighted-limit', type=float, help='Override symmetric colour limit in milli-pp')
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
                            **{f'{m}_contribution_pp': float(grid[f'{m}_improvement_pp'].sum()) for m in MODES},
                            **{f'{row.mode}_{field}': float(getattr(row, field))
                               for row in stats.itertuples(index=False)
                               for field in ('baseline_sufficient_pct', 'scenario_sufficient_pct')}))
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
    return maps, records, state, pairs


def shared_extent(maps):
    """Full hexagon extent, identical for all modal maps; no origin is cropped."""
    bounds = np.asarray([grid.total_bounds for grid, _, _ in maps])
    lo, hi = bounds[:, :2].min(axis=0), bounds[:, 2:].max(axis=0)
    pad = .018*(hi-lo)
    return tuple(np.r_[lo-pad, hi+pad])


def weighted_quantile(values, weights, quantiles):
    order = np.argsort(values)
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    return np.interp(quantiles, (np.cumsum(weights)-.5*weights)/weights.sum(), values)


def intervention_extent(maps, override=None):
    """Shared urban detail; ignore isolated peripheral links when setting the view.

    Pool the five alternatives, using budget length as weights. Quantiles of
    segment midpoints are used for zoom only, not for any fitness calculation.
    """
    if override is not None:
        x0,y0,x1,y1 = map(float, override)
        require(np.isfinite([x0,y0,x1,y1]).all() and x1>x0 and y1>y0,
                'Invalid intervention bounds')
        return x0,y0,x1,y1
    xs, ys, weights = [], [], []
    for _, _, lines in maps:
        mid = lines.geometry.interpolate(.5, normalized=True)
        xs.extend(mid.x); ys.extend(mid.y); weights.extend(lines.length_m)
    weights = np.asarray(weights, float)
    require(np.isfinite(weights).all() and (weights>0).all(), 'Invalid intervention lengths')
    lo = np.array([weighted_quantile(xs,weights,.10),weighted_quantile(ys,weights,.10)])
    hi = np.array([weighted_quantile(xs,weights,.90),weighted_quantile(ys,weights,.90)])
    pad = np.maximum(.025*(hi-lo), 100.)
    return tuple(np.r_[lo-pad,hi+pad])


def visible_length(lines, bounds):
    """Approximate budget length in the zoom, apportioned by clipped chord length."""
    region = box(*bounds)
    lengths = lines.geometry.length.to_numpy(float)
    inside = lines.geometry.intersection(region).length.to_numpy(float)
    frac = np.divide(inside, lengths, out=np.zeros_like(inside), where=lengths>0)
    if np.any(lengths==0):
        frac[lengths==0] = lines.geometry[lengths==0].intersects(region).to_numpy(float)
    return float(np.sum(np.clip(frac,0,1)*lines.length_m.to_numpy(float)))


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


def read_polygon_layer(path, layer=None):
    g = gpd.read_file(path, **({'layer': layer} if layer else {}))
    require(g.crs is not None, f'Missing CRS: {path}')
    g = g.to_crs('EPSG:2056')
    g = g.loc[g.geometry.notna() & ~g.geometry.is_empty].copy()
    require(not g.empty and g.geom_type.isin(['Polygon','MultiPolygon']).all(),
            f'Expected nonempty polygon geometries: {path}')
    require(g.geometry.is_valid.all(), f'Invalid polygon geometry: {path}')
    return g


def network_map(ax, grid, streets, lines, water, bounds, decorate):
    # No project polygon or municipality outlines in intervention detail maps.
    ax.set_facecolor('white')
    if water is not None and not water.empty:
        water.plot(ax=ax, color='#e5eff5', edgecolor='none', zorder=1)
    # Street centre-lines reconstructed from the original MATSim endpoints.
    ax.add_collection(LineCollection([list(g.coords) for g in streets.geometry],
                                    colors='#c2c6c9',linewidths=.28,zorder=2))
    display = lines.drop_duplicates(['segment_id','intervention_type'])
    ax.add_collection(LineCollection([list(g.coords) for g in display.geometry],
                                    colors='white',linewidths=1.45,zorder=3))
    for typ, (_, c) in TYPES.items():
        d = display.loc[display.intervention_type.eq(typ)]
        if len(d):
            ax.add_collection(LineCollection([list(g.coords) for g in d.geometry],
                                            colors=c,linewidths=1.05,zorder=4,capstyle='round'))
    frame(ax,bounds,decorate)


def save(a, fig, stem):
    for ext in a.formats:
        fig.savefig(a.output/f'{stem}.{ext}', dpi=600, facecolor='white')
    plt.close(fig)
    print(f'Saved {stem}', flush=True)



# Shared signed scale for the modal maps across all five alternatives.
# Display 0.001 pp rather than tiny decimals in pp.
# Robust clipping affects colour only; all numeric summaries retain full values.
METRICS = {
    'weighted': dict(factor=1000., label='Contribution to reduction in accessibility insufficiency [0.001 pp]',
                     worse='Higher insufficiency', better='Lower insufficiency', suffix='improvement_pp'),
    'jobs': dict(factor=1., label='Change in jobs reachable within 20 min [jobs]',
                 worse='Fewer jobs', better='More jobs', suffix='jobs_change'),
    'local': dict(factor=100., label='Local reduction in insufficiency [pp]',
                  worse='Increased insufficiency', better='Reduced insufficiency', suffix='local_improvement'),
}


def metric_cols(kind):
    return [f'{m}_{METRICS[kind]["suffix"]}' for m in MODES]


def nice_ceiling(v):
    power = 10.**np.floor(np.log10(v))
    return float(next(k*power for k in (1,1.5,2,2.5,3,4,5,6,8,10) if k*power >= v))


def scale(maps, kind, override=None):
    factor = METRICS[kind]['factor']
    vals = np.concatenate([g.loc[g.population > 0, c].to_numpy(float)*factor
                           for g, _, _ in maps for c in metric_cols(kind)])
    require(np.isfinite(vals).all(), f'Non-finite {kind} map values')
    nonzero = np.abs(vals[np.abs(vals) > TOL*factor])
    raw = float(np.quantile(nonzero, .95)) if len(nonzero) else 0.
    median = float(np.median(nonzero)) if len(nonzero) else 0.
    limit = float(override) if override is not None else nice_ceiling(raw) if raw > 0 else 1.
    require(np.isfinite(limit) and limit > 0, 'Colour limit must be finite and positive')
    if kind == 'jobs' and override is None:
        limit = max(2., limit)
    # Asinh keeps zero continuous, expands small changes and compresses the tails.
    # All panels use the exact same transform; values/fitness are not transformed.
    width = min(limit/3., max(median, limit/30.))
    inner = min(limit/2., nice_ceiling(width))
    if kind == 'jobs':
        inner = max(1., round(inner))
    below, above = int((vals < -limit).sum()), int((vals > limit).sum())
    extend = 'both' if below and above else 'min' if below else 'max' if above else 'neither'
    return dict(limit=limit, percentile95_nonzero=raw, median_nonzero=median,
                linear_width=width, ticks=[-limit,-inner,0.,inner,limit],
                below=below, above=above, extend=extend,
                nonzero_count=int(len(nonzero)), total_count=int(len(vals)),
                min=float(vals.min()) if len(vals) else 0.,
                max=float(vals.max()) if len(vals) else 0.)


def map_norm(limits, clip=False):
    return AsinhNorm(linear_width=limits['linear_width'], vmin=-limits['limit'],
                     vmax=limits['limit'], clip=clip)


def hex_map(ax, grid, col, kind, limits, muni, bounds, decorate=False):
    values = grid[col].to_numpy(float)*METRICS[kind]['factor']
    values[np.abs(values) <= TOL*METRICS[kind]['factor']] = 0.
    norm = map_norm(limits, clip=True)
    rgba = CHANGE_CMAP(norm(values))
    from matplotlib.colors import to_rgba
    rgba[grid.population.to_numpy() <= 0] = to_rgba(NO_RESIDENTS)
    grid.plot(ax=ax, color=rgba, edgecolor='#bfc3c7', linewidth=.18, zorder=2)
    outline(ax, grid, muni)
    frame(ax, bounds, decorate)


def ax_inches(fig, x, y, w, h):
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x/fw,y/fh,w/fw,h/fh])


def text_inches(fig, x, y, s, **kw):
    fw, fh = fig.get_size_inches()
    return fig.text(x/fw, y/fh, s, **kw)


def intervention_handles(water):
    handles = [Line2D([0],[0], color=c, lw=1.8, label=l) for l,c in TYPES.values()]
    handles.append(Line2D([0],[0], color='#c2c6c9', lw=1., label='Other streets'))
    if water is not None and not water.empty:
        handles.append(Patch(facecolor='#e5eff5',edgecolor='none',label='Water'))
    return handles


def network_legend(fig, x, y, water, ncol=1):
    fw,fh = fig.get_size_inches()
    fig.legend(handles=intervention_handles(water), loc='center',
               bbox_to_anchor=(x/fw,y/fh), ncol=ncol, frameon=True,
               facecolor='white', edgecolor='#b8b8b8', framealpha=1.,
               handlelength=1.6, columnspacing=.9, handletextpad=.5,
               borderpad=.5, labelspacing=.45)


def tick_label(x, kind):
    if abs(x) < 1e-12:
        return '0'
    # g avoids trailing zeros, while positional formatting avoids scientific notation.
    s = np.format_float_positional(abs(x), precision=4, trim='-')
    if kind == 'jobs' and abs(x) >= 1000 and float(x).is_integer():
        s = f'{abs(int(x)):,}'
    return ('−' if x < 0 else '+') + s


def heat_legend(fig, kind, limits):
    """A shared centred diverging bar, numeric ticks, explicit direction and units."""
    w,h=fig.get_size_inches()
    bw=w*.60
    x=(w-bw)/2
    y=.42
    cbax=ax_inches(fig,x,y,bw,.14)
    lim=limits['limit']
    ticks=limits['ticks']
    sm=ScalarMappable(norm=map_norm(limits),cmap=CHANGE_CMAP)
    cb=fig.colorbar(sm,cax=cbax,orientation='horizontal',ticks=ticks,extend=limits['extend'])
    cb.set_ticklabels([tick_label(t,kind) for t in ticks])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=8, length=2, pad=2)
    cb.outline.set_linewidth(.5)
    met=METRICS[kind]
    text_inches(fig,w/2,.84,met['label'],ha='center',va='center',fontsize=8)
    text_inches(fig,w-.10,.075,'asinh colour scale',ha='right',va='center',fontsize=7,color='#555555')
    text_inches(fig,x,.66,met['worse'],ha='left',va='center',fontsize=8,color='#9b410b')
    text_inches(fig,w/2,.66,'No change',ha='center',va='center',fontsize=8)
    text_inches(fig,x+bw,.66,met['better'],ha='right',va='center',fontsize=8,color='#174d80')
    fig.legend(handles=[Patch(facecolor=NO_RESIDENTS,edgecolor='#a0a5a9',linewidth=.5,label='No residents')],
               loc='center',bbox_to_anchor=(.5,.075/h),frameon=False,
               handlelength=1.1,handletextpad=.4,borderpad=0.)


def panel_heading(fig, x, y, letter, label, sufficient=None):
    # A two-line heading is essential in the narrow IEEE panels.
    heading = f'({letter}) {label}'
    if sufficient is not None:
        baseline, scenario = sufficient
        pct = r'\%' if plt.rcParams['text.usetex'] else '%'
        heading += f'\nSufficient: {baseline:.1f}{pct} ' + r'$\rightarrow$' + f' {scenario:.1f}{pct}'
    text_inches(fig,x,y,heading,ha='center',va='bottom',fontsize=8.5,linespacing=1.15)


def sufficient_shares(record, mode):
    """Population share at or above the fixed baseline sufficiency threshold."""
    return (record[f'{mode}_baseline_sufficient_pct'],
            record[f'{mode}_scenario_sufficient_pct'])


def ratio(bounds):
    return (bounds[3]-bounds[1])/(bounds[2]-bounds[0])


def zoom_note(fig,x,y,lines,bounds):
    visible=100*visible_length(lines,bounds)/lines.length_m.sum()
    text_inches(fig,x,y,f'Urban detail ({visible:.0f}% of intervention length shown)',
                ha='center',va='center',fontsize=7.5,color='#444444')


def appendix(a, item, record, hex_bounds, net_bounds, muni, kind, limits):
    """One large network detail above three full-extent modal maps."""
    grid,streets,lines=item
    w=TEXT_WIDTH
    margin=.12; gap=.15
    mw=(w-2*margin-2*gap)/3; mh=mw*ratio(hex_bounds)
    nw=w*.76; nh=nw*ratio(net_bounds)
    bottom=1.05
    modal_top=bottom+mh
    # Dedicated title and legend rows: no overlapping axes or legends.
    legend_y=modal_top+.66
    net_bottom=legend_y+.49
    h=net_bottom+nh+.51
    fig=plt.figure(figsize=(w,h))
    title=f'A{record["alternative"]}: {record["budget_km"]:.2f} km'
    text_inches(fig,w/2,h-.055,title,ha='center',va='top',fontsize=10)
    panel_heading(fig,w/2,net_bottom+nh+.045,'a','Road-space interventions')
    network_map(ax_inches(fig,(w-nw)/2,net_bottom,nw,nh),grid,streets,lines,a.water_geometry,net_bounds,True)
    zoom_note(fig,w/2,net_bottom-.10,lines,net_bounds)
    network_legend(fig,w/2,legend_y,a.water_geometry,ncol=3)
    for j,(m,label) in enumerate(MODES.items()):
        x=margin+j*(mw+gap)
        col=f'{m}_{METRICS[kind]["suffix"]}'
        hex_map(ax_inches(fig,x,bottom,mw,mh),grid,col,kind,limits,muni,hex_bounds)
        panel_heading(fig,x+mw/2,modal_top+.055,chr(98+j),label,
                      sufficient_shares(record, m))
    heat_legend(fig,kind,limits)
    name=f'F4_A{record["alternative"]}' + ('' if kind=='weighted' else f'_{kind}')
    save(a,fig,name)


def main_pair(a, maps, records, pair, hex_bounds, net_bounds, muni, limits):
    """A1/A3 columns, two zoomed networks and four full-extent bicycle/PT maps."""
    w=TEXT_WIDTH
    margin=.10; colgap=.20; innergap=.12
    cw=(w-2*margin-colgap)/2; nh=cw*ratio(net_bounds)
    mw=(cw-innergap)/2; mh=mw*ratio(hex_bounds)
    bottom=1.05
    modal_top=bottom+mh
    legend_y=modal_top+.66
    net_bottom=legend_y+.49
    h=net_bottom+nh+.51
    fig=plt.figure(figsize=(w,h))
    for j,i in enumerate(pair):
        grid,streets,lines=maps[i-1]
        r=records[i-1]
        x=margin+j*(cw+colgap)
        text_inches(fig,x+cw/2,h-.055,f'A{i}: {r["budget_km"]:.2f} km',
                    ha='center',va='top',fontsize=10)
        panel_heading(fig,x+cw/2,net_bottom+nh+.045,chr(97+j),'Road-space interventions')
        network_map(ax_inches(fig,x,net_bottom,cw,nh),grid,streets,lines,a.water_geometry,net_bounds,False)
        zoom_note(fig,x+cw/2,net_bottom-.10,lines,net_bounds)
        for k,m in enumerate(('bike','pt')):
            xm=x+k*(mw+innergap)
            col=f'{m}_improvement_pp'
            hex_map(ax_inches(fig,xm,bottom,mw,mh),grid,col,'weighted',limits,muni,hex_bounds)
            panel_heading(fig,xm+mw/2,modal_top+.055,f'{chr(97+j)}{k+1}',MODES[m],sufficient_shares(r, m))
    network_legend(fig,w/2,legend_y,a.water_geometry,ncol=3)
    heat_legend(fig,'weighted',limits)
    save(a,fig,'F4_main')


def main():
    a=args()
    a.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
        'mathtext.fontset':'stix','text.usetex':a.usetex,'font.size':8,'axes.titlesize':9,
        'axes.labelsize':9,'legend.fontsize':8,'legend.title_fontsize':8,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
    maps, records, state, pairs=load(a)
    bounds=shared_extent(maps)
    # Optional files can be placed in publication_plots for reproducible default runs.
    extent_file = a.extent_layer or (a.output/'f4_extent.gpkg' if (a.output/'f4_extent.gpkg').is_file() and a.network_extent is None else None)
    require(not (a.network_extent is not None and a.extent_layer is not None),
            'Choose --network-extent or --extent-layer, not both')
    override = a.network_extent
    if extent_file is not None:
        override = read_polygon_layer(extent_file).total_bounds
    net_bounds=intervention_extent(maps,override)
    require(box(*net_bounds).intersects(box(*bounds)), 'Network extent does not intersect the study area')
    water_file = a.water or (a.output/'f4_water.gpkg' if (a.output/'f4_water.gpkg').is_file() else None)
    require(not a.water_layer or water_file is not None, '--water-layer requires a water file')
    a.water_geometry = None
    if water_file is not None:
        water = read_polygon_layer(water_file,a.water_layer)
        a.water_geometry = gpd.clip(water,box(*net_bounds))
        if a.water_geometry.empty:
            print('Warning: supplied water layer does not intersect network extent',flush=True)
    print('Network extent (EPSG:2056):', *net_bounds, flush=True)
    for (_,_,lines),record in zip(maps,records):
        record['network_visible_length_pct']=100*visible_length(lines,net_bounds)/lines.length_m.sum()
    pd.DataFrame(records).to_csv(a.output/'F4_portfolio_summary.csv',index=False)
    muni=boundary(maps[0][0],a.municipalities)
    pair=tuple(a.pair) if a.pair else (1,3)
    require(len(set(pair))==2,'The main figure requires two different alternatives')
    chosen=next(p for p in pairs if {p['alternative_a'],p['alternative_b']}==set(pair))
    print(f'Main figure: A{pair[0]} and A{pair[1]}, Jaccard={chosen["jaccard"]:.6f}',flush=True)
    kinds=['weighted','jobs','local'] if a.appendix_metric=='all' else [a.appendix_metric]
    scales={kind:scale(maps,kind,a.weighted_limit if kind=='weighted' else None)
            for kind in sorted(set(kinds)|{'weighted'})}
    settings=dict(seed=int(state['seed']),strategy=STRATEGY,portfolio_cap=.85,portfolio_size=5,
        crs='EPSG:2056',extent=list(bounds),hexagon_extent=list(bounds),
        intervention_extent=list(net_bounds),
        intervention_extent_rule='QGIS polygon bounds' if extent_file else 'manual override' if a.network_extent else 'Pooled length-weighted 10th–90th percentiles of intervention segment midpoints plus 2.5% padding (minimum 100 m); peripheral interventions may be outside the detail view.',
        extent_file=str(extent_file) if extent_file else None, extent_file_sha256=sha(extent_file) if extent_file else None,
        water_file=str(water_file) if water_file else None, water_sha256=sha(water_file) if water_file else None,
        water_layer=a.water_layer, water_source=a.water_source,
        visible_length_pct={str(r['alternative']):r['network_visible_length_pct'] for r in records},
        main_modes=['bike','pt'],appendix_modes=list(MODES),main_pair=list(pair),main_pair_jaccard=chosen['jaccard'],
        main_pair_rule='A1 and A3 chosen for comparison of high-quality allocations at different intervention lengths' if not a.pair else 'manual override',
        appendix_metrics=kinds, scales=scales,metric_definitions=METRICS,
        modal_heading='Population-weighted percentage of residents at or above the fixed baseline accessibility sufficiency threshold, baseline to verified scenario, per mode. Unattached origins have zero accessible jobs; same population universe as the fitness calculation. Headings rounded to one decimal place; maps still show weighted insufficiency changes.',
        intervention_heading='Total budget-counted intervention length in km (including any interventions outside the displayed urban detail extent).',
        scale_rule='Symmetric asinh colour scale; upper magnitude rounded up from pooled 95th percentile of nonzero inhabited-cell absolute modal changes across all five alternatives and three modes. Linear width is the pooled median constrained to [limit/30, limit/3]. Outliers saturate in colour only; arrows indicate saturation. All scores and exported data remain untransformed.',
        weighted_scale_override=a.weighted_limit, zero_tolerance=TOL,reference=str(a.reference),
        reference_sha256=sha(a.reference),origins_sha256=sha(a.origins),baseline=str(a.baseline),
        verification=str(a.verification),portfolio_csv_sha256=sha(a.members),
        display='Physical MATSim endpoint chords; directional interventions collapsed for display only; all budget records retained in statistics.')
    (a.output/'F4_map_settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    main_pair(a,maps,records,pair,bounds,net_bounds,muni,scales['weighted'])
    for item,r in zip(maps,records):
        grid=item[0]
        pd.DataFrame(grid.drop(columns='geometry')).to_csv(a.output/f'F4_A{r["alternative"]}_hexagons.csv.gz',index=False,compression='gzip')
        for kind in kinds:
            appendix(a,item,r,bounds,net_bounds,muni,kind,scales[kind])


if __name__=='__main__':
    main()
