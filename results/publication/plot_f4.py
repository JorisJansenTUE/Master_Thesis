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
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from shapely.geometry import LineString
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
    p.add_argument('--output', type=Path, default=BASE.parent/'publication_plots'/'f4')
    p.add_argument('--formats', nargs='+', choices=['pdf', 'svg', 'png'], default=['pdf', 'svg', 'png'])
    p.add_argument('--appendix-metric', choices=['weighted','jobs','local','all'], default='weighted',
                   help='Weighted insufficiency by default; optional job gains or local insufficiency maps')
    p.add_argument('--pair', nargs=2, type=int, choices=range(1,6), metavar=('A','B'),
                   help='Override the automatically selected least-similar pair of alternatives')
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
    return maps, records, state, pairs


def shared_extent(maps):
    """
    Shared focused extent for publication maps:
    use intervention geometries as the anchor, then add a modest buffer.
    This avoids showing large empty peripheral areas.
    """
    line_bounds = np.asarray([lines.total_bounds for _, _, lines in maps])
    lo = line_bounds[:, :2].min(axis=0)
    hi = line_bounds[:, 2:].max(axis=0)

    dx, dy = hi[0] - lo[0], hi[1] - lo[1]

    # smaller padding than before
    pad_x = max(0.08 * dx, 600)
    pad_y = max(0.08 * dy, 600)

    x0, y0, x1, y1 = lo[0] - pad_x, lo[1] - pad_y, hi[0] + pad_x, hi[1] + pad_y

    return (x0, y0, x1, y1)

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
    gpd.GeoSeries([study_area(grid)], crs=grid.crs).plot(ax=ax, color='#f6f6f6', lw=0,zorder=1)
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


def save(a, fig, stem):
    for ext in a.formats:
        fig.savefig(a.output/f'{stem}.{ext}', dpi=600, facecolor='white')
    plt.close(fig)
    print(f'Saved {stem}', flush=True)



# Use one shared signed scale for the weighted maps (all modes and totals,
# all five alternatives). Display 0.001 pp rather than tiny decimals in pp.
# Robust clipping affects colour only; all numeric summaries retain full values.
METRICS = {
    'weighted': dict(factor=1000., label='Change in accessibility insufficiency contribution [0.001 pp]', 
                 worse='Higher insufficiency', better='Lower insufficiency', suffix='improvement_pp'),
    'jobs': dict(factor=1., label='Change in jobs reachable within 20 min [jobs]',
                 worse='Fewer jobs', better='More jobs', suffix='jobs_change'),
    'local': dict(factor=100., label='Local reduction in insufficiency [pp]',
                  worse='More insufficiency', better='Less insufficiency', suffix='local_improvement'),
}


def metric_cols(kind):
    cols = [f'{m}_{METRICS[kind]["suffix"]}' for m in MODES]
    return cols + (['total_improvement_pp'] if kind == 'weighted' else [])


def nice_ceiling(v):
    """
    Round up to a readable number, but with finer steps than
    1, 2, 2.5, 5, 10 so we avoid jumping too quickly to 100.
    """
    power = 10.0 ** np.floor(np.log10(v))
    for k in (1, 1.5, 2, 3, 4, 5, 6, 8, 10):
        if k * power >= v:
            return float(k * power)
    return float(10 * power)


def scale(maps, kind, override=None):
    factor = METRICS[kind]['factor']
    vals = np.concatenate([g.loc[g.population > 0, c].to_numpy(float)*factor
                           for g, _, _ in maps for c in metric_cols(kind)])
    require(np.isfinite(vals).all(), f'Non-finite {kind} map values')
    nonzero = np.abs(vals[np.abs(vals) > TOL*factor])
    raw = float(np.quantile(nonzero, .95)) if len(nonzero) else 0.
    limit = float(override) if override is not None else nice_ceiling(raw) if raw > 0 else 1.
    require(np.isfinite(limit) and limit > 0, 'Colour limit must be finite and positive')
    if kind == 'jobs' and override is None:
        limit = max(2., limit)
    below, above = int((vals < -limit).sum()), int((vals > limit).sum())
    extend = 'both' if below and above else 'min' if below else 'max' if above else 'neither'
    return dict(limit=limit, percentile98_nonzero=raw, below=below, above=above,
                extend=extend, min=float(vals.min()) if len(vals) else 0.,
                max=float(vals.max()) if len(vals) else 0.)


def hex_map(ax, grid, col, kind, limits, muni, bounds, decorate=False):
    values = grid[col].to_numpy(float)*METRICS[kind]['factor']
    values[np.abs(values) <= TOL*METRICS[kind]['factor']] = 0.
    norm = Normalize(-limits['limit'], limits['limit'], clip=True)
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


def intervention_handles(muni):
    handles = [Line2D([0],[0], color=c, lw=1.8, label=l) for l,c in TYPES.values()]
    handles.append(Line2D([0],[0], color='#c2c6c9', lw=1., label='Other streets'))
    if muni is not None:
        handles.append(Line2D([0],[0],color='#8b9196',lw=.7,ls=':',label='Municipality boundary'))
    return handles


def network_legend(fig, x, y, muni, ncol=1):
    fw,fh = fig.get_size_inches()
    fig.legend(handles=intervention_handles(muni), loc='center',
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
    ticks=np.linspace(-lim,lim,5)
    sm=ScalarMappable(norm=Normalize(-lim,lim),cmap=CHANGE_CMAP)
    cb=fig.colorbar(sm,cax=cbax,orientation='horizontal',ticks=ticks,extend=limits['extend'])
    cb.set_ticklabels([tick_label(t,kind) for t in ticks])
    cb.ax.tick_params(labelsize=8, length=2, pad=2)
    cb.outline.set_linewidth(.5)
    met=METRICS[kind]
    text_inches(fig,w/2,.84,met['label'],ha='center',va='center',fontsize=8)
    text_inches(fig,x,.66,met['worse'],ha='left',va='center',fontsize=8,color='#9b410b')
    text_inches(fig,w/2,.66,'No change',ha='center',va='center',fontsize=8)
    text_inches(fig,x+bw,.66,met['better'],ha='right',va='center',fontsize=8,color='#174d80')
    fig.legend(handles=[Patch(facecolor=NO_RESIDENTS,edgecolor='#a0a5a9',linewidth=.5,label='No residents')],
               loc='center',bbox_to_anchor=(.5,.075/h),frameon=False,
               handlelength=1.1,handletextpad=.4,borderpad=0.)


def appendix(a, item, record, bounds, muni, kind, limits):
    """One alternative: one large intervention map, three smaller modal maps."""
    grid,streets,lines=item
    w=TEXT_WIDTH
    ratio=(bounds[3]-bounds[1])/(bounds[2]-bounds[0])
    margin=.12; gap=.10
    mw=(w-2*margin-2*gap)/3
    mh=mw*ratio
    nw=w*.68
    nh=nw*ratio
    bottom=1.04
    # Legend at the right of the large network map; never overlays geography.
    net_bottom=bottom+mh+.48
    h=net_bottom+nh+.55
    fig=plt.figure(figsize=(w,h))
    title=f'A{record["alternative"]}: {record["budget_km"]:.2f} km, {record["gain_pp"]:+.3f} pp fitness gain'
    text_inches(fig,w/2,h-.08,title,ha='center',va='top',fontsize=10)
    text_inches(fig,margin+nw/2,net_bottom+nh+.07,'(a) Road-space interventions',ha='center',va='bottom',fontsize=9)
    ax=ax_inches(fig,margin,net_bottom,nw,nh)
    network_map(ax,grid,streets,lines,muni,bounds,True)
    network_legend(fig,(margin+nw+w)/2,net_bottom+nh/2,muni)
    for j,(m,label) in enumerate(MODES.items()):
        x=margin+j*(mw+gap)
        ax=ax_inches(fig,x,bottom,mw,mh)
        col=f'{m}_{METRICS[kind]["suffix"]}'
        hex_map(ax,grid,col,kind,limits,muni,bounds,False)
        heading=f'({chr(98+j)}) {label}'
        if kind == 'weighted':
            heading+=f' ({grid[col].sum():+.3f} pp)'
        text_inches(fig,x+mw/2,bottom+mh+.08,heading,ha='center',va='bottom',fontsize=8.5)
    heat_legend(fig,kind,limits)
    name=f'F4_A{record["alternative"]}' + ('' if kind=='weighted' else f'_{kind}')
    save(a,fig,name)


def main_pair(a, maps, records, pair, bounds, muni, limits):
    """
    Thesis figure:
    two alternatives side by side (A1 vs A3 by default),
    each with one intervention map on top and three modal panels below.
    """
    w = TEXT_WIDTH
    ratio = (bounds[3] - bounds[1]) / (bounds[2] - bounds[0])

    outer_margin = 0.10
    between_cols = 0.18
    inner_gap = 0.08

    col_w = (w - 2 * outer_margin - between_cols) / 2
    map_w = col_w
    map_h = map_w * ratio

    modal_w = (col_w - 2 * inner_gap) / 3
    modal_h = modal_w * ratio

    bottom = 1.10
    top_map_bottom = bottom + modal_h + 0.58
    h = top_map_bottom + map_h + 0.70

    fig = plt.figure(figsize=(w, h))

    for j, i in enumerate(pair):
        grid, streets, lines = maps[i - 1]
        r = records[i - 1]
        x0 = outer_margin + j * (col_w + between_cols)

        # Column title
        text_inches(
            fig, x0 + col_w / 2, h - 0.06,
            f'Alternative A{i} — {r["budget_km"]:.2f} km, {r["gain_pp"]:+.3f} pp',
            ha='center', va='top', fontsize=10
        )

        # Top intervention map
        text_inches(
            fig, x0 + col_w / 2, top_map_bottom + map_h + 0.06,
            '(a) Road-space interventions' if j == 0 else '(e) Road-space interventions',
            ha='center', va='bottom', fontsize=9
        )
        ax_top = ax_inches(fig, x0, top_map_bottom, map_w, map_h)
        network_map(ax_top, grid, streets, lines, muni, bounds, j == 0)

        # Bottom modal panels
        labels = [('car', 'Car'), ('bike', 'Bicycle'), ('pt', 'Public transport')]
        letters_left = ['b', 'c', 'd']
        letters_right = ['f', 'g', 'h']
        letters = letters_left if j == 0 else letters_right

        for k, (m, label) in enumerate(labels):
            xm = x0 + k * (modal_w + inner_gap)
            ax = ax_inches(fig, xm, bottom, modal_w, modal_h)
            col = f'{m}_improvement_pp'
            hex_map(ax, grid, col, 'weighted', limits, muni, bounds, False)

            contrib = float(grid[col].sum())
            text_inches(
                fig, xm + modal_w / 2, bottom + modal_h + 0.07,
                f'({letters[k]}) {label} ({contrib:+.3f} pp)',
                ha='center', va='bottom', fontsize=8.5
            )

    network_legend(fig, w / 2, bottom + modal_h + 0.62, muni, ncol=3)
    heat_legend(fig, 'weighted', limits)
    save(a, fig, 'F4_main')

def main():
    a=args()
    a.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
        'mathtext.fontset':'stix','text.usetex':a.usetex,'font.size':8,'axes.titlesize':9,
        'axes.labelsize':9,'legend.fontsize':8,'legend.title_fontsize':8,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
    maps, records, state, pairs=load(a)
    bounds=shared_extent(maps)
    muni=boundary(maps[0][0],a.municipalities)
    pair = tuple(a.pair) if a.pair else (1, 3)
    require(len(set(pair)) == 2, 'The main figure requires two different alternatives')
    chosen = next(p for p in pairs if {p['alternative_a'], p['alternative_b']} == set(pair))
    print(f'Main figure: A{pair[0]} and A{pair[1]}, Jaccard={chosen["jaccard"]:.6f}', flush=True)
    kinds=['weighted','jobs','local'] if a.appendix_metric=='all' else [a.appendix_metric]
    scales={kind:scale(maps,kind,a.weighted_limit if kind=='weighted' else None)
            for kind in sorted(set(kinds)|{'weighted'})}
    settings=dict(seed=int(state['seed']),strategy=STRATEGY,portfolio_cap=.85,portfolio_size=5,
        crs='EPSG:2056',extent=list(bounds),main_pair=list(pair),main_pair_jaccard=chosen['jaccard'],
        main_pair_rule='minimum exact-intervention Jaccard among the five verified alternatives' if not a.pair else 'manual override',
        appendix_metrics=kinds, scales=scales,metric_definitions=METRICS,
        scale_rule='Symmetric linear colour scale; upper magnitude rounded up from pooled 98th percentile of nonzero inhabited-cell absolute changes. Weighted scale pools all modes and aggregate across all five alternatives. Outliers saturate in colour only; arrows indicate saturation.',
        weighted_scale_override=a.weighted_limit, zero_tolerance=TOL,reference=str(a.reference),
        reference_sha256=sha(a.reference),origins_sha256=sha(a.origins),baseline=str(a.baseline),
        verification=str(a.verification),portfolio_csv_sha256=sha(a.members),
        display='Physical MATSim endpoint chords; directional interventions collapsed for display only; all budget records retained in statistics.')
    (a.output/'F4_map_settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    main_pair(a,maps,records,pair,bounds,muni,scales['weighted'])
    for item,r in zip(maps,records):
        grid=item[0]
        pd.DataFrame(grid.drop(columns='geometry')).to_csv(a.output/f'F4_A{r["alternative"]}_hexagons.csv.gz',index=False,compression='gzip')
        for kind in kinds:
            appendix(a,item,r,bounds,muni,kind,scales[kind])


if __name__=='__main__':
    main()
