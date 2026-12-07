#!/usr/bin/env python3
"""Export four miniature vector maps for the graphical abstract.

Run from the thesis repository root:
    python -m results.publication.plot_graphical_abstract_maps

Uses the verified Run 2 portfolio and the saved F4 geographic extent.
No MATSim runs, inference or accessibility calculations are performed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from results.publication import plot_f4 as f4
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from shapely.geometry import box


# Exact source rectangle and crop (PDF points, top-left origin) recovered
# from the A4 panel in Thesis_Joris_Working_Project_v3.pdf, page 11.
# Map coordinates come from the corresponding F4_map_settings.json.
PANEL = (56.1647186, 87.2666931, 298.8251038, 197.4359589)
CROP = (82., 98., 193., 175.)


def crop_extent(full):
    """Convert the existing PDF crop into EPSG:2056 coordinates."""
    x0, y0, x1, y1 = map(float, full)
    l, t, r, b = PANEL
    cl, ct, cr, cb = CROP
    dx, dy = x1-x0, y1-y0
    if dx <= 0 or dy <= 0:
        raise ValueError(f'Invalid F4 extent: {full}')
    if abs((dx/dy)/((r-l)/(b-t))-1) > .002:
        raise ValueError('The F4 settings do not match the aspect ratio of the original figure. '
                         'Use --settings with the original F4_map_settings.json, '
                         'or supply the exact geographic crop with --crop-bounds.')
    return (x0+(cl-l)/(r-l)*dx, y1-(cb-t)/(b-t)*dy,
            x0+(cr-l)/(r-l)*dx, y1-(ct-t)/(b-t)*dy)


def draw_map(path, streets, lines, water, bounds):
    # Render at the final physical size, so widths are in printed points.
    # Preserve the original crop aspect ratio; TikZ fits it into 22 x 15 mm.
    x0, y0, x1, y1 = bounds
    height = 15/25.4
    width = height*(x1-x0)/(y1-y0)
    fig = plt.figure(figsize=(width, height), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])
    if water is not None and not water.empty:
        water.plot(ax=ax, color='#e5eff5', edgecolor='none', zorder=1)
    # Same road geometry and palette as F4; adjust widths for the small map.
    ax.add_collection(LineCollection([list(g.coords) for g in streets.geometry],
                                    colors='#c2c6c9', linewidths=.23, zorder=2))
    if lines is not None:
        display = lines.drop_duplicates(['segment_id', 'intervention_type'])
        ax.add_collection(LineCollection([list(g.coords) for g in display.geometry],
                                        colors='white', linewidths=.95, zorder=3,
                                        capstyle='round'))
        for typ, (_, color) in f4.TYPES.items():
            selected = display.loc[display.intervention_type.eq(typ)]
            if not selected.empty:
                ax.add_collection(LineCollection([list(g.coords) for g in selected.geometry],
                                                colors=color, linewidths=.77, zorder=4,
                                                capstyle='round'))
    f4.frame(ax, bounds, decorate=False)
    fig.savefig(path, facecolor='white', bbox_inches=None, pad_inches=0)
    plt.close(fig)
    print(f'Saved {path}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    publication = f4.BASE.parent/'publication_plots'
    p.add_argument('--run', type=Path, default=f4.BASE/'tt_v3_50km_seed321_fast')
    p.add_argument('--members', type=Path, default=f4.BASE/'analysis_one_stage_portfolios/portfolio_members.csv')
    p.add_argument('--verification', type=Path)
    p.add_argument('--settings', type=Path, default=publication/'f4/F4_map_settings.json')
    p.add_argument('--crop-bounds', nargs=4, type=float, metavar=('XMIN','YMIN','XMAX','YMAX'),
                   help='Optional exact EPSG:2056 crop, bypassing the PDF crop conversion')
    p.add_argument('--water', type=Path, help='Override the saved F4 water polygon file')
    p.add_argument('--water-layer', help='Override the saved water layer name')
    p.add_argument('--output', type=Path, default=publication/'graphical_abstract_maps')
    a = p.parse_args()

    settings = f4.read_json(a.settings)
    state = f4.read_json(a.run/'optimization_state.json')
    if int(settings['seed']) != int(state['seed']) or settings['crs'] != 'EPSG:2056':
        raise ValueError('F4 settings and selected GA run do not match')
    bounds = tuple(a.crop_bounds) if a.crop_bounds else crop_extent(settings['intervention_extent'])
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError(f'Invalid crop: {bounds}')
    print('Graphical abstract extent (EPSG:2056):', *bounds, flush=True)

    # Reuse F4's verified portfolio selection, rather than choosing new candidates.
    portfolio = f4.select(a, state)
    a.baseline = Path(state['baseline'])
    verification = a.verification or a.run/'verification'
    water_path = a.water or settings.get('water_file')
    if not water_path:
        raise ValueError('Original maps include water. Supply --water with the F4 water polygon file.')
    water_layer = a.water_layer or settings.get('water_layer')
    water = f4.read_polygon_layer(Path(water_path), water_layer)
    water = water.loc[water.intersects(box(*bounds))].copy()
    if water.empty:
        raise ValueError('Water layer does not intersect the crop; check the F4 extent and water source.')

    a.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for i in (3, 4, 5):
        row = portfolio.loc[portfolio.selection_order.eq(i)].iloc[0]
        source = verification/row.scenario
        scenario = f4.read_json(source/'scenario.json')
        if scenario['config_hash'] != row.config_hash:
            raise ValueError(f'Scenario hash mismatch: {source}')
        records = f4.read_json(source/'interventions.json')
        if f4.keys(records) != f4.keys(state['archive'][row.config_hash]['interventions']):
            raise ValueError(f'Intervention set differs from archive: {source}')
        streets, lines, budget = f4.physical_streets(a, source, a.run)
        visible = 100*f4.visible_length(lines, bounds)/budget
        if visible <= 0:
            raise ValueError(f'A{i} has no interventions in the crop')
        results[i] = (streets, lines)
        print(f'A{i}: {row.scenario}; {visible:.1f}% of intervention length shown', flush=True)

    draw_map(a.output/'map_baseline.pdf', results[3][0], None, water, bounds)
    for i, (streets, lines) in results.items():
        draw_map(a.output/f'map_a{i}.pdf', streets, lines, water, bounds)
    (a.output/'map_extent.json').write_text(json.dumps({
        'crs': 'EPSG:2056', 'bounds': list(bounds),
        'source_settings': str(a.settings), 'alternatives': [3, 4, 5],
        'scenarios': {f'A{i}': str(portfolio.loc[portfolio.selection_order.eq(i), 'scenario'].iloc[0])
                      for i in results},
    }, indent=2)+'\n')


if __name__ == '__main__':
    main()
