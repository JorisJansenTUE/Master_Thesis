#!/usr/bin/env python3
"""Compact vector study-area figure, using the same baseline streets as F4.

Run from the repository root:
  python -m results.publication.plot_study_area --study-area PATH --municipalities PATH

No simulations, accessibility calculations or surrogate inference are performed.
All coordinates are converted to Swiss LV95 (EPSG:2056). The study-area
polygon is supplied explicitly to avoid confusing it with the F4 zoom extent.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
from shapely.geometry import LineString, box
from shapely.ops import unary_union

ROOT = Path.home() / 'locarno_ETH_Model'
CRS = 'EPSG:2056'
COLORS = dict(area='#174d80', municipality='#777e84', street='#c2c6c9', water='#e5eff5')


def polygons(path, layer=None):
    g = gpd.read_file(path, **({'layer': layer} if layer else {}))
    if g.crs is None:
        raise ValueError(f'Missing CRS: {path}')
    g = g.to_crs(CRS)
    g = g.loc[g.geometry.notna() & ~g.geometry.is_empty].copy()
    if g.empty or not g.geom_type.isin(['Polygon', 'MultiPolygon']).all():
        raise ValueError(f'Expected a nonempty polygon layer: {path}')
    if not g.is_valid.all():
        raise ValueError(f'Invalid geometries: {path}; repair the vector layer first.')
    return g


def physical_streets(network, index):
    # Same physical segment IDs and endpoint chords as plot_f4.physical_streets.
    seg = pd.read_csv(index, dtype={'segment_id': str, 'node_a': str, 'node_b': str})
    if not seg.segment_id.is_unique:
        raise ValueError(f'Duplicate physical street IDs: {index}')
    opener = gzip.open if str(network).endswith('.gz') else open
    with opener(network, 'rb') as f:
        root = ET.parse(f).getroot()
    nodes = {n.get('id'): (float(n.get('x')), float(n.get('y'))) for n in root.findall('.//node')}
    if not set(seg.node_a).union(seg.node_b).issubset(nodes):
        raise ValueError('Street index and baseline network do not match.')
    return gpd.GeoSeries([LineString([nodes[r.node_a], nodes[r.node_b]])
                          for r in seg.itertuples()], crs=CRS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-area', type=Path, required=True, help='Original unbuffered REV study-area polygon')
    p.add_argument('--study-layer', help='Optional layer name for the study-area file')
    p.add_argument('--municipalities', type=Path, required=True, help='Municipality polygons')
    p.add_argument('--municipality-layer', help='Default for swissBOUNDARIES3D.gpkg: tlm_hoheitsgebiet')
    p.add_argument('--water', type=Path, help='Override water file recorded in F4 settings')
    p.add_argument('--water-layer')
    p.add_argument('--settings', type=Path, default=ROOT/'publication_plots'/'f4/F4_map_settings.json')
    p.add_argument('--run', type=Path, default=ROOT/'GA_surrogate'/'tt_v3_50km_seed321_fast')
    p.add_argument('--network', type=Path, help='Override baseline MATSim network.xml.gz')
    p.add_argument('--street-index', type=Path, help='Override street_segments.csv.gz')
    p.add_argument('--output', type=Path, default=ROOT/'publication_plots')
    p.add_argument('--width-mm', type=float, default=88.6, help='Final figure width, default one IEEE column')
    p.add_argument('--padding', type=float, default=.045, help='Relative padding around study boundary')
    p.add_argument('--simplify-m', type=float, default=0., help='Optional display-only geometry simplification in metres')
    a = p.parse_args()
    if a.width_mm <= 0 or a.padding < 0 or a.simplify_m < 0:
        p.error('Width must be positive; padding and simplification must be nonnegative.')

    area = unary_union(polygons(a.study_area, a.study_layer).geometry)
    if area.is_empty or area.area <= 0:
        raise ValueError('Empty study area.')
    mlayer = a.municipality_layer
    if mlayer is None and a.municipalities.stem.lower() == 'swissboundaries3d':
        mlayer = 'tlm_hoheitsgebiet'
    muni = polygons(a.municipalities, mlayer)
    muni = muni.loc[muni.intersects(area)].copy()
    if muni.empty:
        raise ValueError('No municipalities intersect the study area.')
    # Take original boundaries BEFORE clipping, to avoid creating artificial
    # municipality borders along the edge of the study area.
    municipal_lines = unary_union(muni.boundary).intersection(area)

    if a.network is None:
        state = json.loads((a.run/'optimization_state.json').read_text())
        network = Path(state['baseline'])/'network.xml.gz'
    else:
        network = a.network
    index = a.street_index or a.run/'street_segments.csv.gz'
    streets = physical_streets(network, index)
    streets = streets.loc[streets.intersects(area)].intersection(area)
    if streets.empty:
        raise ValueError('Baseline streets do not intersect study area; verify CRS and boundary.')

    x0, y0, x1, y1 = area.bounds
    dx, dy = x1-x0, y1-y0
    pad = max(100., a.padding*max(dx,dy))
    bounds = (x0-pad,y0-pad,x1+pad,y1+pad)
    viewport = box(*bounds)
    water_path, water_layer = a.water, a.water_layer
    if water_path is None:
        settings = json.loads(a.settings.read_text())
        if not settings.get('water_file'):
            raise ValueError('F4 settings contain no water file. Supply --water.')
        water_path = Path(settings['water_file'])
        water_layer = water_layer or settings.get('water_layer')
    water = polygons(water_path, water_layer)
    water = water.loc[water.intersects(viewport)].copy()
    if water.empty:
        raise ValueError('No water intersects map extent; verify the source and CRS.')
    water = gpd.clip(water, viewport, keep_geom_type=True)
    if a.simplify_m:
        # Display only, not the boundary used for spatial selection or extent.
        area = area.simplify(a.simplify_m, preserve_topology=True)
        municipal_lines = municipal_lines.simplify(a.simplify_m, preserve_topology=True)
        water.geometry = water.simplify(a.simplify_m, preserve_topology=True)

    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
                         'font.size':8,'pdf.fonttype':42,'ps.fonttype':42,
                         'svg.fonttype':'none','pdf.compression':9})
    # Use the actual extent aspect ratio instead of a square page; reserve a
    # fixed small strip for the legend, with no external whitespace.
    w = a.width_mm/25.4
    mapw = w-.10
    map_h = mapw*(bounds[3]-bounds[1])/(bounds[2]-bounds[0])
    legend_h = .42
    h = map_h+legend_h+.08
    fig = plt.figure(figsize=(w,h),facecolor='white')
    ax = fig.add_axes([.05/w,legend_h/h,mapw/w,map_h/h])
    water.plot(ax=ax,color=COLORS['water'],edgecolor='none',zorder=1)
    streets.loc[~streets.is_empty].plot(ax=ax,color=COLORS['street'],linewidth=.27,zorder=2)
    if not municipal_lines.is_empty:
        gpd.GeoSeries([municipal_lines],crs=CRS).plot(ax=ax,color=COLORS['municipality'],
            linewidth=.55,linestyle=(0,(3,2)),zorder=3)
    gpd.GeoSeries([area.boundary],crs=CRS).plot(ax=ax,color=COLORS['area'],linewidth=.95,zorder=4)
    ax.set(xlim=(bounds[0],bounds[2]),ylim=(bounds[1],bounds[3]),aspect='equal')
    ax.set_axis_off()

    # Put the small map furniture in a separate strip, so it cannot hide roads.
    legend = [Line2D([0],[0],color=COLORS['area'],lw=.95,label='Study area'),
              Line2D([0],[0],color=COLORS['municipality'],lw=.55,ls=(0,(3,2)),label='Municipality boundary'),
              Line2D([0],[0],color=COLORS['street'],lw=.8,label='Street network'),
              Patch(facecolor=COLORS['water'],edgecolor='none',label='Water')]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.43,.015/h),ncol=2,
               frameon=False,fontsize=7.5,handlelength=1.6,columnspacing=.8,
               handletextpad=.45,borderpad=0,labelspacing=.32)
    # North and scale are placed to the right of the legend, at map scale.
    xspan = bounds[2]-bounds[0]
    length = max((v for v in (100,200,500,1000,2000,5000) if v <= .13*xspan),default=100)
    # The bar is drawn in figure units corresponding to the map's metric scale.
    scale_w = length/xspan*mapw/w
    x = .87; y = .095/h
    fig.add_artist(Line2D([x-scale_w/2,x+scale_w/2],[y,y],transform=fig.transFigure,color='black',lw=.8,solid_capstyle='butt'))
    fig.text(x,y+.045/h,f'{length/1000:g} km' if length>=1000 else f'{length} m',ha='center',va='bottom',fontsize=7)
    ax.annotate('N',xy=(.97,.98),xytext=(.97,.86),xycoords='axes fraction',ha='center',va='center',fontsize=8,
                arrowprops=dict(arrowstyle='-|>',lw=.7,color='black'),zorder=5)

    a.output.mkdir(parents=True,exist_ok=True)
    for suffix in ('pdf','png'):
        path = a.output/f'study_area_figure.{suffix}'
        fig.savefig(path,dpi=600,facecolor='white',pad_inches=0)
        print(f'Saved {path}')
    plt.close(fig)
    (a.output/'study_area_settings.json').write_text(json.dumps({
        'crs': CRS,'bounds': list(bounds),'study_area':str(a.study_area),
        'study_layer':a.study_layer,'municipalities':str(a.municipalities),
        'municipality_layer':mlayer,'network':str(network),'street_index':str(index),
        'water':str(water_path),'water_layer':water_layer,'width_mm':a.width_mm,
        'height_mm':25.4*h,'simplify_m':a.simplify_m},indent=2)+'\n')
    print(f'Figure dimensions: {a.width_mm:.1f} x {25.4*h:.1f} mm')
    print(f'Extent ({CRS}): {bounds}')
    if 'name' in muni:
        print('Intersecting municipalities:', ', '.join(sorted(set(muni['name'].dropna().astype(str)))))


if __name__ == '__main__':
    main()
