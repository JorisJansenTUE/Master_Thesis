"""43-input representation: no duplicated raw capacity/speed encoder channels."""
from __future__ import annotations
import gzip
import xml.etree.ElementTree as ET
from pathlib import Path
import hashlib
import numpy as np
import torch
from gnn_surrogate.dual_peak.prepare import nodes_for

# AM travel time is the last original static column; PM TT is in x_baseline.
PERIOD_NAMES = ('signed_log_delay', 'log_tt_over_freeflow',
                'log_road_flow_capacity_proxy', 'prev_cars', 'prev_trucks', 'prev_buses')
BASELINE_NAMES = ('am_cars','am_trucks','am_bikes','am_buses',
                  'pm_cars','pm_trucks','pm_bikes','pm_buses','pm_tt_scaled') + tuple(
                      f'{period}_{name}' for period in ('am','pm') for name in PERIOD_NAMES)
BASELINE_DIM = len(BASELINE_NAMES)
EXTRA_DYNAMIC_NAMES = ('am_log_intervention_capacity_pressure',
                       'pm_log_intervention_capacity_pressure',
                       'relative_downstream_capacity_change')
FEATURE_VERSION = 'dual_peak_compact_43_v1'
AM_EXTRA = slice(9, 9+len(PERIOD_NAMES))
PM_EXTRA = slice(9+len(PERIOD_NAMES), BASELINE_DIM)
CAPACITY_FLOOR = 1.0  # effective vehicles/hour; also gives a finite closure pressure


def capacity_settings(baseline):
    """Convert network capacities per capacity period to QSim vehicles/hour."""
    baseline = Path(baseline)
    config = ET.parse(baseline/'base_config.xml').getroot()
    factors = [float(p.attrib['value']) for m in config.findall('module')
               if m.get('name','').lower() == 'qsim' for p in m.findall('param')
               if p.get('name','').lower() == 'flowcapacityfactor']
    if len(factors)!=1 or not np.isfinite(factors[0]) or factors[0]<=0:
        raise ValueError('Expected exactly one positive QSim flowCapacityFactor in baseline base_config.xml')
    with gzip.open(baseline/'network.xml.gz','rb') as f:
        links = next((e for _,e in ET.iterparse(f,events=('start',)) if e.tag=='links'),None)
        if links is None: raise ValueError('Missing network links element')
        period = links.get('capperiod','01:00:00')
    parts = period.split(':')
    if len(parts)==3:
        sec = float(parts[0])*3600+float(parts[1])*60+float(parts[2])
    elif len(parts)==1:
        sec=float(parts[0])
    else: raise ValueError(f'Unsupported capperiod: {period}')
    if not np.isfinite(sec) or sec<=0: raise ValueError(f'Invalid capperiod: {period}')
    return dict(flow_capacity_factor=factors[0],capacity_period_s=sec,
                hourly_capacity_multiplier=factors[0]*3600/sec)


def fixed_features(root, folder, meta, old_baseline, edges):
    root,folder=Path(root),Path(folder)
    nodes=nodes_for(root); n=len(nodes)
    if not np.array_equal(nodes.node_id.to_numpy(),np.arange(n)):
        raise ValueError('Dual node ordering mismatch')
    capinfo=capacity_settings(meta['baseline'])
    cap=nodes.baseline_car_capacity.to_numpy(dtype=np.float64)*capinfo['hourly_capacity_multiplier']
    road=nodes.baseline_allows_car.to_numpy()==1
    if not np.isfinite(cap).all() or np.any(cap<0) or np.any((cap>0)!=road):
        raise ValueError('Invalid car capacity in dual nodes')
    with np.load(root/'gnn_inputs/fixed_inputs.npz',allow_pickle=False) as z:
        flows=z['baseline_hourly_raw'].astype(np.float64)
    if flows.shape[0]!=n or flows.shape[-1]!=4 or np.any(flows<0) or not np.isfinite(flows).all():
        raise ValueError('Invalid baseline modal flow array')
    if meta['hours']!=[8,18] or old_baseline.shape!=(n,9):
        raise ValueError('Expected original AM/PM inputs and 08:00/18:00 peaks')
    src,dst=edges.numpy()
    # Potential baseline road transitions, not actual turning flows; exclude reversals.
    u=nodes.from_node.to_numpy(); v=nodes.to_node.to_numpy()
    keep=road[src]&road[dst]&(u[src]!=v[dst])&(u[src]!=v[src])&(u[dst]!=v[dst])
    src,dst=src[keep],dst[keep]
    blocks=[old_baseline.numpy()]
    road_flows=[]
    for t,path in zip(meta['hours'],(root/'gnn_static/baseline_tt.npz',folder/'baseline_pm.npz')):
        if not 1<=t<flows.shape[1]: raise ValueError('Missing preceding hour')
        with np.load(path,allow_pickle=False) as z:
            tt=z['baseline_tt_s'][:,0].astype(np.float64); ff=z['baseline_freeflow_s'][:,0].astype(np.float64)
            present=z['present_mask'][:,0].astype(bool)
        if not np.array_equal(road,present) or np.any(tt[road]<=0) or np.any(ff[road]<=0):
            raise ValueError('Baseline travel-time/road eligibility mismatch')
        delay=np.where(road,tt-ff,0)
        ratio=np.zeros(n);ratio[road]=np.log(tt[road]/ff[road])
        q=np.where(road,flows[:,t,:2].sum(axis=-1),0.)
        road_flows.append(q)
        utilization=q/np.maximum(cap,CAPACITY_FLOOR)
        blocks.append(np.column_stack((np.sign(delay)*np.log1p(np.abs(delay)),ratio,
            np.log1p(utilization), np.log1p(flows[:,t-1,[0,1,3]]))))
    x=np.ascontiguousarray(np.column_stack(blocks),dtype=np.float32)
    if x.shape!=(n,BASELINE_DIM) or not np.isfinite(x).all(): raise ValueError('Invalid compact fixed features')
    road_edges=np.ascontiguousarray(np.stack((src,dst)),dtype=np.int64)
    # Arithmetic context only. These three channels are NOT fed to the encoder or heads.
    context=np.ascontiguousarray(np.column_stack((cap,*road_flows)),dtype=np.float32)
    if not np.isfinite(context).all(): raise ValueError('Invalid capacity context')
    signature=hashlib.sha256(x.tobytes()+road_edges.tobytes()+context.tobytes()).hexdigest()
    return torch.from_numpy(x), torch.from_numpy(road_edges), torch.from_numpy(context), dict(version=FEATURE_VERSION,
        baseline_names=list(BASELINE_NAMES), extra_dynamic_names=list(EXTRA_DYNAMIC_NAMES),
        capacity=capinfo, capacity_floor_veh_h=CAPACITY_FLOOR,
        capacity_pressure='baseline_car_truck_flow_over_max_scenario_capacity_1',
        downstream_change='relative_change_of_summed_baseline_car_successor_capacity',
        input_dim=43, fixed_sha256=signature)


def scenario_features(x_dynamic, road_edges, capacity_context):
    """Three scenario-dependent features; inputs can be [N,9] or [B,N,9].

    Closed baseline roads with positive flow use a finite capacity floor rather
    than the misleading zero-pressure convention. No scenario-observed flows.
    """
    single=x_dynamic.ndim==2
    x=x_dynamic.unsqueeze(0) if single else x_dynamic
    if x.ndim!=3 or x.shape[-1]!=9 or capacity_context.shape!=(x.shape[1],3):
        raise ValueError('Unexpected compact scenario feature dimensions')
    base_cap,q_am,q_pm=capacity_context.unbind(-1)
    cap=base_cap*(1+x[...,4]).clamp_min(0)
    # Explicitly respect loss of car access. New car directions are outside the
    # original dataset's baseline-relative capacity representation.
    cap=torch.where(x[...,6]<0,0.,cap)
    denom=cap.clamp_min(CAPACITY_FLOOR)
    pressure_am=torch.log1p(q_am/denom)
    pressure_pm=torch.log1p(q_pm/denom)
    src,dst=road_edges
    base_down=torch.zeros_like(base_cap).index_add(0,src,base_cap[dst])
    scenario_down=torch.zeros_like(cap).index_add(1,src,cap[:,dst])
    # No downstream baseline road capacity: no relative change is defined; use zero.
    # clamp_min only prevents division by zero, not a physical 1 veh/h floor here.
    change=torch.where(base_down>0,(scenario_down-base_down)/base_down.clamp_min(torch.finfo(cap.dtype).tiny),0.)
    extra=torch.stack((pressure_am,pressure_pm,change),dim=-1)
    return extra.squeeze(0) if single else extra
