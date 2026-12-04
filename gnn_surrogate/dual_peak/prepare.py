"""Extract only PM delay targets from original source manifests; no dataset copy."""
from __future__ import annotations
import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from gnn_surrogate.preprocessing.targets.target_tensors import build_baseline_travel_times, build_delta_targets
from gnn_surrogate.preprocessing.static.input_tensors import select_static_features
from gnn_surrogate.direct_accessibility.common import check_external_fixed, validate_external_source_baselines
from .common import VERSION, read, write, sha, records, fingerprint, dataset_identity, safe_new_root


def nodes_for(root):
    return pd.read_csv(root/'gnn_static/dual_nodes.csv.gz', dtype={k:str for k in ('segment_id','from_node','to_node','baseline_link_ids')})


def baseline_data(root, baseline):
    prov = read(root/'fixed_provenance.json')
    for key, file in [('baseline_network_sha256','network.xml.gz'),('baseline_linkstats_sha256','targets/linkstats.txt.gz'),('baseline_flows_sha256','targets/output_detailed_link_statistics.csv.gz')]:
        if sha(baseline/file) != prov[key]:
            raise ValueError(f'Baseline differs from v3: {file}')
    if read(baseline/'interventions.json') != []:
        raise ValueError('Not an unmodified baseline')
    nodes = nodes_for(root)
    with np.load(root/'gnn_static/baseline_tt.npz',allow_pickle=False) as z:
        am = int(z['hour']); expected = [z[k] for k in ('baseline_tt_s','present_mask','baseline_freeflow_s')]
    actual = build_baseline_travel_times(nodes,baseline,am)
    if am != 8 or any(not np.array_equal(a,b) for a,b in zip(actual,expected)):
        raise ValueError('AM baseline mismatch')
    with np.load(root/'gnn_inputs/fixed_inputs.npz',allow_pickle=False) as z:
        flows = z['baseline_hourly_raw']
    return nodes, am, expected, flows


def inspect(root, baseline):
    nodes, am, _, flows = baseline_data(root,baseline)
    print('hour  cars  trucks  bikes  buses  mean_road_delay_s  car_flow_weighted_delay_s')
    for hour in range(24):
        try:
            tt,mask,ff = build_baseline_travel_times(nodes,baseline,hour)
        except ValueError as exc:
            print(f'{hour:02d}:00 unavailable: {exc}',flush=True)
            continue
        delay = np.maximum(0,tt[:,0]-ff[:,0]); m=mask[:,0]; counts=flows[:,hour,:]
        weight=counts[m,0]
        weighted=np.average(delay[m],weights=weight) if weight.sum()>0 else 0.
        print(f'{hour:02d}:00  '+ '  '.join(f'{v:.0f}' for v in counts.sum(axis=0)) + f'  {delay[m].mean():.3f}  {weighted:.3f}',flush=True)


_CTX = None

def init(root,nodes,ref,hour):
    global _CTX
    _CTX=(root,nodes,ref,hour)


def extract(task):
    i,r=task; root,nodes,ref,hour=_CTX
    sid=r['scenario']; source=Path(r['source'])
    if source.name!=sid or read(source/'scenario.json')['id']!=sid or fingerprint(source)!=r['fingerprint']:
        raise ValueError(f'Source identity mismatch: {sid}')
    status=read(source/'run_status.json')
    if status.get('state',status.get('status')) not in ('complete','completed'):
        raise ValueError(f'Incomplete scenario: {sid}')
    try:
        y,m,_=build_delta_targets(nodes,source,*ref,hour=hour)
    except (ValueError,OSError) as exc:
        raise ValueError(f'PM extraction failed: {sid}: {exc}') from exc
    # The existing target definition masks road eligibility, not traffic volume.
    with np.load(root/'targets'/sid/'target_delta.npz',allow_pickle=False) as z:
        am=z['y_delta']; am_mask=z['valid_mask']
    if not np.array_equal(m,am_mask) or not np.isfinite(am).all():
        raise ValueError(f'AM/PM road eligibility or target mismatch: {sid}')
    # Training-only moments in seconds, accumulated without loading a full dataset.
    stats=None
    if r['split']=='train':
        stats=[]
        for values,mask in ((am,am_mask),(y,m)):
            a=values[mask].astype(np.float64); stats.append((len(a),float(a.sum()),float(np.square(a).sum())))
    return i,y,m,stats


def prepare(a):
    root=a.gnn_dir.resolve(); baseline=a.baseline.resolve()
    nodes,am,am_ref,flows=baseline_data(root,baseline)
    if a.inspect:
        inspect(root,baseline); return
    if a.pm_hour is None or not 12<=a.pm_hour<=23 or a.out is None:
        raise ValueError('Choose --pm-hour (12..23) after inspecting baseline; provide --out')
    if a.workers<1: raise ValueError('workers must be positive')
    protected=[root,baseline]
    if a.external_training_dir:
        training=a.external_training_dir.resolve(); check_external_fixed(training,root); protected.append(training)
    rows=records(root,bool(a.external_training_dir))
    if a.external_training_dir:
        old=records(training); old_ids={r['scenario'] for r in old}; old_fps={r['fingerprint'] for r in old}
        if any(r['scenario'] in old_ids or r['fingerprint'] in old_fps for r in rows):
            raise ValueError('Independent test overlaps the frozen v3 dataset')
    validate_external_source_baselines(rows,baseline)
    # Protect the raw scenario roots as well as both existing datasets.
    protected.extend({Path(r['source']).resolve().parent for r in rows})
    out=safe_new_root(a.out,protected)
    ref=build_baseline_travel_times(nodes,baseline,a.pm_hour)
    if not np.array_equal(ref[1],am_ref[1]) or not np.array_equal(ref[2],am_ref[2]):
        raise ValueError('Baseline road eligibility/free flow differs between periods')
    # Match the original AM static feature standardization convention.
    temp=nodes[['node_id']].copy(); temp['baseline_road_tt_pm_s']=ref[0][:,0]
    scaled,_,scales=select_static_features(temp,('baseline_road_tt_pm_s',))
    pm_features=np.column_stack([np.log1p(flows[:,a.pm_hour,:]),scaled]).astype(np.float32)
    shape=(len(rows),len(nodes),1)
    config=dict(version=VERSION,dataset=dataset_identity(root),external=bool(a.external_training_dir),
        training_dataset=dataset_identity(a.external_training_dir) if a.external_training_dir else None,
        baseline=str(baseline),hours=[am,a.pm_hour],nodes=len(nodes),scenario_ids=[r['scenario'] for r in rows])
    fixed=dict(baseline_tt_s=ref[0],present_mask=ref[1],baseline_freeflow_s=ref[2],hour=np.asarray(a.pm_hour),x_baseline_pm=pm_features)
    out.mkdir(parents=True,exist_ok=a.resume)
    with (out/'.prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config_path=out/'preparation_config.json';progress=out/'progress.json'
        if a.resume and config_path.is_file():
            if read(config_path)!=config:raise ValueError('Preparation configuration changed; choose new sidecar')
            if (out/'metadata.json').is_file():
                from .common import sidecar
                sidecar(root,out);print(f'Already complete: {out}',flush=True);return
            with np.load(out/'baseline_pm.npz',allow_pickle=False) as z:
                if set(z.files)!=set(fixed) or any(not np.array_equal(z[k],v) for k,v in fixed.items()):raise ValueError('PM baseline cache changed')
            y=np.load(out/'targets_pm.npy',mmap_mode='r+',allow_pickle=False)
            m=np.load(out/'masks_pm.npy',mmap_mode='r+',allow_pickle=False)
            if y.shape!=shape or m.shape!=shape or y.dtype!=np.float32 or m.dtype!=np.bool_:raise ValueError('Partial arrays incompatible')
            previous=read(progress);done=int(previous['completed']);totals=np.array(previous['totals'],dtype=np.float64)
            if not 0<=done<=len(rows) or totals.shape!=(2,3) or not np.isfinite(totals).all():raise ValueError('Invalid preparation progress')
        else:
            if a.resume and any(p.name!='.prepare.lock' for p in out.iterdir()):raise ValueError('Incomplete setup; choose a fresh sidecar')
            np.savez_compressed(out/'baseline_pm.npz',**fixed)
            y=np.lib.format.open_memmap(out/'targets_pm.npy',mode='w+',dtype=np.float32,shape=shape)
            m=np.lib.format.open_memmap(out/'masks_pm.npy',mode='w+',dtype=bool,shape=shape)
            totals=np.zeros((2,3),dtype=np.float64);done=0
            write(progress,dict(completed=done,totals=totals.tolist()));write(config_path,config)
        print(f'Preparing from {done}/{len(rows)}',flush=True)
        with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(root,nodes,ref,a.pm_hour)) as pool:
            # Bounded batches avoid queueing thousands of pending tasks on an error.
            for offset in range(done,len(rows),256):
                end=min(offset+256,len(rows))
                for i,v,mask,stats in pool.map(extract,enumerate(rows[offset:end],offset),chunksize=4):
                    y[i]=v;m[i]=mask
                    if stats is not None:totals+=np.asarray(stats)
                y.flush();m.flush()
                write(progress,dict(completed=end,totals=totals.tolist()))
                print(f'Prepared {end}/{len(rows)}',flush=True)
        del y,m
        norm=None
        if not a.external_training_dir:
            mean=totals[:,1]/totals[:,0];std=np.sqrt(np.maximum(0,totals[:,2]/totals[:,0]-mean**2))
            if not np.isfinite(std).all() or not (std>0).all():raise ValueError('Degenerate train targets')
            norm=dict(mean=mean.tolist(),std=std.tolist(),count=totals[:,0].astype(int).tolist())
        # Written only after successful full preparation; partial sidecars cannot train.
        write(out/'metadata.json',dict(**config,baseline_pm_sha256=sha(out/'baseline_pm.npz'),
            array_sha256={name:sha(out/name) for name in ('targets_pm.npy','masks_pm.npy')},pm_tt_scaling=scales,normalization=norm))
        print(f'COMPLETE {out}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('gnn-dir','baseline'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--out',type=Path);p.add_argument('--pm-hour',type=int);p.add_argument('--workers',type=int,default=12)
    p.add_argument('--external-training-dir',type=Path);p.add_argument('--inspect',action='store_true');p.add_argument('--resume',action='store_true')
    prepare(p.parse_args())

if __name__=='__main__': main()
