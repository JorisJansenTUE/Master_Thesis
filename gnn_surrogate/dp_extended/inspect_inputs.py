"""Read-only CPU inspection of the compact inputs before launching expensive jobs."""
import argparse
from pathlib import Path
import torch
from gnn_surrogate.dual_peak.common import read
from .dataset import CompactDataset
from .features import BASELINE_NAMES, EXTRA_DYNAMIC_NAMES, scenario_features


def report(names, x):
    if x.shape[-1]!=len(names) or not torch.isfinite(x).all():
        raise ValueError('Invalid feature array')
    for j,name in enumerate(names):
        print(f'{name:42s} min={float(x[:,j].min()):10.4f} max={float(x[:,j].max()):10.4f} mean={float(x[:,j].mean()):10.4f}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('gnn-dir','sidecar'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--split',choices=('train','val','test'),default='test')
    a=p.parse_args(); ids=read(a.gnn_dir/'splits.json')[a.split]
    ds=CompactDataset(a.gnn_dir,a.sidecar,ids)
    print('Feature metadata:',ds.feature_info)
    for name in ('x_static','x_baseline','road_edges','edge_index','capacity_context'):
        print(name,tuple(ds.fixed[name].shape))
    report(BASELINE_NAMES,ds.fixed['x_baseline'])
    for i in sorted(set((0,len(ds)//2,len(ds)-1))):
        b=ds[i];print('Scenario',b['scenario_id'],'dynamic',tuple(b['x_dynamic'].shape),'targets',tuple(b['y_delta'].shape),'eligible AM/PM',b['valid_mask'].sum(0).tolist())
        extra=scenario_features(b['x_dynamic'],ds.fixed['road_edges'],ds.fixed['capacity_context'])
        report(EXTRA_DYNAMIC_NAMES,extra)
        full=ds.fixed['x_static'].shape[-1]+ds.fixed['x_baseline'].shape[-1]+b['x_dynamic'].shape[-1]+extra.shape[-1]
        if full!=43: raise ValueError(f'Expected 43 encoder channels, got {full}')
    print('43 encoder channels; capacity_context is arithmetic-only. Read-only inspection complete.')

if __name__=='__main__':main()
