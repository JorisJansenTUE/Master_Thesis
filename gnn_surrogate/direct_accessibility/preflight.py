"""Read-only full-data preflight for the direct accessibility GNN."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from gnn_surrogate.direct_accessibility.train import (
    load_labels, AccessibilityDataset, check_features, loop, _seed_everything,
)
from gnn_surrogate.direct_accessibility.model import DirectAccessibilityGNN
from gnn_surrogate.direct_accessibility.metrics import fitness_from_jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('gnn-dir','labels','delay-checkpoint','out'):
        p.add_argument('--'+arg, type=Path, required=True)
    p.add_argument('--scan-all', action='store_true', help='Read and validate every original scenario tensor')
    a = p.parse_args()
    t = time.monotonic()
    if a.out.exists():
        raise FileExistsError(f'Training output already exists: {a.out}; inspect before starting a fresh run')
    print('Loading final accessibility targets and validating provenance', flush=True)
    splits, arr, index, records, prov, summary = load_labels(a.gnn_dir, a.labels)
    if arr['jobs'].shape != (14451,669,3) or {k:len(v) for k,v in splits.items()} != {'train':9676,'val':1602,'test':3173}:
        raise ValueError('Unexpected Trial08 target dimensions or split sizes')
    if not np.isfinite(arr['baseline']).all() or (arr['baseline'] < 0).any() or (arr['baseline'] > prov['max_jobs']+1e-8).any() or (arr['baseline'][~arr['baseline_attached']] != 0).any():
        raise ValueError('Invalid baseline accessibility')
    if not np.isfinite(arr['fitness']).all():
        raise ValueError('Nonfinite stored fitness')
    for i in range(0,len(arr['jobs']),256):
        fit = fitness_from_jobs(arr['jobs'][i:i+256],arr['population'],prov['threshold_jobs'])
        if not np.allclose(fit,arr['fitness'][i:i+256],atol=1e-10,rtol=0):
            raise ValueError(f'Fitness mismatch in target block {i}')
    if not np.isclose(fitness_from_jobs(arr['baseline'],arr['population'],prov['threshold_jobs']),prov['baseline_fitness'],atol=1e-10,rtol=0):
        raise ValueError('Baseline fitness mismatch')
    print('PASS: exported spatial targets and fitness', flush=True)
    ck = torch.load(a.delay_checkpoint,map_location='cpu',weights_only=False)
    if ck['splits'] != splits:
        raise ValueError('Actual delay checkpoint used different split IDs/order')
    cfg = ck['config']; kwargs = dict(ck['model_kwargs'])
    static_names = ck['static_feature_names']; dynamic_names = ck['dynamic_feature_names']
    if cfg['max_nodes'] is not None or cfg.get('resume_from'):
        raise ValueError('Inspect original training configuration (trimmed or resumed)')
    kwargs['n_hexagons'] = len(arr['hex_ids']); del ck
    delta = arr['jobs'][[index[s] for s in splits['train']]] - arr['baseline']
    mean = delta.mean(axis=(0,1)); std = delta.std(axis=(0,1)); del delta
    if not np.isfinite(mean).all() or not (std>0).all():
        raise ValueError('Constant/nonfinite mode targets')
    print(f'PASS: checkpoint matches; target mean={mean}, std={std}',flush=True)
    _seed_everything(cfg['seed'])
    sets = {k: AccessibilityDataset(a.gnn_dir, ids, arr,index,mean,std) for k,ids in splits.items()}
    for split,ds in sets.items():
        check_features(ds,kwargs,static_names,dynamic_names)
        n = len(ds) if a.scan_all else min(3,len(ds))
        for i in range(n):
            d = ds[i]
            if d['y'].shape != (669,3) or not torch.isfinite(d['y']).all():
                raise ValueError(f'Invalid target for {d["scenario_id"]}')
            if (i+1)%1000==0: print(f'{split}: {i+1}/{n} validated',flush=True)
        print(f'PASS: {split} dataset ({len(ds)} scenarios; {n} read)',flush=True)
    device=torch.device('cpu')
    fixed={k:v.to(device) for k,v in sets['train'].fixed.items()}
    model=DirectAccessibilityGNN(**kwargs).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    batch_size=cfg['batch_size']
    if not 1<=batch_size<=min(len(sets['train']),len(sets['val'])):
        raise ValueError(f'Unexpected batch size {batch_size}')
    batches={k:DataLoader(Subset(ds,list(range(batch_size))),batch_size=batch_size,shuffle=(k=='train'),num_workers=cfg['num_workers']) for k,ds in sets.items() if k in ('train','val')}
    print(f'Running full-graph CPU smoke test: batch_size={batch_size}, nodes={fixed["x_static"].shape[0]}',flush=True)
    train_loss=loop(model,batches['train'],fixed,device,optim,cfg['grad_clip'])
    val_loss=loop(model,batches['val'],fixed,device)
    if not np.isfinite(train_loss) or not np.isfinite(val_loss):
        raise ValueError('Nonfinite smoke-test loss')
    print(f'PASS: full-graph forward/backward/AdamW and validation; train={train_loss:.6g}, val={val_loss:.6g}',flush=True)
    print(f'PREFLIGHT PASSED ({time.monotonic()-t:.1f}s). No training files written. GPU memory remains untested.',flush=True)


if __name__=='__main__': main()
