"""CPU process-parallel dual-peak inference; unchanged ranking output format.

Each spawned process owns one frozen model and a read-only dataset. Only the
parent writes outputs, in split order. No per-scenario output files are used.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from gnn_surrogate.direct_accessibility.common import check_external_fixed
from gnn_surrogate.evaluation.delay_reconstruction import reconstruct_road_travel_times
from gnn_surrogate.dual_peak.common import read, write, sha, safe_new_root, dataset_identity
from .dataset import CompactDataset
from .model import CompactGNN
from gnn_surrogate.dual_peak.evaluate import accumulate, summarize

PERIODS = ('am', 'pm')
KINDS = ('delay', 'travel_time', 'no_change_delay', 'no_change_travel_time')
_STATE = None


def _preflight(root, folder, ckpath, out):
    """Retain the provenance checks from the original dual-peak evaluator."""
    if not out.is_relative_to(folder / 'evaluation') or out == folder / 'evaluation' or not out.name.startswith('tt_delay_dual_peak_compact_'):
        raise ValueError('Output must be in sidecar/evaluation/<tag>')
    if out.exists():
        raise FileExistsError(f'Output already exists: {out}; choose a fresh EVAL_TAG')
    ck = torch.load(ckpath, map_location='cpu', weights_only=False)
    settings = ck['settings']
    if settings.get('loss') not in ('mse','huber') or 'features' not in settings:
        raise ValueError('Not a compact-model checkpoint')
    training = Path(settings['training_dataset']['root'])
    safe_new_root(out, [root, training, ckpath.parent,
                       Path(read(folder / 'metadata.json')['baseline']).parent])
    if dataset_identity(training) != settings['training_dataset']:
        raise ValueError('Training dataset changed')
    ids = read(root / 'splits.json')['test']
    ds = CompactDataset(root, folder, ids)
    if ds.feature_info != settings['features']:
        raise ValueError('Compact features differ from training')
    if ds.meta['external']:
        if ds.meta['training_dataset'] != settings['training_dataset'] or ds.meta['scenario_ids'] != ids:
            raise ValueError('Wrong external test sidecar')
        check_external_fixed(training, root)
    elif root != training or sha(folder / 'metadata.json') != settings['sidecar_metadata_sha256'] or ck['splits']['test'] != ids:
        raise ValueError('Internal test split or sidecar changed')
    train_folder = ckpath.parent.parent.parent
    if sha(train_folder / 'metadata.json') != settings['sidecar_metadata_sha256']:
        raise ValueError('Training sidecar changed')
    with np.load(train_folder / 'baseline_pm.npz', allow_pickle=False) as t, np.load(folder / 'baseline_pm.npz', allow_pickle=False) as z:
        if set(t.files) != set(z.files) or any(not np.array_equal(t[k], z[k]) for k in t.files):
            raise ValueError('PM baseline inputs differ')
    if (ds.meta['hours'] != settings['hours'] or
            ds.static_feature_names != settings['static_feature_names'] or
            ds.dynamic_feature_names != settings['dynamic_feature_names']):
        raise ValueError('Checkpoint feature/hour mismatch')
    return ids, ds.n_nodes, ds.meta['dataset'], ds.dynamic_feature_names, settings['hours']


def _init_worker(root, folder, ckpath, ids, threads):
    global _STATE
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    ds = CompactDataset(root, folder, ids)
    ck = torch.load(ckpath, map_location='cpu', weights_only=False)
    settings = ck['settings']
    if ds.feature_info != settings['features']:
        raise ValueError('Compact worker features differ from training')
    model = CompactGNN(**ck['model_kwargs'])
    model.load_state_dict(ck['model_state'])
    model.eval()
    mean = torch.tensor(settings['normalization']['mean'], dtype=torch.float32)
    std = torch.tensor(settings['normalization']['std'], dtype=torch.float32)
    with np.load(root / 'gnn_static/baseline_tt.npz', allow_pickle=False) as z:
        am_ref = (z['baseline_tt_s'], z['baseline_freeflow_s'])
    with np.load(folder / 'baseline_pm.npz', allow_pickle=False) as z:
        pm_ref = (z['baseline_tt_s'], z['baseline_freeflow_s'])
    _STATE = (ds, model, mean, std, (am_ref, pm_ref))


def _infer_one(i):
    ds, model, mean, std, refs = _STATE
    b = ds[i]
    if b['scenario_id'] != ds.scenario_ids[i]:
        raise ValueError('Inference order changed')
    x = b['x_dynamic']
    y = b['y_delta'].numpy()
    m = b['valid_mask'].numpy()
    fixed = ds.fixed
    # Preserve the original evaluator's batch dimension (batch size one).
    with torch.inference_mode():
        z = (model(fixed['x_static'], x.unsqueeze(0), fixed['x_baseline'],
                   fixed['edge_index'], fixed['road_edges'], fixed['capacity_context']) * std + mean)[0].numpy()
    if z.shape != y.shape or m.shape != y.shape or not np.isfinite(z).all():
        raise ValueError(f'Invalid prediction {b["scenario_id"]}')
    stats = np.zeros((2, 4, 6), dtype=np.float64)
    for k, ref in enumerate(refs):
        sl = slice(k, k + 1)
        mask, truth, prediction = m[:, sl], y[:, sl], z[:, sl]
        zero = np.zeros_like(prediction)
        accumulate(stats[k, 0], truth[mask], prediction[mask])
        accumulate(stats[k, 2], truth[mask], zero[mask])
        kwargs = dict(baseline_tt_s=ref[0], baseline_freeflow_s=ref[1],
                      x_dynamic=x.numpy(), dynamic_feature_names=ds.dynamic_feature_names,
                      valid_mask=mask, actual_delay_delta_s=truth)
        tt = reconstruct_road_travel_times(predicted_delay_delta_s=prediction, **kwargs)
        base = reconstruct_road_travel_times(predicted_delay_delta_s=zero, **kwargs)
        accumulate(stats[k, 1], tt['actual_tt_s'][mask], tt['predicted_tt_s'][mask])
        accumulate(stats[k, 3], tt['actual_tt_s'][mask], base['predicted_tt_s'][mask])
    return i, np.where(m, z, 0).astype(np.float32, copy=False), stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('gnn-dir', 'sidecar', 'checkpoint', 'out'):
        p.add_argument('--' + k, type=Path, required=True)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--threads-per-worker', type=int, default=2)
    a = p.parse_args()
    if a.workers < 1 or a.threads_per_worker < 1:
        p.error('Worker and thread counts must be positive')
    allocated = os.environ.get('SLURM_CPUS_PER_TASK')
    if allocated and a.workers * a.threads_per_worker > int(allocated):
        p.error('workers * threads-per-worker exceeds SLURM_CPUS_PER_TASK')
    root, folder, ckpath, out = (x.resolve() for x in (a.gnn_dir, a.sidecar, a.checkpoint, a.out))
    start = time.monotonic()
    ids, n_nodes, dataset, names, hours = _preflight(root, folder, ckpath, out)
    if not ids:
        raise ValueError('Empty test split')
    workers = min(a.workers, len(ids))
    print(f'CPU inference: {len(ids)} scenarios, {workers} workers x {a.threads_per_worker} threads; hours={hours}', flush=True)
    print(f'Output: {out}', flush=True)
    out.mkdir(parents=True, exist_ok=False)
    pred = np.lib.format.open_memmap(out / 'predicted_delay.npy', mode='w+', dtype=np.float32,
                                    shape=(len(ids), n_nodes, 2))
    stats = np.zeros((2, 4, 6), dtype=np.float64)
    args = (root, folder, ckpath, ids, a.threads_per_worker)
    # map preserves input order, so aggregation matches the sequential evaluator.
    # Spawn avoids forking an initialized PyTorch thread pool.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                             initializer=_init_worker, initargs=args) as pool:
        for count, (i, z, s) in enumerate(pool.map(_infer_one, range(len(ids)), chunksize=4), 1):
            if i != count - 1:
                raise ValueError('Unexpected worker result order')
            pred[i] = z
            stats += s
            if count % 100 == 0 or count == len(ids):
                elapsed = time.monotonic() - start
                print(f'Inferred {count}/{len(ids)}; {elapsed:.1f}s elapsed; {count / max(elapsed, 1e-9):.2f} scenarios/s', flush=True)
    pred.flush()
    del pred
    write(out / 'link_metrics.json', {period: {kind: summarize(stats[k, j])
          for j, kind in enumerate(KINDS)} for k, period in enumerate(PERIODS)})
    # Write completion metadata last. Ranking checks the array hash and IDs.
    write(out / 'evaluation_config.json', dict(dataset=dataset,
          sidecar_sha256=sha(folder / 'metadata.json'), checkpoint=str(ckpath),
          checkpoint_sha256=sha(ckpath), hours=hours, scenario_ids=ids,
          dynamic_feature_names=names, prediction_sha256=sha(out / 'predicted_delay.npy'),
          elapsed_seconds=time.monotonic() - start, device='cpu', workers=workers,
          threads_per_worker=a.threads_per_worker))
    print(f'COMPLETE {out}', flush=True)


if __name__ == '__main__':
    main()
