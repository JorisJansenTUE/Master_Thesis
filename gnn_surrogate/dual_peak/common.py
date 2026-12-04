"""Read-only references to existing datasets; all new arrays live in a sidecar."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from gnn_surrogate.direct_accessibility.common import read, write, sha, fixed_hashes, external_test_records

VERSION = 'tt_delay_dual_peak_v1'
MANIFEST = 'preparation_metadata/source_manifest.csv'


def dataset_identity(root):
    root = Path(root).resolve()
    return dict(root=str(root), fixed=fixed_hashes(root),
                provenance=sha(root/'fixed_provenance.json'),
                splits=sha(root/'splits.json'), manifest=sha(root/MANIFEST))


def records(root, external=False):
    root = Path(root)
    if external:
        return external_test_records(root)
    splits = read(root/'splits.json')
    roles = {sid: role for role in ('train','val','test') for sid in splits[role]}
    ids = sum([splits[k] for k in ('train','val','test')], [])
    if len(roles) != len(ids) or len(ids) != splits['scenario_count']:
        raise ValueError('Invalid original split')
    with (root/MANIFEST).open() as f:
        rows = list(csv.DictReader(f))
    byid = {r['scenario']:r for r in rows}
    if len(byid) != len(rows) or set(byid) != set(ids):
        raise ValueError('Manifest and split coverage differ')
    if any(byid[s]['split'] != roles[s] for s in ids):
        raise ValueError('Manifest role differs from original split')
    if len({r['fingerprint'] for r in rows}) != len(rows):
        raise ValueError('Duplicate intervention fingerprint')
    return [byid[s] for s in ids]


def fingerprint(source):
    # Same canonicalization as hpc/gnn_retraining/stage_expanded_gnn_v3.py.
    normalized = []
    for item in read(source/'interventions.json'):
        obj = dict(item)
        if isinstance(obj.get('target_link_ids'), list):
            obj['target_link_ids'] = sorted(str(x) for x in obj['target_link_ids'])
        normalized.append(json.dumps(obj, sort_keys=True, separators=(',', ':')))
    return hashlib.sha256('\n'.join(sorted(normalized)).encode()).hexdigest()


def safe_new_root(out, protected):
    out = Path(out).resolve()
    for p in protected:
        p = Path(p).resolve()
        if out == p or out.is_relative_to(p) or p.is_relative_to(out):
            raise ValueError(f'Unsafe output {out}: overlaps protected {p}')
    return out


def sidecar(root, folder, *, verify_arrays=True):
    root, folder = Path(root).resolve(), Path(folder).resolve()
    meta = read(folder/'metadata.json')
    if meta['version'] != VERSION or meta['dataset'] != dataset_identity(root):
        raise ValueError('Sidecar source identity mismatch')
    ids = meta['scenario_ids']; index = {sid:i for i,sid in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError('Duplicate sidecar scenario IDs')
    for name in ('baseline_pm.npz','targets_pm.npy','masks_pm.npy'):
        if not (folder/name).is_file():
            raise FileNotFoundError(folder/name)
    if sha(folder/'baseline_pm.npz') != meta['baseline_pm_sha256']:
        raise ValueError('PM baseline cache changed')
    if verify_arrays and any(sha(folder/name)!=digest for name,digest in meta['array_sha256'].items()):
        raise ValueError('PM target/mask array changed')
    y = np.load(folder/'targets_pm.npy', mmap_mode='r', allow_pickle=False)
    m = np.load(folder/'masks_pm.npy', mmap_mode='r', allow_pickle=False)
    if y.shape != (len(ids), meta['nodes'],1) or m.shape != y.shape or y.dtype != np.float32 or m.dtype != np.bool_:
        raise ValueError('Invalid PM sidecar arrays')
    return meta, index, y, m
