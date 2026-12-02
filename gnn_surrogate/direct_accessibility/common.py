"""Lightweight provenance helpers (no routing dependencies on GPU nodes)."""
import hashlib,json
from pathlib import Path
VERSION='direct_accessibility_trial08_v1'
FIXED_FILES=('gnn_static/dual_nodes.csv.gz','gnn_static/dual_edge_index.npy','gnn_static/baseline_tt.npz','gnn_inputs/fixed_inputs.npz','gnn_inputs/input_metadata.json')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def read(path): return json.loads(Path(path).read_text())
def write(path,obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); tmp.replace(path)
def fixed_hashes(data): return {p:sha(data/p) for p in FIXED_FILES}


def check_external_fixed(training, external):
    """Check content rather than compression/container bytes; never remap nodes."""
    import gzip
    import numpy as np
    training,external=Path(training),Path(external)
    t,e=read(training/'fixed_provenance.json'),read(external/'fixed_provenance.json')
    differences=[]
    for key in sorted(set(t)|set(e)):
        if key not in t or key not in e or t[key]!=e[key]:
            differences.append(f'fixed_provenance.json {key}: training={t.get(key)!r}; external={e.get(key)!r}')
    th,eh=fixed_hashes(training),fixed_hashes(external)
    for name in FIXED_FILES:
        if th[name]==eh[name]:
            print(f'Fixed inputs: {name}: identical SHA256',flush=True); continue
        a,b=training/name,external/name
        if name.endswith('.npz'):
            with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
                equal=set(x.files)==set(y.files) and all(x[k].dtype==y[k].dtype and x[k].shape==y[k].shape and np.array_equal(x[k],y[k],equal_nan=x[k].dtype.kind in 'fc') for k in x.files)
        elif name.endswith('.npy'):
            x,y=np.load(a,allow_pickle=False),np.load(b,allow_pickle=False)
            equal=x.dtype==y.dtype and x.shape==y.shape and np.array_equal(x,y,equal_nan=x.dtype.kind in 'fc')
        elif name.endswith('.gz'):
            with gzip.open(a,'rb') as x,gzip.open(b,'rb') as y: equal=x.read()==y.read()
        elif name.endswith('.json'):
            equal=read(a)==read(b)
        else: equal=False
        print(f'Fixed inputs: {name}: '+('identical content (different file hash)' if equal else 'CONTENT DIFFERS'),flush=True)
        if not equal: differences.append(name+' differs in content')
    if differences: raise ValueError('External fixed inputs differ:\n'+'\n'.join(differences))
    return th,t


def external_test_records(data):
    """Select only the existing test split; retain the original manifest on disk."""
    import csv
    s=read(data/'splits.json'); ids=s['test']; all_ids={}
    for split in ('train','val','test'):
        for sid in s[split]:
            if sid in all_ids: raise ValueError(f'Duplicate split ID: {sid}')
            all_ids[sid]=split
    if not ids or len(all_ids)!=s['scenario_count']: raise ValueError('Invalid split count/test IDs')
    with (data/'preparation_metadata/source_manifest.csv').open() as f: rows=list(csv.DictReader(f))
    if len(rows)!=len(all_ids) or len({r['scenario'] for r in rows})!=len(rows) or any(all_ids.get(r['scenario'])!=r['split'] for r in rows):
        raise ValueError('Existing manifest and splits disagree')
    byid={r['scenario']:r for r in rows}
    selected=[byid[sid] for sid in ids]
    if len({r['fingerprint'] for r in selected})!=len(ids): raise ValueError('Duplicate external test fingerprint')
    return selected
