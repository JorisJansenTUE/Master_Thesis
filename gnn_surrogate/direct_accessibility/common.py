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
    """Use the frozen test split as authority; manifest supplies source metadata.

    Other split assignments in the source manifest may predate the external
    evaluation split. Never modify either input file.
    """
    import csv
    from collections import Counter, defaultdict
    data=Path(data)
    s=read(data/'splits.json'); ids=s['test']; all_ids={}
    for split in ('train','val','test'):
        for sid in s[split]:
            if sid in all_ids: raise ValueError(f'Duplicate split ID: {sid}')
            all_ids[sid]=split
    if not ids or len(all_ids)!=s['scenario_count']: raise ValueError('Invalid split count/test IDs')
    with (data/'preparation_metadata/source_manifest.csv').open() as f:
        reader=csv.DictReader(f)
        required={'scenario','group','split','source','fingerprint'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Missing source manifest columns: {sorted(required-set(reader.fieldnames or []))}')
        rows=list(reader)
    byid=defaultdict(list)
    for r in rows: byid[r['scenario']].append(r)
    missing=[sid for sid in ids if sid not in byid]
    duplicate=[sid for sid in ids if len(byid.get(sid,[]))>1]
    mismatches=Counter((r['split'],all_ids.get(r['scenario'],'not_in_splits')) for r in rows if r['split']!=all_ids.get(r['scenario']))
    print('External split/source audit: '+json.dumps(dict(
        split_counts={k:len(s[k]) for k in ('train','val','test')},manifest_rows=len(rows),
        manifest_unique_ids=len(byid),missing_test_count=len(missing),missing_test_examples=missing[:10],
        duplicate_test_count=len(duplicate),duplicate_test_examples=duplicate[:10],
        manifest_only_count=len(set(byid)-set(all_ids)),
        split_only_count=len(set(all_ids)-set(byid)),
        role_mismatches={f'{a} -> {b}':n for (a,b),n in sorted(mismatches.items())})),flush=True)
    if missing or duplicate:
        raise ValueError('External test IDs require exactly one source manifest row each; see audit above')
    selected=[]
    for sid in ids:
        r=dict(byid[sid][0])
        if any(not (r.get(k) or '').strip() for k in ('source','fingerprint','group')):
            raise ValueError(f'Missing source metadata for external test ID: {sid}')
        if Path(r['source']).name!=sid:
            raise ValueError(f'External test source basename mismatch: {sid}: {r["source"]}')
        r['split']='test'
        selected.append(r)
    if len({r['fingerprint'] for r in selected})!=len(ids): raise ValueError('Duplicate external test fingerprint')
    print(f'Selected {len(selected)} external test scenarios in splits.json order',flush=True)
    return selected


def validate_external_source_baselines(rows, baseline):
    """Verify raw scenario metadata against the two supported baseline identities.

    Older manifests need not carry baseline_network_hash. Never manufacture it.
    The original dataset builder accepts either the original source hashes or
    hashes of the completed baseline network and schedule.
    """
    from collections import Counter
    baseline=Path(baseline)
    original=read(baseline/'scenario.json').get('baseline_hashes')
    if not isinstance(original,dict) or not all(original.get(k) for k in ('network','schedule')):
        raise ValueError(f'Original baseline metadata incomplete: {baseline}')
    completed={'network':sha(baseline/'network.xml.gz'),
               'schedule':sha(baseline/'transit_schedule.xml.gz')}
    accepted_networks={original['network'],completed['network']}
    counts=Counter(); errors=[]
    for r in rows:
        sid=r['scenario']; source=Path(r['source'])
        try:
            metadata=read(source/'scenario.json')
            if metadata.get('id')!=sid:
                raise ValueError(f'scenario.json ID={metadata.get("id")!r}')
            hashes=metadata.get('baseline_hashes')
            if hashes not in (original,completed):
                raise ValueError(f'raw baseline_hashes={hashes!r}; expected original={original!r} or completed={completed!r}')
            declared=(r.get('baseline_network_hash') or '').strip()
            if declared and declared not in accepted_networks:
                raise ValueError(f'manifest baseline_network_hash={declared!r} is incompatible')
            counts['original' if hashes==original else 'completed']+=1
            counts['manifest_hash_present' if declared else 'manifest_hash_absent']+=1
        except (OSError,ValueError,TypeError) as exc:
            errors.append(f'{sid}: {source}: {exc}')
    print('External source baseline audit: '+json.dumps(dict(counts)),flush=True)
    if errors:
        raise ValueError(f'{len(errors)} external scenarios failed raw baseline validation:\n'+'\n'.join(errors[:10]))
    return dict(counts)
