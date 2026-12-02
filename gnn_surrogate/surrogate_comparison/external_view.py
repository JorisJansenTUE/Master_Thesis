"""Create a test-only view of the existing external dataset without copying tensors."""
import argparse,csv,json
from pathlib import Path
from gnn_surrogate.direct_accessibility.common import fixed_hashes,read

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('training','external','out'): p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args(); train=a.training.resolve(); ext=a.external.resolve(); out=a.out.absolute()
    if out.exists(): raise FileExistsError(out)
    if fixed_hashes(train)!=fixed_hashes(ext) or read(train/'fixed_provenance.json')!=read(ext/'fixed_provenance.json'):
        raise ValueError('External fixed inputs/provenance differ: inspect before staging')
    def manifest(root):
        with (root/'preparation_metadata/source_manifest.csv').open() as f:
            r=csv.DictReader(f); return list(r),r.fieldnames
    old,_=manifest(train); rows,fields=manifest(ext)
    need={'scenario','group','split','source','fingerprint','baseline_network_hash'}
    if not need.issubset(fields): raise ValueError(f'Missing manifest fields: {need-set(fields)}')
    ids=read(ext/'splits.json')['test']; selected=[r for r in rows if r['split']=='test']
    if not ids or len(ids)!=len(set(ids)) or len(selected)!=len(ids) or set(ids)!={r['scenario'] for r in selected}: raise ValueError('External manifest/test split mismatch')
    fps={r['fingerprint'] for r in selected}
    if len(fps)!=len(ids) or fps & {r['fingerprint'] for r in old} or set(ids)&{r['scenario'] for r in old}: raise ValueError('External leakage/duplicate fingerprint')
    for sid in ids:
        for path in ('dynamic/'+sid+'/x_dynamic.npy','dynamic/'+sid+'/dynamic_metadata.json','targets/'+sid+'/target_delta.npz','targets/'+sid+'/target_metadata.json'):
            if not (ext/path).is_file(): raise FileNotFoundError(ext/path)
    out.mkdir(parents=True); (out/'preparation_metadata').mkdir()
    for key in ('gnn_static','gnn_inputs','dynamic','targets','fixed_provenance.json'):
        (out/key).symlink_to(ext/key)
    byid={r['scenario']:r for r in selected}
    with (out/'preparation_metadata/source_manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(byid[s] for s in ids)
    # Accessibility external mode uses manifest instead of load_splits (which requires nonempty train and val).
    (out/'splits.json').write_text(json.dumps(dict(train=[],val=[],test=ids,scenario_count=len(ids)),indent=2)+'\n')
    print(f'PASS: {len(ids)} nonoverlapping external scenarios; view: {out}')
if __name__=='__main__': main()
