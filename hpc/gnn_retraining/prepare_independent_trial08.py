#!/usr/bin/env python3
"""Prepare only the external GA test scenarios, with byte-identical frozen inputs.
No training, no writes into the parent dataset or original MATSim directories.
The external split file retains parent train/val IDs as metadata to satisfy
load_splits; only its test IDs have tensors in this external directory.
"""
from __future__ import annotations
import argparse, csv, json, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import numpy as np
from stage_expanded_gnn_v3 import eligible, fingerprint, completed_baseline_hashes, direct_ga_scenarios
from gnn_surrogate.dataset import prepare_hpc as prep
from gnn_surrogate.dataset.dataset import load_splits, ScenarioDataset


def save(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('parent-gnn','historical','test-ga','out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--resume', action='store_true')
    a=p.parse_args()
    parent, hist, root, out = (x.resolve() for x in (a.parent_gnn,a.historical,a.test_ga,a.out))
    if out == parent or out.is_relative_to(parent) or out == root or out.is_relative_to(root) or out == hist or out.is_relative_to(hist):
        raise ValueError('External output must be separate from parent and MATSim sources')
    if a.workers<1: raise ValueError('workers must be positive')
    old_splits=load_splits(parent/'splits.json')
    old_roles={sid:role for role,ids in old_splits.items() for sid in ids}
    old_manifest=parent/'preparation_metadata/source_manifest.csv'
    with old_manifest.open(newline='') as f: prior=list(csv.DictReader(f))
    if len(prior)!=len(old_roles) or {r['scenario']:r['split'] for r in prior}!=old_roles:
        raise ValueError('Parent source manifest/splits disagree')
    prior_fp={r['fingerprint']:r for r in prior}
    if len(prior_fp)!=len(prior) or '' in prior_fp: raise ValueError('Parent fingerprints not unique/complete')
    prior_id={r['scenario']:r for r in prior}
    baseline=hist/'baseline_00000'
    meta=prep._json(baseline/'scenario.json')
    base_hashes=meta['baseline_hashes']; completed=completed_baseline_hashes(baseline)
    reason=eligible(baseline,base_hashes,is_baseline=True,completed_hashes=completed)
    if reason: raise ValueError(f'Invalid historical baseline: {reason}')
    fixed=prep._json(parent/'fixed_provenance.json')
    hour=int(fixed['travel_time_hour'])
    if hour!=8: raise ValueError('Trial 08 requires hour 8')
    # Match the exact files used by the parent preparation.
    expected={
        'baseline_network_sha256':baseline/'network.xml.gz',
        'street_segments_sha256':hist/'street_segments.csv.gz',
        'baseline_flows_sha256':baseline/prep.FLOW_REL,
        'baseline_linkstats_sha256':baseline/prep.LINKSTATS_REL,
    }
    for k,path in expected.items():
        if fixed.get(k)!=prep._sha256(path): raise ValueError(f'Frozen baseline mismatch: {k}')
    if fixed.get('target_representation')!='road_congestion_delay_delta_v1':
        raise ValueError('Wrong parent target representation')
    candidates=direct_ga_scenarios(root)
    if not candidates: raise ValueError(f'No GA scenarios under {root}')
    rows=[]; excluded=[]; seen={}; counts=Counter()
    for source in candidates:
        sid=source.name
        reason=eligible(source,base_hashes,completed_hashes=completed)
        reason=reason or prep._completion_reason(source,base_hashes,completed)
        if not (source/'transit_schedule.xml.gz').is_file(): reason=reason or 'missing schedule'
        if reason:
            counts['invalid_or_incomplete']+=1; excluded.append(dict(scenario=sid,reason=reason)); continue
        fp=fingerprint(source)
        if sid in prior_id and prior_id[sid]['fingerprint']!=fp:
            raise ValueError(f'ID collision with different intervention: {sid}')
        if fp in prior_fp or sid in prior_id:
            match=prior_id.get(sid,prior_fp.get(fp)); counts['overlap_'+match['split']]+=1
            excluded.append(dict(scenario=sid,reason='parent_'+match['split'],duplicate_of=match['scenario'])); continue
        if fp in seen:
            counts['duplicate_external']+=1; excluded.append(dict(scenario=sid,reason='duplicate_external',duplicate_of=seen[fp])); continue
        seen[fp]=sid
        m=prep._json(source/'scenario.json')
        if not np.isfinite(float(m['budget_used_m'])) or float(m['budget_used_m'])<0: raise ValueError(f'Invalid budget {sid}')
        rows.append(dict(scenario=sid,group='ga_trial08_seed123_test',split='test',source=str(source.resolve()),fingerprint=fp,budget_used_m=float(m['budget_used_m'])))
    if not rows: raise ValueError('No independent completed, unique scenarios remain')
    ids=[r['scenario'] for r in rows]
    fixed_files=['gnn_static/dual_nodes.csv.gz','gnn_static/dual_edge_index.npy','gnn_static/baseline_tt.npz','gnn_inputs/fixed_inputs.npz','gnn_inputs/input_metadata.json']
    hashes={f:prep._sha256(parent/f) for f in fixed_files}
    source_hashes={r['scenario']:{f:prep._sha256(Path(r['source'])/f) for f in ('network.xml.gz','link_mapping.csv.gz','interventions.json','targets/linkstats.txt.gz','transit_schedule.xml.gz','scenario.json')} for r in rows}
    config=dict(parent=str(parent),historical=str(hist),test_ga=str(root),source_sha256=source_hashes,parent_splits_sha256=prep._sha256(parent/'splits.json'),parent_manifest_sha256=prep._sha256(old_manifest),fixed_file_sha256=hashes,rows=rows,excluded=excluded)
    configfile=out/'external_preparation_config.json'
    if out.exists():
        if not a.resume or not configfile.is_file() or prep._json(configfile)!=config:
            raise ValueError('Existing external directory differs; use fresh output or exact --resume')
    else:
        out.mkdir(parents=True)
        save(configfile,config)
    for f,h in hashes.items():
        dest=out/f; dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists(): shutil.copy2(parent/f,dest)
        if prep._sha256(dest)!=h: raise ValueError(f'External fixed input differs: {f}')
    save(out/'fixed_provenance.json',fixed)
    (out/'preparation_metadata').mkdir(exist_ok=True)
    with (out/'preparation_metadata/source_manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    for name in ('logs','dynamic','targets'): (out/name).mkdir(exist_ok=True)
    n,_=prep._fixed_inputs(hist,out,baseline,hour)
    print(f'External candidates={len(candidates)}, included={len(ids)}, exclusions={dict(counts)}',flush=True)
    errors={}
    with ThreadPoolExecutor(max_workers=a.workers) as executor:
        tasks=[executor.submit(prep._process_one,Path(r['source']),out,n,hour) for r in rows]
        for i,future in enumerate(as_completed(tasks),1):
            sid,error=future.result()
            if error: errors[sid]=error; print('FAILED',sid,error,flush=True)
            if i%100==0 or i==len(tasks): print(f'Prepared {i}/{len(tasks)}; errors={len(errors)}',flush=True)
    report=dict(candidates=len(candidates),included=len(ids),exclusion_counts=dict(counts),excluded=excluded,preprocessing_errors=errors,processed_count=len(ids)-len(errors),fixed_file_sha256=hashes)
    save(out/'preparation_report.json',report)
    if errors: raise RuntimeError('External preprocessing errors; see logs and report; no evaluation started')
    # Native loader demands three nonempty lists. Parent train/val are provenance
    # only, never loaded; do not train on this evaluation-only directory.
    manifest=dict(train=old_splits['train'],val=old_splits['val'],test=ids,scenario_count=len(old_splits['train'])+len(old_splits['val'])+len(ids),evaluation_only=True,parent_train_val_ids_metadata_only=True,parent_splits=str(parent/'splits.json'))
    save(out/'splits.json',manifest)
    assert load_splits(out/'splits.json')['test']==ids
    ds=ScenarioDataset(out/'gnn_static',out/'gnn_inputs',out/'dynamic',out/'targets',ids)
    ds[0]
    print(f'READY independent test: {len(ids)} cases; {out}',flush=True)

if __name__=='__main__': main()
