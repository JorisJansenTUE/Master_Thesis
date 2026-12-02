"""Read-only, resumable preparation of spatial Trial08 targets."""
from __future__ import annotations
import argparse, csv, hashlib, json, sqlite3, fcntl
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from optimization import fitness_trial08 as f
from optimization.fitness import _load_hexagons
from accessibility.calculations.evaluate import calculate_accessibility
from accessibility.calculations.population_metrics import load_population

from gnn_surrogate.direct_accessibility.common import read,write,fixed_hashes,VERSION,check_external_fixed,external_test_records,validate_external_source_baselines

def fingerprint(p):
    norm=[]
    for item in read(p/'interventions.json'):
        obj=dict(item)
        if isinstance(obj.get('target_link_ids'),list):
            obj['target_link_ids']=sorted(str(x) for x in obj['target_link_ids'])
        norm.append(json.dumps(obj,sort_keys=True,separators=(',',':')))
    return hashlib.sha256('\n'.join(sorted(norm)).encode()).hexdigest()

def rows_for(data, baseline):
    splits=read(data/'splits.json'); ids={}
    for split in ('train','val','test'):
        for sid in splits[split]:
            if sid in ids: raise ValueError(f'Duplicate ID {sid}')
            ids[sid]=split
    if len(ids)!=splits['scenario_count']: raise ValueError('Split count mismatch')
    with (data/'preparation_metadata/source_manifest.csv').open() as s:
        rows=list(csv.DictReader(s))
    if len(rows)!=len(ids) or set(ids)!={r['scenario'] for r in rows} or len({r['fingerprint'] for r in rows})!=len(rows):
        raise ValueError('Manifest coverage/uniqueness mismatch')
    prov=read(data/'fixed_provenance.json')
    # The source manifest records the original input-network identity,
    # not the hash of the completed baseline network used by the GNN.
    source_hash = read(baseline/'scenario.json').get('baseline_hashes', {}).get('network')
    if not source_hash:
        raise ValueError('Missing original baseline network hash in scenario.json')
    for r in rows:
        if ids[r['scenario']] != r['split']:
            raise ValueError(f'Split mismatch: {r["scenario"]}')
        if r['baseline_network_hash'] != source_hash:
            raise ValueError(f'Original baseline hash mismatch: {r["scenario"]}; '
                             f'manifest={r["baseline_network_hash"]}, expected={source_hash}')
    if prov['travel_time_hour']!=f.ROUTING['hour_start']: raise ValueError('Hour mismatch')
    return rows,prov

MODES = f.MODES
COLUMN = 'jobs_20min'

def arrays(data, spatial, hex_ids, max_jobs):
    f.validate_rows(data, spatial)
    values=[]; masks=[]
    for mode in MODES:
        d=data.loc[data['mode']==mode].set_index('hex_id').loc[list(hex_ids)]
        attached=d['attached'].to_numpy(dtype=bool)
        raw=d[COLUMN].to_numpy(dtype=np.float64)
        if (not np.isfinite(raw[attached]).all() or (raw[attached]<0).any()
                or (raw[attached]>max_jobs+1e-8).any() or not np.isnan(raw[~attached]).all()):
            raise ValueError(f'Invalid job counts/attachment for {mode}')
        values.append(np.where(attached,raw,0.)); masks.append(attached)
    return np.stack(values,axis=1), np.stack(masks,axis=1)

_CTX=None

def init(spatial, reference):
    global _CTX
    ref,mask=f.validate_reference(reference,spatial)
    pop=load_population(spatial).sort_values('hex_id')
    max_jobs=float(pd.read_csv(spatial/'jobs.csv')['jobs'].sum())
    _CTX=(spatial,ref,mask,f.sha(reference),f.sha(f.mask_path(reference)),f.spatial_hashes(spatial),
          pop.hex_id.tolist(),max_jobs)

def load_or_route(p, hashes):
    spatial,ref,mask,refsha,masksha,spatialsha,hex_ids,max_jobs=_CTX
    out=p/f.OUTPUT_DIR
    try:
        c=read(out/'fitness.json'); hexfile=out/'accessibility_by_hexagon.csv.gz'; summary=out/'sufficiency_summary.csv'
        if (c['fitness_version']!=f.FITNESS_VERSION or c['provenance']!=dict(settings=f.SETTINGS,scenario_sha256=hashes,spatial_sha256=spatialsha)
            or c['reference_sha256']!=refsha or c['baseline_attachment_sha256']!=masksha
            or c['hexagon_sha256']!=f.sha(hexfile) or c['summary_sha256']!=f.sha(summary)):
            raise ValueError('Cache provenance mismatch')
        d=_load_hexagons(hexfile)
        v,m=arrays(d,spatial,hex_ids,max_jobs)
        _,_,result=f.score_rows(d,ref,mask,spatial)
        if abs(result['fitness']-float(c['fitness']))>1e-10: raise ValueError('Cache fitness mismatch')
        return v,m,float(result['fitness']),'verified_cache'
    except (OSError,ValueError,KeyError,TypeError):
        d=calculate_accessibility(p,spatial,thresholds_min=f.THRESHOLDS,**f.ROUTING)
        v,m=arrays(d,spatial,hex_ids,max_jobs)
        _,_,result=f.score_rows(d,ref,mask,spatial)
        return v,m,float(result['fitness']),'routed'

def work(task):
    r,previous=task
    p=Path(r['source']); sid=r['scenario']
    if p.name!=sid or fingerprint(p)!=r['fingerprint']: raise ValueError(f'Scenario identity mismatch: {p}')
    status=read(p/'run_status.json')
    if status.get('state',status.get('status')) not in ('complete','completed'): raise ValueError(f'Incomplete {p}')
    hashes=f.scenario_hashes(p)
    if previous is not None and previous==hashes: return None
    v,m,fitness,source=load_or_route(p,hashes)
    if f.scenario_hashes(p)!=hashes: raise ValueError(f'Raw files changed during routing: {p}')
    return (sid,json.dumps(hashes,sort_keys=True),v.astype('<f8').tobytes(),m.tobytes(),fitness,source)

def external_rows(data, baseline, training):
    """Use the test split of the original external dataset directly."""
    rows=external_test_records(data)
    with (training/'preparation_metadata/source_manifest.csv').open() as s: original=list(csv.DictReader(s))
    sid={r['scenario'] for r in rows}; fp={r['fingerprint'] for r in rows}
    if sid & {r['scenario'] for r in original} or fp & {r['fingerprint'] for r in original}:
        raise ValueError('External test scenarios overlap the original dataset')
    validate_external_source_baselines(rows,baseline)
    # Confirm that the manifest describes the actual intervention configuration.
    failures=[]
    for r in rows:
        try:
            if fingerprint(Path(r['source']))!=r['fingerprint']:
                raise ValueError('manifest fingerprint differs from interventions.json')
        except (OSError,ValueError,TypeError) as exc:
            failures.append(f'{r["scenario"]}: {exc}')
    if failures:
        raise ValueError(f'{len(failures)} external intervention identity errors:\n'+'\n'.join(failures[:10]))
    print(f'External intervention fingerprints verified: {len(rows)}',flush=True)
    check_external_fixed(training,data)
    return rows,read(data/'fixed_provenance.json')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('gnn-dir','baseline','spatial','reference','out'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--external-training-dir',type=Path,help='Select existing external test split; original v3 dataset for overlap checks')
    p.add_argument('--workers',type=int,default=32); p.add_argument('--audit-only',action='store_true'); a=p.parse_args()
    if a.workers<1: p.error('Positive workers required')
    rows,prov=(external_rows(a.gnn_dir,a.baseline,a.external_training_dir) if a.external_training_dir else rows_for(a.gnn_dir,a.baseline))
    ref,mask=f.validate_reference(a.reference,a.spatial)
    if (f.scenario_hashes(a.baseline)!=mask['baseline_scenario_sha256'] or f.sha(a.baseline/'network.xml.gz')!=prov['baseline_network_sha256']
        or f.sha(a.baseline/'targets/linkstats.txt.gz')!=prov['baseline_linkstats_sha256'] or prov['travel_time_hour']!=f.ROUTING['hour_start']):
        raise ValueError('Baseline mismatch')
    audit=defaultdict(Counter); missing=[]
    for r in rows:
        source=Path(r['source']); out=source/f.OUTPUT_DIR
        flags=['total']
        if all((out/x).is_file() for x in ('fitness.json','accessibility_by_hexagon.csv.gz','sufficiency_summary.csv')): flags.append('candidate_trial08_spatial_cache')
        else: flags.append('requires_routing_unless_other_cache_verified')
        if (source/'accessibility/accessibility_by_hexagon.csv.gz').is_file(): flags.append('legacy_spatial_file_present_not_used')
        if not all((source/x).is_file() for x in (*f.SCENARIO_FILES,'interventions.json','run_status.json')):
            flags.append('missing_raw'); missing.append(r['scenario'])
        for key in ('total',r['split'],r['group']): audit[key].update(flags)
    print(json.dumps({'coverage':{k:dict(v) for k,v in audit.items()},'missing_raw_examples':missing[:10]},indent=2),flush=True)
    if missing: raise FileNotFoundError(f'{len(missing)} raw sources incomplete')
    if a.audit_only: return
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'.prepare.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare(a,rows,prov,ref,mask)

def prepare(a,rows,prov,ref,mask):
    init(a.spatial,a.reference)
    _,_,_,refsha,masksha,spatialsha,hex_ids,max_jobs=_CTX
    pop=load_population(a.spatial).sort_values('hex_id').population.to_numpy(dtype=np.float64)
    base,base_mask,base_fitness,_=load_or_route(a.baseline,f.scenario_hashes(a.baseline))
    if not np.isclose(np.dot(base[:,0],pop)/pop.sum(),ref.mean_car_jobs[COLUMN],rtol=0,atol=1e-8): raise ValueError('Baseline accessibility/reference mismatch')
    provenance=dict(version=VERSION,fitness_version=f.FITNESS_VERSION,settings=f.SETTINGS,reference_sha256=refsha,
        attachment_sha256=masksha,spatial_sha256=spatialsha,baseline_scenario_sha256=f.scenario_hashes(a.baseline),
        manifest_sha256=f.sha(a.gnn_dir/'preparation_metadata/source_manifest.csv'),fixed_provenance=prov,
        fixed_files=fixed_hashes(a.gnn_dir),splits_sha256=f.sha(a.gnn_dir/'splits.json'),
        external=bool(a.external_training_dir),external_training_manifest_sha256=f.sha(a.external_training_dir/'preparation_metadata/source_manifest.csv') if a.external_training_dir else None,hex_ids=hex_ids,modes=list(MODES),max_jobs=max_jobs,
        threshold_jobs=ref.threshold_jobs(COLUMN,'low'),baseline_fitness=base_fitness)
    if a.external_training_dir:
        provenance['external_training_fixed_files']=fixed_hashes(a.external_training_dir)
        provenance['external_training_fixed_provenance']=read(a.external_training_dir/'fixed_provenance.json')
    pp=a.out/'provenance.json'
    if pp.exists() and read(pp)!=provenance: raise ValueError('Output provenance changed; choose fresh output directory')
    if not pp.exists(): write(pp,provenance)
    (a.out/'summary.json').unlink(missing_ok=True)
    errors={}
    db=sqlite3.connect(a.out/'records.sqlite3')
    try:
        db.execute('CREATE TABLE IF NOT EXISTS records (sid TEXT PRIMARY KEY, hashes TEXT, jobs BLOB, attached BLOB, fitness REAL, source TEXT)')
        previous={sid:json.loads(h) for sid,h in db.execute('SELECT sid,hashes FROM records')}
        with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.spatial,a.reference)) as ex:
            futures={ex.submit(work,(r,previous.get(r['scenario']))):r['scenario'] for r in rows}
            for i,job in enumerate(as_completed(futures),1):
                sid=futures[job]
                try:
                    rec=job.result()
                    if rec is not None: db.execute('INSERT OR REPLACE INTO records VALUES (?,?,?,?,?,?)',rec)
                except Exception as e: errors[sid]=str(e); print(f'FAILED {sid}: {e}',flush=True)
                if i%50==0 or i==len(futures): db.commit(); print(f'{i}/{len(futures)} checked; errors={len(errors)}',flush=True)
        write(a.out/'errors.json',errors)
        if errors: raise RuntimeError('Incomplete targets; fix errors and resubmit')
        if set(r['scenario'] for r in rows)!={r[0] for r in db.execute('SELECT sid FROM records')}: raise ValueError('Target DB coverage mismatch')
        shape=(len(rows),len(hex_ids),len(MODES))
        jobs=np.empty(shape,dtype=np.float64); attached=np.empty(shape,dtype=bool); fitness=np.empty(len(rows)); counts=Counter()
        for i,r in enumerate(rows):
            v,m,fit,source=db.execute('SELECT jobs,attached,fitness,source FROM records WHERE sid=?',(r['scenario'],)).fetchone()
            jobs[i]=np.frombuffer(v,dtype='<f8').reshape(shape[1:]); attached[i]=np.frombuffer(m,dtype=bool).reshape(shape[1:]); fitness[i]=fit; counts[source]+=1
        # Independent check that zero-effective accessibility reproduces the production score.
        from gnn_surrogate.direct_accessibility.metrics import fitness_from_jobs
        if not np.allclose(fitness_from_jobs(jobs,pop,provenance['threshold_jobs']),fitness,rtol=0,atol=1e-10): raise ValueError('Spatial targets do not reproduce production fitness')
        if not np.isclose(fitness_from_jobs(base,pop,provenance['threshold_jobs']),base_fitness,rtol=0,atol=1e-10): raise ValueError('Baseline score mismatch')
        tmp=a.out/'targets.tmp.npz'; path=a.out/'targets.npz'
        np.savez_compressed(tmp,jobs=jobs,attached=attached,fitness=fitness,baseline=base,baseline_attached=base_mask,population=pop,
            hex_ids=np.asarray(hex_ids),modes=np.asarray(MODES),scenario_ids=np.asarray([r['scenario'] for r in rows]))
        tmp.replace(path)
        write(a.out/'summary.json',dict(count=len(rows),shape=list(shape),source_counts=dict(counts),targets_sha256=f.sha(path)))
        print(f'PASS: {shape}, {dict(counts)}',flush=True)
    finally: db.commit(); db.close()

if __name__=='__main__': main()
