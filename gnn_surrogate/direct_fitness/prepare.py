"""Build one Trial08 scalar per original scenario, without writing into MATSim folders."""
from __future__ import annotations
import argparse, csv, hashlib, json, sqlite3, math, random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from optimization import fitness_trial08 as f
from optimization.fitness import _load_hexagons
from accessibility.calculations.evaluate import calculate_accessibility


def read(p): return json.loads(Path(p).read_text())
def write(p, obj):
    p = Path(p); tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n'); tmp.replace(p)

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

_CTX=None

def init(spatial, reference):
    global _CTX
    ref,mask=f.validate_reference(reference,spatial)
    _CTX=(spatial,ref,mask,f.sha(reference),f.sha(f.mask_path(reference)),f.spatial_hashes(spatial))

def score(task):
    r,existing,historical=task
    spatial,ref,mask,refsha,masksha,spatialsha=_CTX
    p=Path(r['source']); sid=r['scenario']
    if p.name!=sid or fingerprint(p)!=r['fingerprint']: raise ValueError(f'Scenario identity mismatch: {p}')
    status=read(p/'run_status.json')
    if status.get('state',status.get('status')) not in ('complete','completed'): raise ValueError(f'Incomplete {p}')
    hashes=f.scenario_hashes(p)
    if existing is not None and existing['scenario_sha256']==hashes and 0<=float(existing['fitness'])<=1:
        return existing
    # Accept only production cache with exactly matching inputs and reference.
    out=p/f.OUTPUT_DIR; source='routed'
    try:
        c=read(out/'fitness.json'); hexfile=out/'accessibility_by_hexagon.csv.gz'; summary=out/'sufficiency_summary.csv'
        if (c['fitness_version']!=f.FITNESS_VERSION or c['provenance']!=dict(settings=f.SETTINGS,scenario_sha256=hashes,spatial_sha256=spatialsha)
            or c['reference_sha256']!=refsha or c['baseline_attachment_sha256']!=masksha
            or c['hexagon_sha256']!=f.sha(hexfile) or c['summary_sha256']!=f.sha(summary)):
            raise ValueError('Cache provenance mismatch')
        d=_load_hexagons(hexfile)
        _,_,result=f.score_rows(d,ref,mask,spatial); source='verified_cache'
        if abs(result['fitness']-float(c['fitness']))>1e-10: raise ValueError('Cache score mismatch')
    except (OSError,ValueError,KeyError,TypeError):
        if historical is not None:
            return {**r,'fitness':historical['fitness'], 'label_source':'historical_table_validated_sample', 'scenario_sha256':hashes}
        d=calculate_accessibility(p,spatial,thresholds_min=f.THRESHOLDS,**f.ROUTING)
        _,_,result=f.score_rows(d,ref,mask,spatial); source='routed'
    return {**r,'fitness':float(result['fitness']), 'label_source':source,'scenario_sha256':hashes}

def read_historical(path, rows, spatial, ref, baseline_result, baseline):
    """Check experiment-level provenance and row consistency; individual old raw hashes are unavailable."""
    import pandas as pd
    experiment=path.parent/'experiment.json'
    trial=read(experiment); cfg=trial['new_settings']
    expected={'MODE_WEIGHTS':f.SETTINGS['mode_weights'], 'SUFFICIENCY_FRACTION':0.5,
              'SHORTFALL_EXPONENT':2, 'CAR_CONSTRAINT_ENABLED':False, 'CAR_PARKING_PENALTY_S':0}
    for key in ('hour_start','linkstats_statistic','bike_speed_m_s','pt_transfer_penalty_s','origin_snap_m','job_snap_m','car_parking_penalty_s'):
        expected[key.upper()]=f.SETTINGS[key]
    if any(cfg[k]!=v for k,v in expected.items()) or {float(k):v for k,v in cfg['TIME_WEIGHTS'].items()}!={20.:1.}:
        raise ValueError('Historical experiment settings differ from Trial08')
    for key, name in [('population_sha256','population_by_hexagon.csv'),('spatial_origins_sha256','origins.csv'),('spatial_jobs_sha256','jobs.csv')]:
        if trial[key]!=f.sha(spatial/name): raise ValueError(f'Historical spatial mismatch: {name}')
    if abs(trial['common_low_threshold_jobs']-.5*next(iter(ref.mean_car_jobs.values())))>1e-6:
        raise ValueError('Historical sufficiency threshold mismatch')
    if abs(trial['baseline_score']['raw_fitness']-baseline_result['fitness'])>1e-8 or abs(baseline_result['fitness']-.895550672348684)>1e-8:
        raise ValueError('Historical baseline fitness mismatch')
    for mode in f.MODES:
        old=next(c['score'] for c in trial['baseline_score']['components'] if c['mode']==mode)
        new=next(c['mode_score'] for c in baseline_result['components'] if c['mode']==mode)
        if abs(old-new)>1e-8: raise ValueError(f'Historical baseline {mode} mismatch')
    baseline_source=Path(trial['baseline_source'])
    if baseline_source.parent.parent.resolve()!=baseline.resolve(): raise ValueError('Historical baseline source differs')
    if baseline_source.is_file() and f.sha(baseline_source)!=trial['baseline_source_sha256']:
        raise ValueError('Historical baseline accessibility file changed')
    wanted={Path(r['source']).resolve():r for r in rows}
    records={}
    for row in pd.read_csv(path).itertuples():
        source=Path(row.source); scenario=source.parent.parent if source.parent.name=='accessibility' else source.parent
        if scenario.name!=row.scenario: raise ValueError(f'Historical source/scenario mismatch: {source}')
        scenario=scenario.resolve()
        if scenario not in wanted: continue
        if wanted[scenario]['scenario']!=row.scenario or scenario in records:
            raise ValueError(f'Duplicate or mismatched historical row: {scenario}')
        values={k:float(getattr(row,k)) for k in ('fitness','car_score','bike_score','pt_score')}
        if any(not math.isfinite(v) or not 0<=v<=1 for v in values.values()) or abs(values['fitness']-sum(values[m+'_score'] for m in f.MODES)/3)>1e-8:
            raise ValueError(f'Invalid historical score: {scenario}')
        records[scenario]=values
    if not records: raise ValueError('No matching historical fitness rows')
    return records, {'table_sha256':f.sha(path),'experiment_sha256':f.sha(experiment),'match_count':len(records), 'sample_seed':42,'sample_per_group_split':8,'tolerance':1e-8}


def check_historical(task):
    r, old=task
    spatial,ref,mask,*_=_CTX
    p=Path(r['source'])
    if p.name!=r['scenario'] or fingerprint(p)!=r['fingerprint']: raise ValueError(f'Scenario identity mismatch: {p}')
    d=calculate_accessibility(p,spatial,thresholds_min=f.THRESHOLDS,**f.ROUTING)
    _,_,result=f.score_rows(d,ref,mask,spatial)
    actual={'fitness':float(result['fitness']), **{c['mode']+'_score':float(c['mode_score']) for c in result['components']}}
    return {'scenario':r['scenario'],'group':r['group'],'split':r['split'],'historical':old,'recomputed':actual,
            'max_abs_error':max(abs(actual[k]-old[k]) for k in actual)}


def validate_historical_sample(rows, records, a):
    rng=random.Random(42); strata=defaultdict(list)
    for r in rows:
        path=Path(r['source']).resolve()
        if path in records: strata[(r['group'],r['split'])].append((r,records[path]))
    tasks=[]
    for k in sorted(strata):
        items=sorted(strata[k],key=lambda t:t[0]['scenario'])
        tasks.extend(rng.sample(items,min(8,len(items))))
    print(f'Validating historical scores from raw MATSim: {len(tasks)} scenarios across {len(strata)} strata',flush=True)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.spatial,a.reference)) as ex:
        checks=list(ex.map(check_historical,tasks))
    errors=[r for r in checks if r['max_abs_error']>1e-8]
    write(a.out/'historical_validation.json',{'sample_count':len(checks),'strata_count':len(strata),'failed':len(errors),'checks':checks})
    if errors: raise ValueError(f'{len(errors)} historical scores failed fresh validation; see historical_validation.json. Do not reuse the table.')
    print(f'PASS historical sample: {len(checks)}; maximum absolute discrepancy {max(r["max_abs_error"] for r in checks):.3g}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('gnn-dir','baseline','spatial','reference','out'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--historical-scores',type=Path); p.add_argument('--workers',type=int,default=16)
    p.add_argument('--audit-only',action='store_true'); p.add_argument('--use-historical',action='store_true'); a=p.parse_args()
    if a.workers<1: p.error('--workers must be positive')
    rows,prov=rows_for(a.gnn_dir, a.baseline); ref,mask=f.validate_reference(a.reference,a.spatial)
    if f.scenario_hashes(a.baseline)!=mask['baseline_scenario_sha256'] or f.sha(a.baseline/'network.xml.gz')!=prov['baseline_network_sha256']:
        raise ValueError('Baseline mismatch')
    if f.sha(a.baseline/'targets/linkstats.txt.gz')!=prov['baseline_linkstats_sha256']: raise ValueError('Baseline linkstats mismatch')
    # Audit historical table coverage by canonical source, not by short scenario ID.
    historical=set()
    if a.historical_scores and a.historical_scores.is_file():
        import pandas as pd
        for row in pd.read_csv(a.historical_scores).itertuples():
            path=Path(row.source); path=path.parent.parent if path.parent.name=='accessibility' else path.parent
            if path.name==row.scenario: historical.add(path.resolve())
    audit=Counter(); by_split={k:Counter() for k in ('train','val','test')}
    missing=[]
    for r in rows:
        source=Path(r['source']); flags=['total']
        cache=(source/f.OUTPUT_DIR/'fitness.json').is_file()
        table=source.resolve() in historical if historical else False
        if cache: flags.append('candidate_production_cache')
        if table: flags.append('historical_table_match')
        if cache and table: flags.append('both_cache_and_table')
        if not cache and not table: flags.append('neither_cache_nor_table')
        if not all((source/x).is_file() for x in (*f.SCENARIO_FILES,'interventions.json','run_status.json')):
            flags.append('missing_raw'); missing.append(r['scenario'])
        for k in flags: audit[k]+=1; by_split[r['split']][k]+=1
    print(json.dumps({'total':dict(audit),'by_split':{k:dict(v) for k,v in by_split.items()},'missing_raw_examples':missing[:10]},indent=2),flush=True)
    if missing: raise FileNotFoundError(f'{len(missing)} raw sources incomplete; cannot silently drop scenarios')
    if a.audit_only: return
    a.out.mkdir(parents=True,exist_ok=True)
    # Recompute baseline and verify historical table before publishing labels.
    base=calculate_accessibility(a.baseline,a.spatial,thresholds_min=f.THRESHOLDS,**f.ROUTING)
    _,_,base_result=f.score_rows(base,ref,mask,a.spatial); baseline=float(base_result['fitness'])
    historic_records={}; historic_meta=None
    if a.use_historical:
        if not a.historical_scores or not a.historical_scores.is_file(): raise FileNotFoundError('Historical score table missing')
        historic_records,historic_meta=read_historical(a.historical_scores,rows,a.spatial,ref,base_result,a.baseline)
        validate_historical_sample(rows,historic_records,a)
    provenance=dict(fitness_version=f.FITNESS_VERSION,settings=f.SETTINGS,reference_sha256=f.sha(a.reference),
        attachment_sha256=f.sha(f.mask_path(a.reference)),spatial_sha256=f.spatial_hashes(a.spatial),
        splits_sha256=f.sha(a.gnn_dir/'splits.json'),manifest_sha256=f.sha(a.gnn_dir/'preparation_metadata/source_manifest.csv'),fixed_provenance=prov)
    if historic_meta is not None: provenance['historical_reuse']=historic_meta
    pp=a.out/'provenance.json'
    if pp.exists() and read(pp)!=provenance: raise ValueError('Existing labels use different provenance; choose new output')
    if not pp.exists(): write(pp,provenance)
    # Publish a completion marker only after a fully successful run.
    (a.out/'summary.json').unlink(missing_ok=True)
    # One small resumable database rather than thousands of per-scenario files.
    # Never submit two preparation jobs writing to the same output directory.
    good={}; errors={}
    db=sqlite3.connect(a.out/'records.sqlite3')
    try:
        db.execute('CREATE TABLE IF NOT EXISTS records (scenario TEXT PRIMARY KEY, payload TEXT NOT NULL)')
        previous={sid:json.loads(payload) for sid,payload in db.execute('SELECT scenario,payload FROM records')}
        with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.spatial,a.reference)) as ex:
            tasks={}
            for r in rows:
                old=previous.get(r['scenario'])
                if old and any(old.get(k)!=v for k,v in r.items()): raise ValueError(f'Changed record {r["scenario"]}')
                tasks[ex.submit(score,(r,old,historic_records.get(Path(r["source"]).resolve())))]=r['scenario']
            for i,job in enumerate(as_completed(tasks),1):
                sid=tasks[job]
                try:
                    rec=job.result(); good[sid]=rec
                    db.execute('INSERT OR REPLACE INTO records VALUES (?,?)',(sid,json.dumps(rec,allow_nan=False)))
                except Exception as e: errors[sid]=str(e); print(f'FAILED {sid}: {e}',flush=True)
                if i%100==0 or i==len(tasks):
                    db.commit(); print(f'{i}/{len(tasks)} complete, errors={len(errors)}',flush=True)
    finally:
        db.commit(); db.close()
    write(a.out/'errors.json',errors)
    if errors: raise RuntimeError('Incomplete labels; see errors.json, fix and resubmit')
    fields=['scenario','split','group','source','fingerprint','fitness','delta_fitness','label_source']
    path=a.out/'fitness_targets.csv'; tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as s:
        w=csv.DictWriter(s,fieldnames=fields,extrasaction='ignore'); w.writeheader()
        for r in rows:
            rec=good[r['scenario']]; w.writerow({**rec,'delta_fitness':rec['fitness']-baseline})
    tmp.replace(path)
    write(a.out/'summary.json',dict(count=len(good),baseline_fitness=baseline,source_counts=dict(Counter(r['label_source'] for r in good.values())),targets_sha256=f.sha(path)))
    print('PASS: all labels generated',flush=True)

if __name__=='__main__': main()
