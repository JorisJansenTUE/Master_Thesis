"""Run the existing spatial GA with persistent target-free TT workers."""
import argparse
import csv
import functools
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic, perf_counter
from optimization import run as ga
from optimization.hpc_overnight import actual_job_walltime_s
from optimization.surrogate.evaluation import evaluate, init_worker, provenance


def score_current(state, dataset, *, pool):
    start = perf_counter()
    archive = state['archive']
    pending = {key: archive[key] for key in state['population'] if archive[key]['fitness'] is None}
    jobs = {pool.submit(evaluate, dataset/item['scenario']): key for key,item in pending.items()}
    # Fail loudly on unexpected inference/IO/provenance errors; do not reward or
    # silently penalize implementation errors. Completed scores survive restart.
    errors = []
    for future in as_completed(jobs):
        key = jobs[future]
        try:
            score, timing, diag = future.result()
        except Exception as exc:
            item = archive[key]
            item["surrogate_error"] = f"{type(exc).__name__}: {exc}"
            item["surrogate_failed_attempts"] = item.get("surrogate_failed_attempts", 0) + 1
            errors.append(item["scenario"])
            ga._write(dataset/ga.STATE_FILE, state)
            print(f"ERROR {item['scenario']}: {exc}", flush=True)
            continue
        fitness = float(score['fitness'])
        if score['fitness_version'] != ga.FITNESS_VERSION or not math.isfinite(fitness) or not 0 <= fitness <= 1:
            raise ValueError('Invalid surrogate fitness')
        item = archive[key]
        item.pop("surrogate_error", None)
        item.update(fitness=fitness, raw_fitness=fitness, feasible=True,
            car_constraint=score['car_constraint'], components=score['components'],
            fitness_source='surrogate_tt', timings=timing, prediction_diagnostics=diag,
            evaluated_generation=state['generation'], budget_used_m=ga._json(dataset/item['scenario']/'scenario.json')['budget_used_m'])
        print(f"PREDICTED {item['scenario']} fitness={fitness:.8f} in {timing['total_s']:.2f}s", flush=True)
        ga._write(dataset/ga.STATE_FILE, state)
    t = state['surrogate_timings'].setdefault(str(state['generation']), {})
    t['scoring_wall_s'] = t.get('scoring_wall_s', 0) + perf_counter()-start
    ga._write(dataset/ga.STATE_FILE, state)
    if errors:
        raise RuntimeError(f"{len(errors)} surrogate evaluations failed; see checkpoint and log. Restart retries them.")


def diagnostics(dataset, state):
    rows = []
    for key, item in state['archive'].items():
        if item.get('fitness_source') != 'surrogate_tt':
            continue
        rows.append(dict(config_hash=key, scenario=item['scenario'], generation=item['evaluated_generation'],
            fitness_source='surrogate_tt', predicted_fitness=item['fitness'], budget_used_m=item['budget_used_m'],
            **{c['mode']+'_score':c['mode_score'] for c in item['components']},
            failed_attempts=item.get("surrogate_failed_attempts",0),
            **item['timings'], **{k:v for k,v in item['prediction_diagnostics'].items() if isinstance(v,int)}))
    if rows:
        path = dataset/'surrogate_evaluations.csv'
        tmp = path.with_suffix('.tmp')
        with tmp.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        tmp.replace(path)
    generation_rows = []
    for g, timing in state['surrogate_timings'].items():
        completed = next((h for h in state['history'] if h['generation']==int(g)), None)
        if completed is None:
            continue
        evaluated = [r for r in rows if r['generation']==int(g)]
        generation_rows.append(dict(generation=int(g), fitness_source='surrogate_tt',
            new_surrogate_evaluations=len(evaluated), reused_evaluations=state['population_size']-len(evaluated),
            failed_attempts=sum(r["failed_attempts"] for r in evaluated),
            **timing, **{k+'_sum':sum(r[k] for r in evaluated) for k in ('dynamic_s','inference_s','reconstruction_s','accessibility_s','total_s')}))
    if generation_rows:
        path = dataset/'surrogate_generation_timings.csv'
        tmp = path.with_suffix('.tmp')
        fields = list(dict.fromkeys(k for r in generation_rows for k in r))
        with tmp.open('w', newline='') as f:
            w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(generation_rows)
        tmp.replace(path)


def main():
    start = monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','baseline','reference','spatial-dir','gnn-dir','checkpoint','matsim-jar'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--warm-start', type=Path)
    p.add_argument('--java', required=True)
    for name,default in [('population',ga.POPULATION_SIZE),('generations',ga.GENERATIONS),('seed',ga.SEED),('elites',ga.ELITES),('workers',16),('threads',1)]:
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--budget',type=float,default=ga.BUDGET_M)
    p.add_argument('--immigrants',type=float,default=ga.IMMIGRANT_FRACTION)
    p.add_argument('--stop-margin-min',type=float,default=30)
    a=p.parse_args()
    if a.workers<1 or a.threads<1: p.error('Positive workers and threads required')
    a.dataset.mkdir(parents=True,exist_ok=True)
    a.no_warm_start=a.warm_start is None
    a.dry_run=False; a.skip_preflight=False
    a.evaluation_backend='surrogate_tt'
    a.evaluation_provenance=provenance(a.gnn_dir,a.checkpoint,a.baseline,a.reference,a.spatial_dir,a.matsim_jar)
    from optimization import fitness_trial08 as trial
    a.evaluation_provenance["java_wrapper"] = trial.sha(a.java)
    path=a.dataset/ga.STATE_FILE
    a.evaluation_provenance["parallel_breeding"] = "ordered_attempt_seeds_v1"
    a.evaluation_provenance["python_hash_seed"] = os.environ.get("PYTHONHASHSEED")
    def checked_state():
        state = ga._json(path)
        if state.get('evaluation_backend')!='surrogate_tt' or state.get('evaluation_provenance')!=a.evaluation_provenance:
            raise ValueError('Checkpoint backend or evaluation provenance changed; use a new dataset')
        for field in ('baseline','reference','spatial_dir','budget','seed','population','generations','elites','immigrants'):
            key={'budget':'budget_m','population':'population_size'}.get(field,field)
            v=getattr(a,field)
            if state[key] != (str(v) if isinstance(v,Path) else v):
                raise ValueError(f'Restart argument changed: {field}')
        return state
    if path.exists():
        checked_state()  # Reject incompatible checkpoints before any writes.
    deadline=start+actual_job_walltime_s()-a.stop_margin_min*60
    try:
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('spawn'), initializer=init_worker,
            initargs=(a.gnn_dir,a.checkpoint,a.reference,a.spatial_dir,a.threads)) as pool:
            if not path.exists():
                ga.initialize(a, work_pool=pool)
            state = checked_state()
            while state['phase']!='complete' and monotonic()<deadline:
                ga.advance(a,surrogate_score=functools.partial(score_current,pool=pool),work_pool=pool)
                state=ga._json(path)
                diagnostics(a.dataset,state)
    finally:
        if path.exists():
            state=ga._json(path)
            diagnostics(a.dataset,state)
            with (a.dataset/"surrogate_job_timings.csv").open("a", newline="") as f:
                w=csv.writer(f)
                if f.tell()==0: w.writerow(["slurm_job_id","elapsed_s","generation","phase"])
                w.writerow([os.environ.get("SLURM_JOB_ID", "local"),monotonic()-start,state["generation"],state["phase"]])
    print('Surrogate optimisation phase:', state['phase'], flush=True)

if __name__=='__main__':
    main()
