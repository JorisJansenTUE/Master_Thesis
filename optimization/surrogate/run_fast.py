"""Run the frozen morning TT GA with compact generation-level checkpoints."""
import argparse
import csv
import functools
import math
import multiprocessing as mp
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic, perf_counter
from optimization import run as ga
from optimization.hpc_overnight import actual_job_walltime_s
from optimization.surrogate.evaluation import evaluate, init_worker, provenance
from optimization.surrogate import fast_controller as fast


def score_current(state, dataset, *, pool):
    start = perf_counter()
    archive = state['archive']
    pending = {key: archive[key] for key in state['population'] if archive[key]['fitness'] is None}
    jobs = {pool.submit(evaluate, dataset/item['scenario']): key for key,item in pending.items()}
    errors = []
    for future in as_completed(jobs):
        key = jobs[future]
        item = archive[key]
        try:
            score, timing, _ = future.result()
            fitness = float(score['fitness'])
            if score['fitness_version'] != ga.FITNESS_VERSION or not math.isfinite(fitness) or not 0 <= fitness <= 1:
                raise ValueError('Invalid surrogate fitness')
            budget = ga._json(dataset/item['scenario']/'scenario.json')['budget_used_m']
            components = [{'mode': c['mode'], 'mode_score': c['mode_score']} for c in score['components']]
        except Exception as exc:
            item['surrogate_error'] = f'{type(exc).__name__}: {exc}'
            item['surrogate_failed_attempts'] = item.get('surrogate_failed_attempts', 0) + 1
            errors.append(item['scenario'])
            print(f"ERROR {item['scenario']}: {exc}", flush=True)
            continue
        item.pop('surrogate_error', None)
        item.update(fitness=fitness, raw_fitness=fitness, feasible=True,
                    components=components, fitness_source='surrogate_tt', timings=timing,
                    evaluated_generation=state['generation'], budget_used_m=budget)
    t = state['surrogate_timings'].setdefault(str(state['generation']), {})
    t['scoring_wall_s'] = t.get('scoring_wall_s', 0) + perf_counter()-start
    print(f"Scored {len(pending)-len(errors)}/{len(pending)} new candidates in {perf_counter()-start:.2f}s", flush=True)
    if errors:
        # Only abnormal scoring failures require a mid-generation checkpoint.
        fast.write_checkpoint(dataset/ga.STATE_FILE, state)
        raise RuntimeError(f'{len(errors)} surrogate evaluations failed; restart retries them')


def _csv(path, fields, rows):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def diagnostics(dataset, state):
    """Export only the scored candidates, population history and timing tables."""
    rows = []
    grouped = defaultdict(list)
    for key, item in state['archive'].items():
        if item.get('fitness_source') != 'surrogate_tt':
            continue
        row = dict(config_hash=key, scenario=item['scenario'], generation=item['evaluated_generation'],
                   fitness_source='surrogate_tt', predicted_fitness=item['fitness'], budget_used_m=item['budget_used_m'],
                   **{c['mode']+'_score':c['mode_score'] for c in item['components']},
                   failed_attempts=item.get('surrogate_failed_attempts',0), **item['timings'])
        rows.append(row)
        grouped[row['generation']].append(row)
    if rows:
        _csv(dataset/'surrogate_evaluations.csv', list(dict.fromkeys(k for r in rows for k in r)), rows)
    generation_rows = []
    completed = {h['generation'] for h in state['history']}
    for g, timing in sorted(state['surrogate_timings'].items(), key=lambda p:int(p[0])):
        if int(g) not in completed:
            continue
        evaluated = grouped[int(g)]
        generation_rows.append(dict(generation=int(g), fitness_source='surrogate_tt',
            new_surrogate_evaluations=len(evaluated), reused_evaluations=state['population_size']-len(evaluated),
            failed_attempts=sum(r['failed_attempts'] for r in evaluated), **timing,
            **{k+'_sum':sum(r[k] for r in evaluated) for k in ('dynamic_s','inference_s','reconstruction_s','accessibility_s','total_s')}))
    if generation_rows:
        _csv(dataset/'surrogate_generation_timings.csv', list(dict.fromkeys(k for r in generation_rows for k in r)), generation_rows)
    if state['history']:
        ga._write_history(dataset, state['history'])
        ga._write_best(dataset, state)
    members = []
    for g, keys in sorted(state.get('surrogate_populations', {}).items(), key=lambda p:int(p[0])):
        for slot, key in enumerate(keys):
            item = state['archive'][key]
            members.append(dict(generation=int(g), slot=slot, config_hash=key, scenario=item['scenario'],
                                predicted_fitness=item['fitness'], evaluated_generation=item['evaluated_generation']))
    if members:
        _csv(dataset/'surrogate_population_membership.csv', list(members[0]), members)


def main():
    start = monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','baseline','reference','spatial-dir','gnn-dir','checkpoint','matsim-jar'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--warm-start', type=Path)
    p.add_argument('--java', required=True)
    for name,default in [('population',ga.POPULATION_SIZE),('generations',ga.GENERATIONS),('seed',321),('elites',ga.ELITES),('workers',32),('threads',2),('export-every',20)]:
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--budget',type=float,default=ga.BUDGET_M)
    p.add_argument('--immigrants',type=float,default=ga.IMMIGRANT_FRACTION)
    p.add_argument('--stop-margin-min',type=float,default=30)
    a=p.parse_args()
    if a.workers<1 or a.threads<1 or a.export_every<0:
        p.error('Positive workers and threads; nonnegative export interval (0 = final only)')
    a.dataset.mkdir(parents=True,exist_ok=True)
    a.no_warm_start=a.warm_start is None
    a.dry_run=False; a.skip_preflight=False
    a.evaluation_backend='surrogate_tt'
    a.evaluation_provenance=provenance(a.gnn_dir,a.checkpoint,a.baseline,a.reference,a.spatial_dir,a.matsim_jar)
    from optimization import fitness_trial08 as trial
    a.evaluation_provenance['java_wrapper'] = trial.sha(a.java)
    path=a.dataset/ga.STATE_FILE
    a.evaluation_provenance['parallel_breeding'] = 'ordered_attempt_seeds_v1'
    a.evaluation_provenance['parallel_population'] = 'ordered_sampler_attempts_v1'
    a.evaluation_provenance['controller'] = 'lean_generation_checkpoint_v1'
    a.evaluation_provenance['python_hash_seed'] = os.environ.get('PYTHONHASHSEED')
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
    # Do not export or overwrite incompatible legacy checkpoints on error.
    state = checked_state() if path.exists() else None
    deadline=start+actual_job_walltime_s()-a.stop_margin_min*60
    normal_exit = False
    try:
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('spawn'), initializer=init_worker,
            initargs=(a.gnn_dir,a.checkpoint,a.reference,a.spatial_dir,a.threads)) as pool:
            if state is None:
                state=fast.initialize(a, work_pool=pool)
            while state['phase']!='complete' and monotonic()<deadline:
                gen = state['generation']
                step = perf_counter()
                state=fast.advance(a,state,surrogate_score=functools.partial(score_current,pool=pool),work_pool=pool)
                t=state['surrogate_timings'][str(gen)]
                t['controller_step_s']=perf_counter()-step
                before=perf_counter()
                fast.write_checkpoint(path,state)
                t['checkpoint_s']=perf_counter()-before
                t['controller_step_with_checkpoint_s']=perf_counter()-step
                print(f"Generation {gen}: checkpoint={t['checkpoint_s']:.2f}s; controller step={t['controller_step_with_checkpoint_s']:.2f}s",flush=True)
                if state['phase']!='complete' and a.export_every and (gen+1)%a.export_every==0:
                    diagnostics(a.dataset,state)
            normal_exit=True
    finally:
        if path.exists():
            if normal_exit:
                # Persist the last measured checkpoint duration, not yet in its own snapshot.
                fast.write_checkpoint(path,state)
            else:
                # Never publish an in-memory half-prepared next generation.
                state=checked_state()
            diagnostics(a.dataset,state)
            with (a.dataset/'surrogate_job_timings.csv').open('a',newline='') as f:
                w=csv.writer(f)
                if f.tell()==0: w.writerow(['slurm_job_id','elapsed_s','generation','phase'])
                w.writerow([os.environ.get('SLURM_JOB_ID','local'),monotonic()-start,state['generation'],state['phase']])
    print('Surrogate optimisation phase:',state['phase'],flush=True)

if __name__=='__main__':
    main()
