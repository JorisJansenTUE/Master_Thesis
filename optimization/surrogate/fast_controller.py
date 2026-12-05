"""Lean surrogate-only controller, adapted from optimization.run.
Existing MATSim controller and previous surrogate runner are unchanged.
"""
from __future__ import annotations
import argparse
import math
import random
import json
import os
from pathlib import Path
from time import perf_counter
from optimization.run import (
    STATE_FILE, FITNESS_VERSION, OPERATOR_VERSION, DEFAULT_SETTINGS,
    SIMULATION_SETTINGS, _validate_inputs, _hash, _mask_path, _fitness_settings,
    _preflight_settings, _entry, _individual, _prepare_generation,
    _breed_one, _breed_worker, _worker_base, _json, _counts,
    configuration_hash, build_spatial_context, load_baseline, validate_individual,
    validate_reference, scenario_hashes, warm,
)
from optimization.ga import _sample_target_budget, IMMIGRANT_BUDGET_FRACTIONS
from network_sampling.dataset.generate import sample


def write_checkpoint(path, state):
    """One compact atomic checkpoint, not a rewrite for every candidate."""
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(state, separators=(',', ':'), allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def _valid(candidate, base, budget):
    return bool(candidate) and validate_individual(
        candidate, eligible=base.eligible, network=base.network,
        index=base.index, budget_m=budget)[0]


def _validate_seed(task):
    baseline, budget, candidate = task
    base, _ = _worker_base(baseline, budget)
    return _valid(candidate, base, budget)


def _sample_worker(task):
    baseline, budget, strategy, seed, settings = task
    base, _ = _worker_base(baseline, budget)
    try:
        candidate = sample(strategy, seed, base, settings)
    except (ValueError, RuntimeError):
        return None
    return candidate if _valid(candidate, base, budget) else None


def parallel_population(base, *, baseline, pool, size, budget_m, rng,
                        settings, initial=None, max_attempts=None):
    """Same strategy cycle, target-budget RNG draws and ordered acceptance.

    Never schedule more attempts than vacant slots, so no unused RNG draws
    are consumed. Workers validate independently; the controller deduplicates.
    """
    if size < 1:
        raise ValueError('size must be positive')
    settings = {**settings, 'budget_m': float(budget_m)}
    population, seen = [], set()
    def consider(candidate):
        if not candidate:
            return
        key = configuration_hash(candidate)
        if key not in seen:
            population.append(list(candidate))
            seen.add(key)
    initial = list(initial or [])
    if initial:
        tasks = [(baseline, budget_m, x) for x in initial]
        for candidate, valid in zip(initial, pool.map(_validate_seed, tasks)):
            if valid:
                consider(candidate)
            if len(population) == size:
                return population
    strategies = ('random', 'corridor', 'cluster')
    limit = size * 50 if max_attempts is None else max_attempts
    offset = rng.randrange(len(IMMIGRANT_BUDGET_FRACTIONS))
    attempt = 0
    while len(population) < size and attempt < limit:
        n = min(80, size - len(population), limit - attempt)
        tasks = []
        for i in range(attempt, attempt+n):
            seed = rng.randrange(2**31)
            local = {**settings, 'budget_m': _sample_target_budget(budget_m, i+offset, rng)}
            tasks.append((baseline, budget_m, strategies[i % len(strategies)], seed, local))
        for candidate in pool.map(_sample_worker, tasks):
            consider(candidate)
        attempt += n
    if len(population) < size:
        raise RuntimeError(f'Only {len(population)}/{size} distinct valid individuals after {attempt} attempts')
    return population

def initialize(args: argparse.Namespace, *, work_pool=None) -> dict:
    dataset = args.dataset
    backend = getattr(args, "evaluation_backend", "matsim")
    state_path = dataset / STATE_FILE
    if state_path.exists():
        raise FileExistsError(f"Existing optimisation state: {state_path}. Use 'status' or 'step'.")
    if args.population < 2 or args.generations < 1 or not 0 <= args.elites < args.population:
        raise ValueError("Population must be >=2; generations >=1; elites in [0, population)")
    if not 0 <= args.immigrants <= 1 or args.budget <= 0:
        raise ValueError("Immigrant fraction must be in [0,1], budget positive")

    warm_file = None if args.no_warm_start else args.warm_start
    _, baseline_status, warm_payload = _validate_inputs(args.baseline, args.reference,
                                                        warm_file, args.budget)
    _, mask = validate_reference(args.reference, args.spatial_dir)
    if mask['baseline_scenario_sha256'] != scenario_hashes(args.baseline):
        raise ValueError('Trial 08 reference belongs to another baseline simulation')
    baseline_score = warm._evaluate(args.baseline, args.spatial_dir, args.reference, True)
    if abs(baseline_score['fitness'] - 0.89555067) > 1e-8:
        raise ValueError('Trial 08 baseline benchmark mismatch')
    settings = {**DEFAULT_SETTINGS, "budget_m": args.budget}
    print("Loading the baseline and eligible interventions...", flush=True)
    base = load_baseline(args.baseline / "network.xml.gz",
                         args.baseline / "transit_schedule.xml.gz", settings)
    seeds = []
    historical = {}
    if warm_file is not None:
        seeds, historical = warm.load_warm_start(warm_file)
        for candidate in seeds:
            valid, reason = validate_individual(candidate, eligible=base.eligible,
                                                network=base.network, index=base.index,
                                                budget_m=args.budget)
            if not valid:
                raise ValueError(f"Warm-start individual invalid: {reason}")
        if len(seeds) > args.population:
            raise ValueError("Warm-start seed count exceeds population; use smaller warm manifest for pilot")
        for seed in warm_payload['seeds']:
            if seed['fitness'] is not None and backend == 'matsim':
                current = warm._evaluate(Path(seed['source_path']), args.spatial_dir, args.reference, True)
                if abs(current['fitness'] - float(seed['fitness'])) > 1e-8:
                    raise ValueError(f"Historical seed cache changed: {seed['scenario']}")
        print(f"Warm start: {len(historical)} historical, {len(seeds)-len(historical)} unevaluated seeds", flush=True)
    sampling_start = perf_counter()
    population = parallel_population(
        base, baseline=str(args.baseline), pool=work_pool, size=args.population, budget_m=args.budget,
        rng=random.Random(args.seed), settings=settings, initial=seeds,
    )
    sampling_s = perf_counter() - sampling_start
    fingerprints = [configuration_hash(item) for item in population]
    archive = {}
    for item, key in zip(population, fingerprints):
        historical_score = historical.get(key)
        score = historical_score if backend == "matsim" else None
        if score is not None and not math.isfinite(score):
            raise ValueError("Non-finite historical fitness")
        archive[key] = _entry(item, source="historical" if score is not None else "ga",
                              created_generation=0, fitness=score)
        if backend == "surrogate_tt" and historical_score is not None:
            archive[key]["historical_matsim_fitness"] = historical_score
        if score is not None and warm_payload is not None:
            origin = next((seed.get("scenario") for seed in warm_payload["seeds"]
                           if seed["config_hash"] == key), None)
            archive[key]["historical_scenario"] = origin
            archive[key]["historical_path"] = next(seed.get("source_path") for seed in warm_payload["seeds"] if seed["config_hash"] == key)
            archive[key]["budget_used_m"] = next(seed["budget_used_m"] for seed in warm_payload["seeds"] if seed["config_hash"] == key)

    state = {
        "version": 1,
        "operator_version": OPERATOR_VERSION,
        "preflight": ({"enabled": False, "jar": None, "java": args.java}
                      if args.dry_run else _preflight_settings(
                          None if args.skip_preflight else args.matsim_jar,
                          java=args.java)),
        "fitness_version": FITNESS_VERSION,
        "fitness_settings": _fitness_settings(),
        "baseline": str(args.baseline),
        "baseline_hashes": _json(args.baseline / "scenario.json")["baseline_hashes"],
        "reference": str(args.reference),
        "reference_sha256": _hash(args.reference),
        "attachment_sha256": _hash(_mask_path(args.reference)),
        "spatial_dir": str(args.spatial_dir),
        "expected_simulation": {field: baseline_status.get(field)
                                for field in SIMULATION_SETTINGS},
        "budget_m": args.budget,
        "seed": args.seed,
        "population_size": args.population,
        "generations": args.generations,
        "elites": args.elites,
        "immigrants": args.immigrants,
        "generation": 0,
        "phase": "waiting",
        "population": fingerprints,
        "archive": archive,
        "history": [],
    }
    if backend == "surrogate_tt":
        state["evaluation_backend"] = backend
        state["evaluation_provenance"] = args.evaluation_provenance
        state["surrogate_timings"] = {}
    # Use the same physical cost calculation as the GA; no routing changes.
    from network_sampling.sampling.random import intervention_length
    lengths = [intervention_length(item, base.index) for item in population]
    print(f"Initial intervention lengths (km): min={min(lengths)/1000:.2f}, mean={sum(lengths)/len(lengths)/1000:.2f}, max={max(lengths)/1000:.2f}", flush=True)
    needed = sum(archive[key]["fitness"] is None for key in fingerprints)
    print(f"Generation 0: {len(population)} individuals, {len(population)-needed} known, "
          f"{needed} new {backend} evaluations")
    if args.dry_run:
        print("DRY RUN: No scenario files or optimisation state written.")
        return
    check = state["preflight"]
    prep_start = perf_counter()
    manifest = _prepare_generation(
        state, dataset, base,
        matsim_jar=Path(check["jar"]) if check["enabled"] else None,
        java=check["java"], pool=work_pool,
    )
    if backend == "surrogate_tt":
        state["surrogate_timings"]["0"] = {"preparation_s": perf_counter()-prep_start,
                                           "initial_sampling_s": sampling_s}
    write_checkpoint(state_path, state)
    print(f"State: {state_path}\nSubmit manifest: {manifest}")
    print("No MATSim simulations were launched.")
    return state


def _offspring(state: dict, base, *, diagnostics: dict | None = None,
               provenance: dict | None = None, pool=None) -> list:
    """Elitism, spatial crossover, predominantly local mutation, and immigrants.

    Candidate order is deterministic for the seed/generation. Connectivity
    preflight happens in _prepare_generation, before state/manifest publication.
    """
    diagnostics = diagnostics if diagnostics is not None else {}
    provenance = provenance if provenance is not None else {}
    archive = state["archive"]
    ranked = sorted(state["population"], key=lambda key: (-archive[key]["fitness"], key))
    target_size = state["population_size"]
    elite_keys = ranked[:state["elites"]]
    next_population = [_individual(archive[key]["interventions"]) for key in elite_keys]
    seen = set(elite_keys)
    next_generation = state["generation"] + 1
    rng = random.Random(f"ga:{state['seed']}:{next_generation}")
    settings = {**DEFAULT_SETTINGS, "budget_m": state["budget_m"]}
    context = build_spatial_context(base.eligible, base.index)
    immigrant_count = min(target_size - len(next_population),
                          math.ceil(target_size * state["immigrants"]))
    goal = target_size - immigrant_count

    attempts = 0
    breeding_start = perf_counter()
    if pool is not None:
        # Only the current population is needed by workers, never the full archive.
        breeding_state = {"baseline": state["baseline"], "budget_m": state["budget_m"],
                          "population": state["population"],
                          "archive": {key: {"fitness": archive[key]["fitness"],
                                            "interventions": archive[key]["interventions"]}
                                      for key in state["population"]}}
        print(f"Generating {max(0, goal-len(next_population))} evolutionary offspring in parallel", flush=True)
    while len(next_population) < goal and attempts < target_size * 100:
        if pool is None:
            child, ancestry = _breed_one(state, base, context, rng, diagnostics)
            results = [(child, ancestry, {})]
        else:
            # Fixed batch size and ordered results make the RNG/acceptance order
            # independent of worker count and completion order. This changes the
            # exact trajectory relative to the original single RNG stream.
            n = min(80, goal-len(next_population), target_size*100-attempts)
            seeds = [rng.getrandbits(64) for _ in range(n)]
            results = pool.map(_breed_worker, [breeding_state]*n, seeds)
        for child, ancestry, diag in results:
            attempts += 1
            for name, value in diag.items():
                diagnostics[name] = diagnostics.get(name, 0) + value
            if child is None:
                continue
            key = configuration_hash(child)
            if key in seen or not child:
                diagnostics["duplicate_or_empty"] = diagnostics.get("duplicate_or_empty", 0) + 1
                continue
            next_population.append(child)
            seen.add(key)
            diagnostics["accepted_evolutionary"] = diagnostics.get("accepted_evolutionary", 0) + 1
            provenance[key] = ancestry

    diagnostics["breeding_attempts"] = attempts
    if pool is not None:
        diagnostics["breeding_s"] = perf_counter() - breeding_start
    immigrant_start = perf_counter()
    if len(next_population) < target_size:
        evolution_count = len(next_population)
        next_population = parallel_population(
            base, baseline=state["baseline"], pool=pool, size=target_size, budget_m=state["budget_m"],
            rng=rng, settings=settings, initial=next_population,
        )
        diagnostics["immigrants"] = len(next_population) - evolution_count
        for child in next_population[evolution_count:]:
            provenance[configuration_hash(child)] = {"operator": "immigrant", "parents": []}
    if pool is not None:
        diagnostics["immigrant_sampling_s"] = perf_counter() - immigrant_start
    return next_population


def advance(args: argparse.Namespace, state, *, surrogate_score, work_pool) -> dict:
    dataset = args.dataset
    state_path = dataset / STATE_FILE
    if state["fitness_version"] != FITNESS_VERSION or state["version"] != 1:
        raise ValueError("Unsupported optimisation checkpoint/fitness version")
    if state.get("operator_version") != OPERATOR_VERSION:
        raise ValueError("This checkpoint uses different GA operators. Start a new dataset/run.")
    if state["fitness_settings"] != _fitness_settings():
        raise ValueError("Current fitness settings differ from this optimisation run")
    backend = state.get("evaluation_backend", "matsim")
    if (backend == "surrogate_tt") != (surrogate_score is not None):
        raise ValueError("Wrong evaluation backend for this checkpoint")
    step_start = perf_counter()
    if state["phase"] == "complete":
        return state
    surrogate_score(state, dataset)
    counts = _counts(state, dataset)
    if counts["scored"] != state["population_size"]:
        raise RuntimeError("Surrogate generation incomplete")

    entries = [state['archive'][key] for key in state['population']]
    scores = [entry['fitness'] for entry in entries]
    segments = [{iv['segment_id'] for iv in entry['interventions']} for entry in entries]
    similarities = [len(a & b)/len(a | b) if a | b else 1.0
                    for i,a in enumerate(segments) for b in segments[i+1:]]
    lengths = []
    for entry in entries:
        path = dataset / entry['scenario'] if entry['scenario'] else Path(entry['historical_path'])
        value = entry.get('budget_used_m')
        if value is None:
            value = _json(path/'scenario.json')['budget_used_m']
        lengths.append(float(value)/1000)
    valid_indices = [i for i, score in enumerate(scores) if score >= 0]
    ranked_valid = sorted(valid_indices, key=lambda i: (-scores[i], state['population'][i]))
    top = ranked_valid[:10]
    summary = {
        'mean_successful_fitness': (sum(scores[i] for i in valid_indices) / len(valid_indices)
                                    if valid_indices else None),
        'best_budget_km': lengths[ranked_valid[0]] if ranked_valid else None,
        'top10_mean_budget_km': sum(lengths[i] for i in top) / len(top) if top else None,
        'n_budget_ge25km': sum(v >= 25 for v in lengths),
        'n_successful_ge25km': sum(lengths[i] >= 25 for i in valid_indices),
        'n_budget_ge40km': sum(v >= 40 for v in lengths),
        'mean_budget_km': sum(lengths)/len(lengths),
        'max_budget_km': max(lengths),
        'mean_segment_jaccard': sum(similarities)/len(similarities),
        'failed_evaluations': sum(score < 0 for score in scores),
        'preflight_rejections': state.get('preflight_stats', {}).get(str(state['generation']), {}).get('rejected',0),
        "generation": state["generation"],
        "best_fitness": max(scores),
        "mean_fitness": sum(scores) / len(scores),
        "unique_individuals": len(set(state["population"])),
        "evaluated_individuals": len(scores),
        "new_simulations": sum(
            state["archive"][key]["created_generation"] == state["generation"]
            and state["archive"][key]["source"] == "ga"
            and state["archive"][key]["fitness"] >= 0
            for key in state["population"]
        ),
    }
    if backend == "surrogate_tt":
        summary["new_simulations"] = 0
        timing = state["surrogate_timings"].setdefault(str(state["generation"]), {})
        timing["scored_step_s"] = timing.get("scored_step_s", 0) + perf_counter()-step_start
    if not any(item["generation"] == state["generation"] for item in state["history"]):
        state["history"].append(summary)
    state.setdefault("surrogate_populations", {})[str(state["generation"])] = list(state["population"])
    print(f"Completed generation {state['generation']}: best={summary['best_fitness']:.6f}, "
          f"mean={summary['mean_fitness']:.6f}; mean budget={summary['mean_budget_km']:.2f} km; "
          f"mean segment Jaccard={summary['mean_segment_jaccard']:.3f}; "
          f"best budget={summary['best_budget_km']} km; "
          f">=25 km: {summary['n_successful_ge25km']}/{summary['n_budget_ge25km']} successful", flush=True)
    if state["generation"] + 1 == state["generations"]:
        state["phase"] = "complete"
        return state

    # Prepare the next generation before publishing the checkpoint. A failure
    # during preparation leaves the previous checkpoint retriable and existing
    # scenario folders reusable via their deterministic hashes.
    baseline = Path(state["baseline"])
    if _json(baseline / "scenario.json").get("baseline_hashes") != state["baseline_hashes"]:
        raise ValueError("Source baseline changed since the optimisation was initialized")
    base_settings = {**DEFAULT_SETTINGS, "budget_m": state["budget_m"]}
    base = load_baseline(baseline / "network.xml.gz",
                         baseline / "transit_schedule.xml.gz", base_settings)
    operator_start = perf_counter()
    diag, provenance = {}, {}
    next_population = _offspring(state, base, diagnostics=diag, provenance=provenance, pool=work_pool)
    # The durable checkpoint still represents the previous generation.
    # No in-memory archive copy: on preparation failure, restart from disk.
    parent_keys = list(state["population"])
    previous_generation = state["generation"]
    next_state = state
    next_state["generation"] += 1
    next_state["population"] = [configuration_hash(x) for x in next_population]
    for item, key in zip(next_population, next_state["population"]):
        if key not in next_state["archive"]:
            next_state["archive"][key] = _entry(
                item, source="ga", created_generation=next_state["generation"],
                ancestry=provenance.get(key),
            )
    if backend == "surrogate_tt":
        timing = next_state["surrogate_timings"][str(previous_generation)]
        timing["operator_s"] = perf_counter()-operator_start
        for name in ("breeding_s", "immigrant_sampling_s"):
            if name in diag:
                timing[name] = diag[name]
    prep_start = perf_counter()
    check = next_state["preflight"]
    manifest = _prepare_generation(
        next_state, dataset, base, parent_keys=parent_keys,
        matsim_jar=Path(check["jar"]) if check["enabled"] else None,
        java=check["java"], pool=work_pool,
    )
    if backend == "surrogate_tt":
        next_state["surrogate_timings"][str(next_state["generation"])] = {"preparation_s": perf_counter()-prep_start}
    print(f"Prepared generation {next_state['generation']} with "
          f"{sum(next_state['archive'][k]['fitness'] is None for k in next_state['population'])} "
          f"new {backend} evaluations.")
    print("Prepared manifest:", manifest)
    return next_state

