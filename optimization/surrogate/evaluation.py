"""Frozen TT evaluation of prepared scenarios, without MATSim targets."""
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from gnn_surrogate.dataset.dataset import FixedGraphInputs
from gnn_surrogate.evaluation.evaluate import load_model_inputs, predict_delay
from gnn_surrogate.evaluation.delay_reconstruction import reconstruct_road_travel_times
from gnn_surrogate.evaluation.evaluate_fitness import _graph_nodes, _paired_times
from gnn_surrogate.evaluation.evaluate_fitness_trial08 import FIXED, ref_and_mask, score
from gnn_surrogate.preprocessing.dynamic.scenario_features import build_scenario_feature_table, select_dynamic_features, DEFAULT_DYNAMIC_COLUMNS
from gnn_surrogate.preprocessing.targets.eligibility import mask_from_inputs
from optimization import fitness_trial08 as trial

WORKER = {}


def init_worker(gnn_dir, checkpoint, reference, spatial, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    root = Path(gnn_dir)
    data = FixedGraphInputs(root/'gnn_static', root/'gnn_inputs')
    data.dynamic_feature_names = list(DEFAULT_DYNAMIC_COLUMNS)
    model = load_model_inputs(root, checkpoint, data, 'cpu')
    if data.hour != trial.ROUTING['hour_start']:
        raise ValueError('Checkpoint hour differs from Trial08')
    with np.load(root/'gnn_static/baseline_tt.npz', allow_pickle=False) as f:
        present = f['present_mask']
    nodes = _graph_nodes(str(root/'gnn_static/dual_nodes.csv.gz'))
    ref, mask = ref_and_mask(str(reference), str(spatial))
    WORKER.update(model=model, nodes=nodes, present=present, ref=ref, mask=mask, spatial=Path(spatial))


def evaluate(scenario):
    start = perf_counter()
    scenario = Path(scenario)
    state = WORKER['model']
    data = state['data']
    table = build_scenario_feature_table(WORKER['nodes'], scenario_dir=scenario)
    x, names = select_dynamic_features(table, tuple(data.dynamic_feature_names))
    dynamic = torch.from_numpy(x)
    valid = mask_from_inputs(data.fixed['x_static'], dynamic, data.static_feature_names, names).numpy()
    if not valid.any() or not WORKER['present'][valid].all():
        raise ValueError('Missing baseline reference for eligible road links')
    t_features = perf_counter()
    pred = predict_delay(state, dynamic)
    t_inference = perf_counter()
    times = reconstruct_road_travel_times(state['baseline_tt'], state['baseline_ff'], x, names, pred, valid)
    # Match the float32 prediction arrays written by retrospective evaluate.py.
    _, linkstats, diagnostics = _paired_times(scenario, WORKER['nodes'],
        dict(valid_mask=valid, predicted_tt_s=times['predicted_tt_s'].astype(np.float32)),
        None, floor='freeflow', hour_start=data.hour)
    t_routing = perf_counter()
    result = score(scenario, WORKER['spatial'], linkstats, WORKER['ref'], WORKER['mask'])
    end = perf_counter()
    return result, dict(dynamic_s=t_features-start, inference_s=t_inference-t_features,
        reconstruction_s=t_routing-t_inference, accessibility_s=end-t_routing, total_s=end-start), diagnostics


def provenance(gnn_dir, checkpoint, baseline, reference, spatial, jar):
    root = Path(gnn_dir)
    # The completed *baseline* is an allowed fixed input; confirm it is the one
    # used by the frozen model before creating any GA candidates.
    from gnn_surrogate.preprocessing.targets.target_tensors import build_baseline_travel_times
    nodes = _graph_nodes(str(root/"gnn_static/dual_nodes.csv.gz"))
    tt, present, ff = build_baseline_travel_times(nodes, Path(baseline), trial.ROUTING["hour_start"])
    with np.load(root/"gnn_static/baseline_tt.npz", allow_pickle=False) as f:
        if (not np.array_equal(present, f["present_mask"]) or
                not np.allclose(tt, f["baseline_tt_s"], rtol=0, atol=1e-5) or
                not np.allclose(ff, f["baseline_freeflow_s"], rtol=0, atol=1e-5)):
            raise ValueError("GA baseline differs from frozen GNN baseline tensors")
    repo = Path(__file__).resolve().parents[2]
    # Hash scientific implementation, not generated outputs or unrelated files.
    import sys
    import importlib.metadata
    versions = {name: importlib.metadata.version(name) for name in ("torch", "torch-geometric", "numpy", "pandas", "scipy", "shapely", "networkx", "lxml")}
    source = {}
    for folder in ('optimization', 'gnn_surrogate', 'network_sampling', 'accessibility'):
        for p in sorted((repo/folder).rglob('*.py')):
            if p.name.startswith('inspect_') or p.name == 'verify_shortlist.py':
                continue
            source[str(p.relative_to(repo))] = trial.sha(p)
    return dict(checkpoint_path=str(Path(checkpoint).resolve()), gnn_dir=str(root.resolve()), checkpoint=trial.sha(checkpoint), fixed={f:trial.sha(root/f) for f in FIXED},
        baseline=trial.scenario_hashes(baseline), reference=trial.sha(reference),
        attachments=trial.sha(trial.mask_path(Path(reference))), spatial=trial.spatial_hashes(spatial),
        jar=trial.sha(jar), source=source, python=sys.version, dependencies=versions, floor='freeflow', backend='surrogate_tt')
