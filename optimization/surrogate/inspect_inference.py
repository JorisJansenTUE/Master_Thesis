"""Compare a few real ranking scenarios using only their preparation files."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path
import pandas as pd
from optimization.surrogate.evaluation import init_worker, evaluate
from optimization import fitness_trial08 as trial
from network_sampling.dataset.generate import SCENARIO_FILES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('gnn-dir','checkpoint','reference','spatial-dir','ranking'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--count',type=int,default=5)
    a=p.parse_args()
    if a.count<1: p.error('Positive count required')
    config=json.loads((a.ranking/'evaluation_config.json').read_text())
    if config['floor']!='freeflow' or config['checkpoint_sha256']!=trial.sha(a.checkpoint) or config['reference_sha256']!=trial.sha(a.reference) or config['mask_sha256']!=trial.sha(trial.mask_path(a.reference)):
        raise ValueError('Ranking provenance mismatch')
    for f,h in config['fixed_files'].items():
        if trial.sha(a.gnn_dir/f)!=h: raise ValueError(f'Fixed inputs differ: {f}')
    table=pd.read_csv(a.ranking/'scenario_fitness.csv').sort_values('budget_used_m').reset_index(drop=True)
    import numpy as np
    indices=np.unique(np.linspace(0,len(table)-1,min(a.count,len(table)),dtype=int))
    init_worker(a.gnn_dir,a.checkpoint,a.reference,a.spatial_dir,2)
    with tempfile.TemporaryDirectory(prefix='inspect_tt_') as tmp:
        for row in table.iloc[indices].itertuples():
            src=Path(config['source_paths'][row.scenario]); dest=Path(tmp)/src.name; dest.mkdir()
            for f in SCENARIO_FILES: shutil.copy2(src/f,dest/f)
            result,timing,diag=evaluate(dest)
            print(f'{row.scenario}: {result["fitness"]:.10f} vs saved {row.fitness_gnn:.10f}; difference={result["fitness"]-row.fitness_gnn:+.3g}; time={timing["total_s"]:.2f}s',flush=True)
            for c in result['components']:
                saved=getattr(row,c['mode']+'_mode_score_gnn')
                print(f'  {c["mode"]}: delta={c["mode_score"]-saved:+.3g}',flush=True)

if __name__=='__main__': main()
