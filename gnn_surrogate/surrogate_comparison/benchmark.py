"""Matched GPU inference timing for all three models; excludes IO/transfer/routing."""
import argparse,csv,json,platform,time
from pathlib import Path
import numpy as np
import torch
from gnn_surrogate.dataset.dataset import ScenarioDataset
from gnn_surrogate.direct_accessibility.train import check_features
from gnn_surrogate.direct_accessibility.model import DirectAccessibilityGNN
from gnn_surrogate.direct_fitness.model import DirectFitnessGNN
from gnn_surrogate.models.gnn_transformer import GNNTransformer
from gnn_surrogate.direct_accessibility.common import sha,write

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('gnn-dir','delay','accessibility','fitness','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--samples',type=int,default=64);p.add_argument('--repeats',type=int,default=3);a=p.parse_args()
    if a.samples<1 or a.repeats<1:raise ValueError('Positive samples/repeats required')
    ids=json.loads((a.gnn_dir/'splits.json').read_text())['test'];rng=np.random.default_rng(42);ids=[ids[i] for i in sorted(rng.choice(len(ids),min(a.samples,len(ids)),replace=False))]
    ds=ScenarioDataset(a.gnn_dir/'gnn_static',a.gnn_dir/'gnn_inputs',a.gnn_dir/'dynamic',a.gnn_dir/'targets',ids)
    device=torch.device('cuda');fixed={k:v.to(device) for k,v in ds.fixed.items()}; inputs=[ds[i]['x_dynamic'].unsqueeze(0).to(device) for i in range(len(ds))];
    ck0=torch.load(a.delay,map_location='cpu',weights_only=False);names=(ck0['static_feature_names'],ck0['dynamic_feature_names']);orig=sha(a.delay); del ck0
    specs=[('Travel time',a.delay,GNNTransformer),('Direct accessibility',a.accessibility,DirectAccessibilityGNN),('Direct fitness',a.fitness,DirectFitnessGNN)]
    rows=[]; meta={}
    for name,path,cls in specs:
        ck=torch.load(path,map_location='cpu',weights_only=False)
        if name!='Travel time' and ck['settings']['original_checkpoint_sha256']!=orig:raise ValueError('Backbone checkpoint mismatch')
        check_features(ds,ck['model_kwargs'],*names);model=cls(**ck['model_kwargs']).to(device);model.load_state_dict(ck['model_state']);model.eval();del ck
        with torch.inference_mode():
            for i in range(8): model(fixed['x_static'],inputs[i%len(inputs)],fixed['x_baseline'],fixed['edge_index'])
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();startmem=torch.cuda.memory_allocated()
            for repeat in range(a.repeats):
                for i,x in enumerate(inputs):
                    torch.cuda.synchronize();t=time.perf_counter();z=model(fixed['x_static'],x,fixed['x_baseline'],fixed['edge_index']);torch.cuda.synchronize();dt=time.perf_counter()-t
                    rows.append(dict(method=name,scenario=ids[i],repeat=repeat,forward_seconds=dt));del z
            meta[name]=dict(checkpoint_sha256=sha(path),parameters=sum(p.numel() for p in model.parameters()),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_increment_bytes=torch.cuda.max_memory_allocated()-startmem)
        del model;torch.cuda.empty_cache()
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'forward_timings.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(a.out/'hardware.json',dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,platform=platform.platform(),batch_size=1,samples=len(ids),repeats=a.repeats,excludes_io_transfer_and_routing=True,models=meta))
    print(f'PASS: matched GPU benchmark {a.out}')
if __name__=='__main__':main()
