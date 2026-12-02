"""Evaluate frozen direct fitness using verified spatial ground truth, no retraining."""
import argparse,csv,time,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from gnn_surrogate.direct_accessibility.train import load_labels,check_features
from gnn_surrogate.direct_accessibility.common import sha,write
from gnn_surrogate.direct_fitness.train import FitnessDataset,label_data
from gnn_surrogate.direct_fitness.model import DirectFitnessGNN
from gnn_surrogate.training.train import _device

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('training','gnn-dir','labels','checkpoint','delay-checkpoint','out'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--external',action='store_true');p.add_argument('--device',default='cuda');a=p.parse_args()
    splits,arr,index,records,prov,_=load_labels(a.gnn_dir,a.labels,a.external)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False); meta=ck['settings']; orig=meta['fitness_provenance']
    ts,lab,_,summary,fp=label_data(a.training,a.training/'fitness_targets')
    if ck['splits']!=ts or fp!=orig or summary['targets_sha256']!=meta['labels_sha256'] or sha(a.delay_checkpoint)!=meta['original_checkpoint_sha256']:
        raise ValueError('Fitness checkpoint differs from original training provenance')
    for key in ('fitness_version','settings','reference_sha256','attachment_sha256','spatial_sha256','fixed_provenance'):
        if orig[key]!=prov[key]: raise ValueError(f'Objective/input provenance mismatch: {key}')
    if a.external:
        if prov['external_training_manifest_sha256']!=orig['manifest_sha256'] or set(splits['test'])&set(sum(ts.values(),[])): raise ValueError('External overlap/provenance')
    elif splits!=ts or prov['manifest_sha256']!=orig['manifest_sha256']: raise ValueError('Internal splits/manifest mismatch')
    base=float(meta['baseline_fitness']); mean=float(meta['target_mean']); std=float(meta['target_std'])
    if not np.isclose(base,prov['baseline_fitness'],atol=1e-10,rtol=0): raise ValueError('Baseline mismatch')
    ids=splits['test']; actual=arr['fitness'][[index[s] for s in ids]]
    if not a.external and not np.allclose(actual,[base+lab[s] for s in ids],atol=1e-8,rtol=0): raise ValueError('Spatial vs scalar ground truth mismatch')
    ds=FitnessDataset(a.gnn_dir,ids,dict(zip(ids,actual-base)),mean,std)
    delay=torch.load(a.delay_checkpoint,map_location='cpu',weights_only=False)
    check_features(ds,ck['model_kwargs'],delay['static_feature_names'],delay['dynamic_feature_names']); del delay
    device=_device(a.device); model=DirectFitnessGNN(**ck['model_kwargs']).to(device);model.load_state_dict(ck['model_state']);model.eval()
    fixed={k:v.to(device) for k,v in ds.fixed.items()}; times=[]; post=[]; predictions=[]; seen=[]
    def sync():
        if device.type=='cuda': torch.cuda.synchronize(device)
    with torch.inference_mode():
        for b in DataLoader(ds,batch_size=1,shuffle=False,num_workers=0):
            x=b['x_dynamic'].to(device);sync();t=time.perf_counter();z=model(fixed['x_static'],x,fixed['x_baseline'],fixed['edge_index']);sync();times.append(time.perf_counter()-t)
            t=time.perf_counter();predictions.append(float(z.cpu().item()*std+mean+base));post.append(time.perf_counter()-t);seen.extend(b['scenario_id'])
    if seen!=ids or not np.isfinite(predictions).all(): raise ValueError('Inference IDs or values invalid')
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'test_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['scenario','group','source','fitness_actual','fitness_predicted','fitness_baseline','fitness_train_mean'])
        for sid,y,z in zip(ids,actual,predictions):w.writerow([sid,records[sid]['group'],records[sid]['source'],y,z,base,base+mean])
    write(a.out/'metrics.json',dict(count=len(ids),checkpoint_sha256=sha(a.checkpoint),timing=dict(batch_size=1,model_seconds_mean=float(np.mean(times[1:] or times)),postprocessing_seconds_mean=float(np.mean(post[1:] or post)),end_to_end_compute_seconds_mean=float(np.mean(np.asarray(times[1:] or times)+np.asarray(post[1:] or post))),excludes_disk_loading_and_host_to_device_input=True)))
    print(f'PASS: {len(ids)} frozen fitness predictions: {a.out}',flush=True)
if __name__=='__main__':main()
