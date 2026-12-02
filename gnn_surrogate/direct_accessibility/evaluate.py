"""Evaluate frozen direct accessibility predictions and downstream Trial08 fitness."""
from __future__ import annotations
import argparse,csv,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.stats import spearmanr,pearsonr
from gnn_surrogate.direct_accessibility.train import load_labels,AccessibilityDataset,check_features
from gnn_surrogate.direct_accessibility.model import DirectAccessibilityGNN
from gnn_surrogate.direct_accessibility.metrics import fitness_from_jobs,regression
from gnn_surrogate.direct_accessibility.common import write
from gnn_surrogate.training.train import _device

def corr(fn,a,b):
    if len(a)<2 or np.std(a)==0 or np.std(b)==0: return None
    r=float(fn(a,b)[0]); return r if np.isfinite(r) else None

def evaluate_metrics(a,p,baseline,pop,fitness_a,fitness_p,fitness_b):
    result={'accessibility':{},'fitness':{}}
    for i,mode in enumerate(('car','bike','pt')):
        truth=a[:,:,i]; pred=p[:,:,i]; base=np.broadcast_to(baseline[:,i],truth.shape)
        result['accessibility'][mode]={
            'absolute':regression(truth,pred),'delta':regression(truth-base,pred-base),'no_change':regression(truth,base),
            'population_weighted_mae':float((np.abs(pred-truth)*pop[None,:]).sum()/(len(a)*pop.sum())),
            'population_weighted_baseline_mae':float((np.abs(base-truth)*pop[None,:]).sum()/(len(a)*pop.sum()))}
    result['fitness']={**regression(fitness_a,fitness_p),'pearson':corr(pearsonr,fitness_a,fitness_p),'spearman':corr(spearmanr,fitness_a,fitness_p),
                       'no_change':regression(fitness_a,np.full(len(a),fitness_b))}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('gnn-dir','labels','checkpoint','out'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--device',default='cuda',choices=['cuda','cpu','auto']); p.add_argument('--external',action='store_true'); a=p.parse_args()
    splits,arr,index,records,prov,summary=load_labels(a.gnn_dir,a.labels,a.external)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False); meta=ck['settings']; orig=meta['provenance']
    if a.external:
        keys=('version','fitness_version','settings','reference_sha256','attachment_sha256','spatial_sha256','baseline_scenario_sha256','hex_ids','modes','max_jobs','threshold_jobs','baseline_fitness')
        if (orig['fixed_files']!=prov['external_training_fixed_files'] or orig['fixed_provenance']!=prov['external_training_fixed_provenance'] or any(orig[k]!=prov[k] for k in keys)) or prov['external_training_manifest_sha256']!=orig['manifest_sha256'] or set(splits['test']) & set(sum(ck['splits'].values(),[])):
            raise ValueError('External evaluation provenance/overlap mismatch')
    elif ck['splits']!=splits or orig!=prov or meta['labels_sha256']!=summary['targets_sha256']: raise ValueError('Internal evaluation differs from training dataset')
    mean=np.asarray(meta['target_mean']); std=np.asarray(meta['target_std']); ids=splits['test']
    ds=AccessibilityDataset(a.gnn_dir,ids,arr,index,mean,std); check_features(ds,ck['model_kwargs'],meta['static_feature_names'],meta['dynamic_feature_names'])
    device=_device(a.device); model=DirectAccessibilityGNN(**ck['model_kwargs']).to(device); model.load_state_dict(ck['model_state']); model.eval()
    fixed={k:v.to(device) for k,v in ds.fixed.items()}; loader=DataLoader(ds,batch_size=1,shuffle=False,num_workers=0)
    a.out.mkdir(parents=True,exist_ok=False)
    predictions=[]; times=[]; post=[]; fit=[]; seen=[]
    def sync():
        if device.type=='cuda': torch.cuda.synchronize(device)
    with torch.inference_mode():
        for b in loader:
            x=b['x_dynamic'].to(device); sync(); t=time.perf_counter()
            z=model(fixed['x_static'],x,fixed['x_baseline'],fixed['edge_index']); sync(); times.append(time.perf_counter()-t)
            t=time.perf_counter(); v=z.cpu().numpy().astype(float)*std+mean+arr['baseline']; predictions.append(v[0]);
            fit.append(float(fitness_from_jobs(np.clip(v[0],0,prov['max_jobs']),arr['population'],prov['threshold_jobs'])))
            post.append(time.perf_counter()-t); seen.extend(b['scenario_id'])
    if seen!=ids: raise ValueError('Evaluation order mismatch')
    raw=np.stack(predictions); pred=np.clip(raw,0,prov['max_jobs']); ix=[index[s] for s in ids]; actual=arr['jobs'][ix]; fitness_a=arr['fitness'][ix]; fitness_p=np.asarray(fit)
    result=evaluate_metrics(actual,pred,arr['baseline'],arr['population'],fitness_a,fitness_p,prov['baseline_fitness'])
    result.update(count=len(ids),clipping_fraction=float((raw!=pred).mean()),raw_accessibility_by_mode={m:regression(actual[:,:,i],raw[:,:,i]) for i,m in enumerate(prov['modes'])},
        timing={'batch_size':1,'model_seconds_mean':float(np.mean(times[1:] or times)),'postprocessing_seconds_mean':float(np.mean(post[1:] or post)),
                'end_to_end_compute_seconds_mean':float(np.mean(np.asarray(times[1:] or times)+np.asarray(post[1:] or post))), 'excludes_disk_loading_and_host_to_device_input':True,'first_sample_excluded_if_possible':True})
    np.savez_compressed(a.out/'accessibility_predictions.npz',scenario_ids=np.asarray(ids),hex_ids=arr['hex_ids'],modes=arr['modes'],actual=actual,predicted=pred,predicted_unclipped=raw,
        actual_attached=arr['attached'][ix],baseline=arr['baseline'],population=arr['population'])
    with (a.out/'test_predictions.csv').open('w',newline='') as stream:
        w=csv.writer(stream); w.writerow(['scenario','group','source','fitness_actual','fitness_predicted','fitness_baseline','fitness_train_mean'])
        for sid,x,y in zip(ids,fitness_a,fitness_p): w.writerow([sid,records[sid]['group'],records[sid]['source'],x,y,prov['baseline_fitness'],meta['training_mean_fitness']])
    with (a.out/'screening.csv').open('w',newline='') as stream:
        w=csv.writer(stream); w.writerow(['retained_fraction','n_retained','top10pct_recall','best_fitness_regret'])
        truth=np.lexsort((np.asarray(ids),-fitness_a)); ranked=np.lexsort((np.asarray(ids),-fitness_p)); top=set(truth[:max(1,int(np.ceil(.1*len(ids))))])
        for frac in (.01,.02,.05,.1,.2,.3,.5,.75,1.):
            keep=ranked[:max(1,int(np.ceil(frac*len(ids))))]; w.writerow([frac,len(keep),len(top.intersection(keep))/len(top),float(fitness_a.max()-fitness_a[keep].max())])
    write(a.out/'metrics.json',result); print(result,flush=True)

if __name__=='__main__': main()
