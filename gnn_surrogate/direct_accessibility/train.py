"""Train the accessibility decoder with the actual delay-checkpoint configuration."""
from __future__ import annotations
import argparse,csv,json,time,random,fcntl
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from gnn_surrogate.dataset.dataset import ScenarioDataset, load_splits
from gnn_surrogate.training.train import _seed_everything, _device
from gnn_surrogate.direct_accessibility.model import DirectAccessibilityGNN
from gnn_surrogate.direct_accessibility.common import read,write,fixed_hashes,VERSION,sha,external_test_records


def load_labels(data,folder,external=False):
    summary=read(folder/'summary.json'); prov=read(folder/'provenance.json'); path=folder/'targets.npz'
    if (prov['version']!=VERSION or prov['external']!=external or summary['targets_sha256']!=sha(path)
        or prov['manifest_sha256']!=sha(data/'preparation_metadata/source_manifest.csv')
        or prov['fixed_provenance']!=read(data/'fixed_provenance.json') or prov['fixed_files']!=fixed_hashes(data)
        or prov['splits_sha256']!=sha(data/'splits.json')): raise ValueError('Label provenance mismatch')
    with np.load(path,allow_pickle=False) as z: arr={k:z[k] for k in z.files}
    ids=arr['scenario_ids'].tolist(); index={s:i for i,s in enumerate(ids)}
    with (data/'preparation_metadata/source_manifest.csv').open() as stream: records={r['scenario']:r for r in csv.DictReader(stream)}
    if external:
        selected=external_test_records(data)
        records={r['scenario']:r for r in selected}
        splits={'test':[r['scenario'] for r in selected]}
        if ids!=splits['test']: raise ValueError('External test order mismatch')
    else: splits=load_splits(data/'splits.json')
    if (len(index)!=len(ids) or set(index)!=set(records) or set(index)!=set(sum(splits.values(),[]))
        or any(records[s]['split']!=k for k,items in splits.items() for s in items)):
        raise ValueError('Scenario/split mismatch')
    shape=(len(ids),len(prov['hex_ids']),3)
    if (list(shape)!=summary['shape'] or len(ids)!=summary['count'] or arr['jobs'].shape!=shape or arr['attached'].shape!=shape
        or arr['attached'].dtype!=np.bool_ or arr['baseline'].shape!=shape[1:] or arr['baseline_attached'].shape!=shape[1:]
        or arr['population'].shape!=(shape[1],) or arr['fitness'].shape!=(len(ids),)
        or arr['hex_ids'].tolist()!=prov['hex_ids'] or arr['modes'].tolist()!=['car','bike','pt']
        or not np.isfinite(arr['jobs']).all() or (arr['jobs']<0).any() or (arr['jobs']>prov['max_jobs']+1e-8).any()
        or (arr['jobs'][~arr['attached']]!=0).any()): raise ValueError('Invalid spatial target tensor')
    return splits,arr,index,records,prov,summary

class AccessibilityDataset(ScenarioDataset):
    def __init__(self,root,ids,arr,index,mean,std):
        super().__init__(root/'gnn_static',root/'gnn_inputs',root/'dynamic',root/'targets',ids)
        self.arr,self.index,self.mean,self.std=arr,index,np.asarray(mean),np.asarray(std)
    def __getitem__(self,i):
        d=super().__getitem__(i); sid=d['scenario_id']; ix=self.index[sid]
        y=(self.arr['jobs'][ix]-self.arr['baseline']-self.mean)/self.std
        return dict(scenario_id=sid,x_dynamic=d['x_dynamic'],y=torch.from_numpy(y.astype(np.float32)))

def atomic_checkpoint(path,obj):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)

def loop(model,loader,fixed,device,optim=None,clip=1.):
    model.train(optim is not None); total=0.; count=0
    with torch.set_grad_enabled(optim is not None):
        for b in loader:
            x=b['x_dynamic'].to(device); y=b['y'].to(device)
            if optim: optim.zero_grad(set_to_none=True)
            z=model(fixed['x_static'],x,fixed['x_baseline'],fixed['edge_index'])
            if z.shape!=y.shape: raise ValueError(f'Prediction shape {z.shape} != {y.shape}')
            loss=(z-y).square().mean()
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite accessibility loss')
            if optim:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True); optim.step()
            total+=float(loss.detach())*len(y); count+=len(y)
    return total/count

def check_features(ds,kwargs,static_names,dynamic_names):
    dims=dict(static_dim=ds.fixed['x_static'].shape[-1],dynamic_dim=len(ds.dynamic_feature_names),baseline_dim=ds.fixed['x_baseline'].shape[-1])
    if any(kwargs[k]!=v for k,v in dims.items()) or static_names!=ds.static_feature_names or dynamic_names!=ds.dynamic_feature_names:
        raise ValueError('Actual delay-model feature dimensions/order differ')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('gnn-dir','labels','delay-checkpoint','out'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda','auto']); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    splits,arr,index,records,prov,summary=load_labels(a.gnn_dir,a.labels)
    ck=torch.load(a.delay_checkpoint,map_location='cpu',weights_only=False)
    if ck['splits']!=splits: raise ValueError('Actual delay checkpoint used different split IDs/order')
    cfg=ck['config']; kwargs=dict(ck['model_kwargs']); static_names=ck['static_feature_names']; dynamic_names=ck['dynamic_feature_names']
    if cfg['max_nodes'] is not None or cfg.get('resume_from'): raise ValueError('Inspect original training configuration (trimmed or resumed)')
    kwargs['n_hexagons']=len(arr['hex_ids']); del ck
    train_delta=arr['jobs'][[index[s] for s in splits['train']]]-arr['baseline']; mean=train_delta.mean(axis=(0,1)); std=train_delta.std(axis=(0,1)); del train_delta
    if not np.isfinite(mean).all() or not (std>0).all(): raise ValueError('Constant/nonfinite mode targets')
    _seed_everything(cfg['seed']); device=_device(a.device)
    sets={k:AccessibilityDataset(a.gnn_dir,splits[k],arr,index,mean,std) for k in ('train','val')}
    for ds in sets.values(): check_features(ds,kwargs,static_names,dynamic_names)
    fixed={k:v.to(device) for k,v in sets['train'].fixed.items()}
    model=DirectAccessibilityGNN(**kwargs).to(device); optim=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    loaders={k:DataLoader(v,batch_size=cfg['batch_size'],shuffle=k=='train',num_workers=cfg['num_workers']) for k,v in sets.items()}
    meta=dict(original_checkpoint=str(a.delay_checkpoint),original_checkpoint_sha256=sha(a.delay_checkpoint),original_config=cfg,model_kwargs=kwargs,
        static_feature_names=static_names,dynamic_feature_names=dynamic_names,target_mean=mean.tolist(),target_std=std.tolist(),
        training_mean_fitness=float(arr['fitness'][[index[s] for s in splits['train']]].mean()),
        loss='MSE_standardized_baseline_relative_accessibility_equal_modes_all_origins',labels_sha256=summary['targets_sha256'],
        provenance=prov,parameter_count=sum(p.numel() for p in model.parameters()))
    a.out.mkdir(parents=True,exist_ok=a.resume)
    with (a.out/'.train.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        best=float('inf'); best_epoch=0; stale=0; start=1
        if a.resume:
            last=torch.load(a.out/'last.pt',map_location='cpu',weights_only=False)
            if last['settings']!=meta or last['splits']!=splits: raise ValueError('Resume configuration mismatch')
            model.load_state_dict(last['model_state']); optim.load_state_dict(last['optimizer_state']); best=last['best_val']; best_epoch=last['best_epoch']; stale=last['stale']; start=last['epoch']+1
            rng=last['rng']; random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch']);
            if device.type=='cuda' and rng['cuda'] is not None: torch.cuda.set_rng_state_all(rng['cuda'])
            # Trim any history row from an interrupted checkpoint write.
            hp=a.out/'history.csv'; lines=hp.read_text().splitlines(); hp.write_text('\n'.join([lines[0]]+[x for x in lines[1:] if int(x.split(',')[0])<start])+'\n')
            if last['best_epoch']==last['epoch']:
                atomic_checkpoint(a.out/'best.pt',last)
            elif not (a.out/'best.pt').is_file(): raise FileNotFoundError('Missing best.pt')
        else: write(a.out/'settings.json',meta)
        (a.out/'summary.json').unlink(missing_ok=True)
        with (a.out/'history.csv').open('a' if a.resume else 'w',newline='') as stream:
            w=csv.writer(stream)
            if not a.resume: w.writerow(['epoch','train_mse_standardized','val_mse_standardized','epoch_seconds'])
            for ep in range(start,cfg['epochs']+1):
                if stale>=cfg['patience']: break
                t=time.monotonic(); loss=loop(model,loaders['train'],fixed,device,optim,cfg['grad_clip']); val=loop(model,loaders['val'],fixed,device)
                improved=val<best-cfg['min_delta']
                if improved: best,best_epoch,stale=val,ep,0
                else: stale+=1
                payload=dict(epoch=ep,model_state=model.state_dict(),optimizer_state=optim.state_dict(),model_kwargs=kwargs,settings=meta,splits=splits,
                    validation_mse=val,best_val=best,best_epoch=best_epoch,stale=stale,rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else None))
                w.writerow([ep,loss,val,time.monotonic()-t]); stream.flush(); atomic_checkpoint(a.out/'last.pt',payload)
                if improved: atomic_checkpoint(a.out/'best.pt',payload)
                print(f'Epoch {ep}: train={loss:.6g}, val={val:.6g}, best={best:.6g}, stale={stale}',flush=True)
        write(a.out/'summary.json',dict(best_epoch=best_epoch,best_val_mse=best,train_count=len(splits['train']),val_count=len(splits['val'])))

if __name__=='__main__': main()
