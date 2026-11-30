"""Train direct fitness with settings and split membership from the actual delay checkpoint."""
from __future__ import annotations
import argparse,csv,hashlib,json,time,math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from gnn_surrogate.dataset.dataset import ScenarioDataset, load_splits
from gnn_surrogate.training.train import _seed_everything, _device
from gnn_surrogate.direct_fitness.model import DirectFitnessGNN


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def save(p,o):
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n'); t.replace(p)

def atomic_checkpoint(path,obj):
    t=path.with_suffix('.tmp'); torch.save(obj,t); t.replace(path)

class FitnessDataset(ScenarioDataset):
    def __init__(self,root,ids,labels,mean,std):
        super().__init__(root/'gnn_static',root/'gnn_inputs',root/'dynamic',root/'targets',ids)
        self.labels,self.mean,self.std=labels,mean,std
    def __getitem__(self,index):
        # Reuse original loader and validation; link targets never enter the loss/model.
        d=super().__getitem__(index); sid=d['scenario_id']
        return dict(scenario_id=sid,x_dynamic=d['x_dynamic'],y=torch.tensor([(self.labels[sid]-self.mean)/self.std],dtype=torch.float32))

def label_data(data,folder):
    summary=read(folder/'summary.json'); prov=read(folder/'provenance.json'); path=folder/'fitness_targets.csv'
    if summary['targets_sha256']!=sha(path) or prov['splits_sha256']!=sha(data/'splits.json') or prov['manifest_sha256']!=sha(data/'preparation_metadata/source_manifest.csv') or prov['fixed_provenance']!=read(data/'fixed_provenance.json'):
        raise ValueError('Label provenance mismatch')
    splits=load_splits(data/'splits.json'); ids={i:k for k in splits for i in splits[k]}; labels={}; records={}
    with path.open() as f:
        for r in csv.DictReader(f):
            sid=r['scenario']; v=float(r['fitness']); delta=float(r['delta_fitness'])
            if sid in labels or ids.get(sid)!=r['split'] or not 0<=v<=1 or not math.isclose(v-summary['baseline_fitness'],delta,abs_tol=1e-12): raise ValueError(f'Invalid target {r}')
            labels[sid]=delta; records[sid]=r
    if set(labels)!=set(ids) or summary['count']!=len(ids): raise ValueError('Incomplete scalar targets')
    return splits,labels,records,summary,prov

def loop(model,loader,fixed,device,optim=None,clip=1.):
    model.train(optim is not None); total=0.; count=0; pred=[]; true=[]; ids=[]
    with torch.set_grad_enabled(optim is not None):
        for b in loader:
            x=b['x_dynamic'].to(device); y=b['y'].to(device)
            if optim: optim.zero_grad(set_to_none=True)
            z=model(fixed['x_static'],x,fixed['x_baseline'],fixed['edge_index'])
            if z.shape!=y.shape: raise ValueError(f'Scalar shape {z.shape} != {y.shape}')
            loss=(z-y).square().mean()
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite scalar loss')
            if optim:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True); optim.step()
            else:
                pred.extend(z.detach().cpu().double().flatten().tolist()); true.extend(y.cpu().double().flatten().tolist()); ids.extend(b['scenario_id'])
            total+=float(loss.detach())*len(y); count+=len(y)
    return total/count,ids,np.asarray(pred),np.asarray(true)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('gnn-dir','labels','delay-checkpoint','out'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda','auto']); a=p.parse_args()
    splits,labels,records,summary,prov=label_data(a.gnn_dir,a.labels)
    ck=torch.load(a.delay_checkpoint,map_location='cpu',weights_only=False)
    if ck['splits']!=splits: raise ValueError('Actual delay checkpoint used different split IDs/order')
    cfg=ck['config']; kwargs=ck['model_kwargs']; static_names=ck['static_feature_names']; dynamic_names=ck['dynamic_feature_names']
    if cfg['max_nodes'] is not None: raise ValueError('Delay checkpoint was not trained on full graph')
    required=('seed','epochs','batch_size','lr','weight_decay','grad_clip','patience','min_delta','num_workers')
    if any(k not in cfg for k in required): raise ValueError('Missing actual training settings')
    if cfg.get('resume_from'): raise ValueError('Delay model was resumed; inspect training schedule before claiming matched settings')
    del ck
    vals=np.array([labels[i] for i in splits['train']],dtype=np.float64); mean=float(vals.mean()); std=float(vals.std())
    if not std>0: raise ValueError('Constant training labels')
    _seed_everything(cfg['seed']); device=_device(a.device)
    sets={k:FitnessDataset(a.gnn_dir,ids,labels,mean,std) for k,ids in splits.items()}
    tr=sets['train']; fixed={k:v.to(device) for k,v in tr.fixed.items()}
    dims=dict(static_dim=fixed['x_static'].shape[-1],dynamic_dim=tr[0]['x_dynamic'].shape[-1],baseline_dim=fixed['x_baseline'].shape[-1],output_dim=1)
    if any(kwargs[k]!=v for k,v in dims.items()): raise ValueError('Input dimension differs from original trained model')
    if static_names!=tr.static_feature_names or dynamic_names!=tr.dynamic_feature_names: raise ValueError('Original feature ordering differs')
    model=DirectFitnessGNN(**kwargs).to(device); optim=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    loaders={k:DataLoader(v,batch_size=cfg['batch_size'],shuffle=k=='train',num_workers=cfg['num_workers']) for k,v in sets.items()}
    a.out.mkdir(parents=True,exist_ok=False)
    meta=dict(original_checkpoint=str(a.delay_checkpoint),original_checkpoint_sha256=sha(a.delay_checkpoint),original_config=cfg,model_kwargs=kwargs,
        target_mean=mean,target_std=std,baseline_fitness=summary['baseline_fitness'],loss='MSE_standardized_baseline_relative_fitness',
        labels_sha256=summary['targets_sha256'],fitness_provenance=prov,parameter_count=sum(p.numel() for p in model.parameters()))
    save(a.out/'settings.json',meta)
    best=float('inf'); best_epoch=0; stale=0
    with (a.out/'history.csv').open('w',newline='') as stream:
        w=csv.writer(stream); w.writerow(['epoch','train_mse_standardized','val_mse_standardized','val_rmse_fitness','epoch_seconds'])
        for ep in range(1,cfg['epochs']+1):
            t=time.monotonic(); loss,*_=loop(model,loaders['train'],fixed,device,optim,cfg['grad_clip']); val,*_=loop(model,loaders['val'],fixed,device)
            w.writerow([ep,loss,val,std*math.sqrt(val),time.monotonic()-t]); stream.flush()
            print(f'Epoch {ep}: train={loss:.6g}, val={val:.6g}, val fitness RMSE={std*math.sqrt(val):.6g}',flush=True)
            payload=dict(epoch=ep,model_state=model.state_dict(),optimizer_state=optim.state_dict(),model_kwargs=kwargs,settings=meta,splits=splits,validation_mse=val)
            if val<best-cfg['min_delta']:
                best,best_epoch,stale=val,ep,0; atomic_checkpoint(a.out/'best.pt',payload)
            else: stale+=1
            atomic_checkpoint(a.out/'last.pt',payload)
            if stale>=cfg['patience']: break
    model.load_state_dict(torch.load(a.out/'best.pt',map_location=device,weights_only=False)['model_state'])
    loss,ids,z,_=loop(model,loaders['test'],fixed,device); predicted=summary['baseline_fitness']+mean+std*z
    true=np.array([float(records[s]['fitness']) for s in ids]); error=predicted-true
    with (a.out/'test_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['scenario','group','source','fitness_actual','fitness_predicted','fitness_baseline','fitness_train_mean'])
        for s,v in zip(ids,predicted): w.writerow([s,records[s]['group'],records[s]['source'],records[s]['fitness'],v,summary['baseline_fitness'],summary['baseline_fitness']+mean])
    save(a.out/'summary.json',dict(best_epoch=best_epoch,best_val_mse=best,test_count=len(ids),test_mae=float(np.abs(error).mean()),test_rmse=float(np.sqrt((error**2).mean()))))

if __name__=='__main__': main()
