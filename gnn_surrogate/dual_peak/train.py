"""Train only the dual-peak model using the frozen v3 configuration and splits."""
from __future__ import annotations
import argparse,csv,fcntl,random,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from gnn_surrogate.dataset.dataset import load_splits
from gnn_surrogate.training.train import _seed_everything,_device
from gnn_surrogate.training.losses import masked_mse_loss
from gnn_surrogate.direct_accessibility.train import atomic_checkpoint
from .common import read,write,sha,safe_new_root
from .dataset import DualPeakDataset
from .model import DualPeakGNN


def loop(model,loader,fixed,device,mean,std,optim=None,clip=1.):
    model.train(optim is not None); total=np.zeros(2); n=0
    count=np.zeros(2); abs_error=np.zeros(2); sq_error=np.zeros(2)
    with torch.set_grad_enabled(optim is not None):
        for b in loader:
            x=b['x_dynamic'].to(device); y=b['y_delta'].to(device); mask=b['valid_mask'].to(device)
            if optim: optim.zero_grad(set_to_none=True)
            z=model(fixed['x_static'],x,fixed['x_baseline'],fixed['edge_index'])
            target=(y-mean)/std
            losses=torch.stack([masked_mse_loss(z[...,i:i+1],target[...,i:i+1],mask[...,i:i+1]) for i in range(2)])
            loss=losses.mean()
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite dual-peak loss')
            if optim:
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True);optim.step()
            total+=losses.detach().cpu().numpy()*len(y); n+=len(y)
            err=(z.detach()*std+mean-y)
            for i in range(2):
                e=err[...,i][mask[...,i]].double()
                count[i]+=e.numel();abs_error[i]+=float(e.abs().sum());sq_error[i]+=float(e.square().sum())
    return dict(loss=float(total.mean()/n),loss_by_period=(total/n).tolist(),mae_s=(abs_error/count).tolist(),rmse_s=np.sqrt(sq_error/count).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('gnn-dir','sidecar','delay-checkpoint','out'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',choices=('cuda','cpu','auto'),default='cuda');p.add_argument('--resume',action='store_true');p.add_argument('--epochs',type=int)
    a=p.parse_args(); root=a.gnn_dir.resolve(); folder=a.sidecar.resolve(); out=a.out.resolve()
    if not out.is_relative_to(folder/'runs') or out==folder/'runs': raise ValueError('Run must be in new sidecar/runs/<tag>')
    safe_new_root(out,[root,a.delay_checkpoint.resolve().parent,Path(read(folder/'metadata.json')['baseline']).parent])
    splits=load_splits(root/'splits.json');ck=torch.load(a.delay_checkpoint,map_location='cpu',weights_only=False)
    if ck['splits']!=splits or ck['config']['max_nodes'] is not None: raise ValueError('Original checkpoint split/graph mismatch')
    cfg=ck['config']; kwargs=dict(ck['model_kwargs']);kwargs.update(baseline_dim=9,output_dim=2,head_dim=128)
    if a.epochs is not None: cfg=dict(cfg,epochs=a.epochs)
    ds={k:DualPeakDataset(root,folder,splits[k]) for k in ('train','val')}
    meta=ds['train'].meta
    if meta['external'] or meta['scenario_ids']!=sum([splits[k] for k in ('train','val','test')],[]): raise ValueError('Training sidecar/splits mismatch')
    if ck['static_feature_names']!=ds['train'].static_feature_names or ck['dynamic_feature_names']!=ds['train'].dynamic_feature_names or kwargs['static_dim']!=ds['train'].fixed['x_static'].shape[-1] or kwargs['dynamic_dim']!=len(ds['train'].dynamic_feature_names): raise ValueError('Original checkpoint feature mismatch')
    del ck
    device=_device(a.device);_seed_everything(cfg['seed'])
    fixed={k:v.to(device) for k,v in ds['train'].fixed.items()};mean=torch.tensor(meta['normalization']['mean'],device=device,dtype=torch.float32);std=torch.tensor(meta['normalization']['std'],device=device,dtype=torch.float32)
    model=DualPeakGNN(**kwargs).to(device);optim=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    loaders={k:DataLoader(v,batch_size=cfg['batch_size'],shuffle=k=='train',num_workers=cfg['num_workers']) for k,v in ds.items()}
    settings=dict(source_checkpoint=str(a.delay_checkpoint.resolve()),source_checkpoint_sha256=sha(a.delay_checkpoint),config=cfg,model_kwargs=kwargs,
        training_dataset=meta['dataset'],sidecar_metadata_sha256=sha(folder/'metadata.json'),baseline_pm_sha256=meta['baseline_pm_sha256'],hours=meta['hours'],normalization=meta['normalization'],
        static_feature_names=ds['train'].static_feature_names,dynamic_feature_names=ds['train'].dynamic_feature_names,parameter_count=sum(p.numel() for p in model.parameters()),loss='equal_period_masked_standardized_MSE')
    out.mkdir(parents=True,exist_ok=a.resume)
    with (out/'.train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        best=float('inf');best_epoch=0;stale=0;start=1
        if a.resume:
            last=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
            if last['settings']!=settings or last['splits']!=splits: raise ValueError('Resume configuration mismatch')
            model.load_state_dict(last['model_state']);optim.load_state_dict(last['optimizer_state']);best=last['best_val'];best_epoch=last['best_epoch'];stale=last['stale'];start=last['epoch']+1
            rng=last['rng'];random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
            if device.type=='cuda' and rng['cuda'] is not None: torch.cuda.set_rng_state_all(rng['cuda'])
            hp=out/'history.csv';lines=hp.read_text().splitlines();hp.write_text('\n'.join([lines[0]]+[x for x in lines[1:] if int(x.split(',')[0])<start])+'\n')
            if last['best_epoch']==last['epoch']: atomic_checkpoint(out/'best.pt',last)
            elif not (out/'best.pt').is_file(): raise FileNotFoundError('Missing best.pt')
        else: write(out/'settings.json',settings)
        with (out/'history.csv').open('a' if a.resume else 'w',newline='') as f:
            w=csv.writer(f)
            if not a.resume: w.writerow(['epoch','train_loss','val_loss','val_am_loss','val_pm_loss','val_am_mae_s','val_pm_mae_s','val_am_rmse_s','val_pm_rmse_s','epoch_seconds'])
            for ep in range(start,cfg['epochs']+1):
                if stale>=cfg['patience']:break
                t=time.monotonic();tr=loop(model,loaders['train'],fixed,device,mean,std,optim,cfg['grad_clip']);va=loop(model,loaders['val'],fixed,device,mean,std)
                val=va['loss'];improved=val<best-cfg['min_delta']
                if improved: best,best_epoch,stale=val,ep,0
                else: stale+=1
                payload=dict(epoch=ep,model_state=model.state_dict(),optimizer_state=optim.state_dict(),model_kwargs=kwargs,settings=settings,splits=splits,validation=va,best_val=best,best_epoch=best_epoch,stale=stale,rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else None))
                w.writerow([ep,tr['loss'],val,*va['loss_by_period'],*va['mae_s'],*va['rmse_s'],time.monotonic()-t]);f.flush();atomic_checkpoint(out/'last.pt',payload)
                if improved:atomic_checkpoint(out/'best.pt',payload)
                print(f'Epoch {ep}: train={tr["loss"]:.6g}, val={val:.6g}, RMSE AM/PM={va["rmse_s"]}, best={best:.6g}, stale={stale}',flush=True)
        write(out/'summary.json',dict(best_epoch=best_epoch,best_val_loss=best,train_count=len(ds['train']),val_count=len(ds['val'])))

if __name__=='__main__':main()
