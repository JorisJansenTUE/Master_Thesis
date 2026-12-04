"""Run frozen dual-peak inference on the original test split; save one compact array."""
from __future__ import annotations
import argparse,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from gnn_surrogate.training.train import _device
from gnn_surrogate.direct_accessibility.common import check_external_fixed
from gnn_surrogate.evaluation.delay_reconstruction import reconstruct_road_travel_times
from .common import read,write,sha,safe_new_root,dataset_identity
from .dataset import DualPeakDataset
from .model import DualPeakGNN


def accumulate(stats,actual,pred):
    a=actual.astype(np.float64); e=pred.astype(np.float64)-a
    stats+=np.array([a.size,a.sum(),np.square(a).sum(),np.abs(e).sum(),np.square(e).sum(),e.sum()])


def summarize(s):
    n,total,ss,ae,se,bias=s; variance=ss-total*total/n
    return dict(n=int(n),mae_s=float(ae/n),rmse_s=float(np.sqrt(se/n)),r2=float(1-se/variance) if variance>0 else None,bias_s=float(bias/n))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('gnn-dir','sidecar','checkpoint','out'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',choices=('cuda','cpu','auto'),default='cuda');a=p.parse_args()
    root,folder,ckpath,out=(x.resolve() for x in (a.gnn_dir,a.sidecar,a.checkpoint,a.out))
    if not out.is_relative_to(folder/'evaluation') or out==folder/'evaluation': raise ValueError('Output must be in sidecar/evaluation/<tag>')
    ck=torch.load(ckpath,map_location='cpu',weights_only=False);settings=ck['settings'];training=Path(settings['training_dataset']['root'])
    safe_new_root(out,[root,training,ckpath.parent,Path(read(folder/'metadata.json')['baseline']).parent])
    if dataset_identity(training)!=settings['training_dataset']:raise ValueError('Training dataset changed')
    ids=read(root/'splits.json')['test'];ds=DualPeakDataset(root,folder,ids)
    if ds.meta['external']:
        if ds.meta['training_dataset']!=settings['training_dataset'] or ds.meta['scenario_ids']!=ids:raise ValueError('Wrong external test sidecar')
        check_external_fixed(training,root)
    elif root!=training or sha(folder/'metadata.json')!=settings['sidecar_metadata_sha256'] or ck['splits']['test']!=ids:
        raise ValueError('Internal test split or sidecar changed')
    # Compare PM arrays by content (compressed file bytes need not match).
    train_folder=ckpath.parent.parent.parent
    if sha(train_folder/'metadata.json')!=settings['sidecar_metadata_sha256']:raise ValueError('Training sidecar changed')
    with np.load(train_folder/'baseline_pm.npz',allow_pickle=False) as t,np.load(folder/'baseline_pm.npz',allow_pickle=False) as z:
        if set(t.files)!=set(z.files) or any(not np.array_equal(t[k],z[k]) for k in t.files):raise ValueError('PM baseline inputs differ')
    if ds.meta['hours']!=settings['hours'] or ds.static_feature_names!=settings['static_feature_names'] or ds.dynamic_feature_names!=settings['dynamic_feature_names']:raise ValueError('Checkpoint feature/hour mismatch')
    device=_device(a.device);model=DualPeakGNN(**ck['model_kwargs']).to(device);model.load_state_dict(ck['model_state']);model.eval()
    fixed={k:v.to(device) for k,v in ds.fixed.items()};mean=torch.tensor(settings['normalization']['mean'],device=device,dtype=torch.float32);std=torch.tensor(settings['normalization']['std'],device=device,dtype=torch.float32)
    with np.load(root/'gnn_static/baseline_tt.npz',allow_pickle=False) as z: am_ref=(z['baseline_tt_s'],z['baseline_freeflow_s'])
    with np.load(folder/'baseline_pm.npz',allow_pickle=False) as z: pm_ref=(z['baseline_tt_s'],z['baseline_freeflow_s'])
    out.mkdir(parents=True,exist_ok=False)
    pred=np.lib.format.open_memmap(out/'predicted_delay.npy',mode='w+',dtype=np.float32,shape=(len(ids),ds.n_nodes,2))
    stats={period:{kind:np.zeros(6) for kind in ('delay','travel_time','no_change_delay','no_change_travel_time')} for period in ('am','pm')}
    start=time.monotonic()
    with torch.inference_mode():
        for i,b in enumerate(DataLoader(ds,batch_size=1,shuffle=False,num_workers=0)):
            if b['scenario_id'][0]!=ids[i]:raise ValueError('Inference order changed')
            x=b['x_dynamic'];y=b['y_delta'][0].numpy();m=b['valid_mask'][0].numpy()
            z=(model(fixed['x_static'],x.to(device),fixed['x_baseline'],fixed['edge_index'])*std+mean)[0].cpu().numpy()
            if not np.isfinite(z).all():raise ValueError(f'Nonfinite prediction {ids[i]}')
            pred[i]=np.where(m,z,0)
            for k,(period,ref) in enumerate(zip(('am','pm'),(am_ref,pm_ref))):
                sl=slice(k,k+1); mask=m[:,sl]; truth=y[:,sl]; prediction=z[:,sl]; zero=np.zeros_like(prediction)
                accumulate(stats[period]['delay'],truth[mask],prediction[mask]);accumulate(stats[period]['no_change_delay'],truth[mask],zero[mask])
                kwargs=dict(baseline_tt_s=ref[0],baseline_freeflow_s=ref[1],x_dynamic=x[0].numpy(),dynamic_feature_names=ds.dynamic_feature_names,valid_mask=mask,actual_delay_delta_s=truth)
                tt=reconstruct_road_travel_times(predicted_delay_delta_s=prediction,**kwargs);base=reconstruct_road_travel_times(predicted_delay_delta_s=zero,**kwargs)
                accumulate(stats[period]['travel_time'],tt['actual_tt_s'][mask],tt['predicted_tt_s'][mask]);accumulate(stats[period]['no_change_travel_time'],tt['actual_tt_s'][mask],base['predicted_tt_s'][mask])
            if (i+1)%100==0 or i+1==len(ids):print(f'Inferred {i+1}/{len(ids)}',flush=True)
    pred.flush();del pred
    write(out/'link_metrics.json',{period:{kind:summarize(s) for kind,s in items.items()} for period,items in stats.items()})
    write(out/'evaluation_config.json',dict(dataset=ds.meta['dataset'],sidecar_sha256=sha(folder/'metadata.json'),checkpoint=str(ckpath),checkpoint_sha256=sha(ckpath),hours=settings['hours'],scenario_ids=ids,dynamic_feature_names=ds.dynamic_feature_names,prediction_sha256=sha(out/'predicted_delay.npy'),elapsed_seconds=time.monotonic()-start))
    print(f'COMPLETE {out}',flush=True)

if __name__=='__main__':main()
