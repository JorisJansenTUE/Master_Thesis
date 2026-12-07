"""Final TT, ACC and FIT learning curves and checkpoint parameter audit."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from .appendix_common import ROOT,WIDTH,COLORS,style,save,read,table
import matplotlib.pyplot as plt

def as_json(x):
    if isinstance(x,dict):return {str(k):as_json(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [as_json(v) for v in x]
    if isinstance(x,(str,int,float,bool)) or x is None:return x
    if isinstance(x,Path):return str(x)
    if isinstance(x,np.generic):return x.item()
    return str(type(x).__name__)
def flat(x,prefix=''):
    for k,v in x.items():
        k=prefix+str(k)
        if isinstance(v,dict):yield from flat(v,k+'.')
        elif isinstance(v,(str,int,float,bool)) or v is None:yield k,v

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--out',type=Path);p.add_argument('--usetex',action='store_true')
    for m in ('tt','acc','fit'):p.add_argument('--'+m,type=Path,help='Explicit final run directory');p.add_argument('--'+m+'-checkpoint',type=Path)
    a=p.parse_args();out=a.out or a.root/'publication_plots'/'appendix';out.mkdir(parents=True,exist_ok=True);style(a.usetex)
    base=a.root/'gnn_training_tt_delay_expanded_v3'/'runs';dirs={'TT':a.tt or base/'tt_delay_trial08_added','ACC':a.acc or base/'direct_accessibility_trial08','FIT':a.fit or base/'direct_fitness_trial08'}
    fig,axes=plt.subplots(1,3,figsize=(WIDTH,2.4));fig.subplots_adjust(left=.085,right=.985,bottom=.29,top=.85,wspace=.50)
    audit={};values={}
    for ax,(m,d) in zip(axes,dirs.items()):
        cp=getattr(a,m.lower()+'_checkpoint') or d/'best.pt'
        hist=d/'history.csv';summary=d/'summary.json'
        for path in (cp,hist,summary):
            if not path.is_file():raise FileNotFoundError(f'{path}; specify actual final --{m.lower()} run directory or checkpoint')
        ck=torch.load(cp,map_location='cpu',weights_only=False) # trusted local checkpoint only
        s=read(summary);h=pd.read_csv(hist).sort_values('epoch');best=s.get('best_epoch',ck.get('epoch'))
        if best is None or best not in set(h.epoch):raise ValueError(f'{m}: checkpoint epoch not in history')
        if ck.get('epoch') is not None and int(ck['epoch'])!=int(best):raise ValueError(f'{m}: summary/checkpoint epoch mismatch')
        if m=='TT':pairs=[('train_mse','val_mse',r'MSE [s$^2$]')]
        else:pairs=[('train_mse_standardized','val_mse_standardized','Standardized MSE'),('train_mse','val_mse','MSE (training units)')]
        chosen=next((x for x in pairs if set(x[:2]).issubset(h.columns)),None)
        if chosen is None:raise ValueError(f'{m}: unsupported history columns {h.columns.tolist()}')
        tr,va,label=chosen
        if not np.isfinite(h[[tr,va]].to_numpy()).all():raise ValueError(f'{m}: invalid loss')
        ax.plot(h.epoch,h[tr],color=COLORS[m],lw=1.2,label='Training');ax.plot(h.epoch,h[va],color=COLORS[m],lw=1.2,ls='--',label='Validation');ax.axvline(best,color='.4',ls=':',lw=.8,label='Selected epoch');ax.set(xlabel='Epoch',ylabel=label,title=m);ax.grid(axis='y',color='.90',lw=.4)
        h.to_csv(out/f'training_{m}_history.csv',index=False)
        metadata={k:as_json(ck[k]) for k in ('config','model_kwargs','training_config','args','normalization','target_channels') if k in ck};audit[m]={'checkpoint':str(cp),'history':str(hist),'summary':s,'metadata':metadata,'checkpoint_keys':list(ck),'loss_columns':[tr,va]}
        values[m]=dict(flat(metadata));values[m]['Selected epoch']=int(best);values[m]['Epochs recorded']=len(h)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,.005),frameon=False);save(fig,out,'app_training_losses')
    (out/'training_metadata.json').write_text(json.dumps(audit,indent=2))
    keys=sorted(set().union(*(v.keys() for v in values.values())))
    import re
    relevant=re.compile(r'(^Selected epoch$|^Epochs recorded$|(^|\.)(lr|learning_rate|weight_decay|batch_size|epochs|max_epochs|patience|seed|hidden_dim|heads|graph_layers|transformer_layers|feedforward_dim|dropout|static_dim|dynamic_dim|baseline_dim|output_dim|optimizer|loss|loss_type|scheduler|grad_clip|gradient_clip|num_layers)$)',re.I)
    rows=[(k.replace('model_kwargs.','').replace('config.',''),*[values[m].get(k) for m in dirs]) for k in keys if relevant.search(k)]
    table(out,'app_training_parameters','Architecture and training parameters recorded in the final surrogate checkpoints. Dashes denote unrecorded or inapplicable parameters.',['Parameter','TT','ACC','FIT'],rows,wide=True)
    print('Inspect training_metadata.json for settings not serialized in checkpoints.')
if __name__=='__main__':main()
