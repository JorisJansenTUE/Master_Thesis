"""Plot the three established surrogate training histories at IEEE text width."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

MODELS=[('TT','tt_delay_trial08_added','train_mse','val_mse','best_val_loss','#377EB8',r'Masked MSE [s$^2$]'),('ACC','direct_accessibility_trial08','train_mse_standardized','val_mse_standardized','best_val_mse','#EF8A32','Standardized MSE'),('FIT','direct_fitness_trial08','train_mse_standardized','val_mse_standardized','best_val_mse','#39965C','Standardized MSE')]


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.home()/'locarno_ETH_Model');p.add_argument('--out',type=Path);p.add_argument('--usetex',action='store_true');a=p.parse_args()
    runs=a.root/'gnn_training_tt_delay_expanded_v3'/'runs';out=a.out or a.root/'publication_plots'/'losses'
    plt.rcParams.update({'font.family':'serif','font.serif':['Computer Modern Roman','STIXGeneral','DejaVu Serif'] if a.usetex else ['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','text.usetex':a.usetex,'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.linewidth':.65,'axes.spines.top':True,'axes.spines.right':True,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':600})
    fig,axes=plt.subplots(1,3,figsize=(516/72.27,2.38))
    fig.subplots_adjust(left=.085,right=.987,bottom=.22,top=.79,wspace=.50)
    selected=[]
    for i,(ax,(name,tag,traincol,valcol,losskey,color,unit)) in enumerate(zip(axes,MODELS)):
        run=runs/tag; meta=json.loads((run/'summary.json').read_text())
        with (run/'history.csv').open() as f: rows=list(csv.DictReader(f))
        ep=np.array([int(r['epoch']) for r in rows]);tr=np.array([float(r[traincol]) for r in rows]);va=np.array([float(r[valcol]) for r in rows]); best=int(meta['best_epoch'])
        assert len(ep)>0 and np.all(np.diff(ep)>0) and np.isfinite(tr).all() and np.isfinite(va).all() and (tr>=0).all() and (va>=0).all()
        idx=np.flatnonzero(ep==best);assert len(idx)==1;idx=int(idx[0]);np.testing.assert_allclose(va[idx],meta[losskey],rtol=1e-6,atol=1e-9)
        np.testing.assert_allclose(va[idx],va.min(),rtol=1e-6,atol=1e-9)
        ax.plot(ep,tr,color=color,lw=1.2,ls='--',label='Training')
        ax.plot(ep,va,color=color,lw=1.3,label='Validation')
        ax.axvline(best,color='.25',ls=':',lw=.9,label='Selected epoch');ax.plot(best,va[idx],marker='o',ms=3.5,color=color,mec='white',mew=.5,zorder=4)
        ax.set(xlabel='Epoch',ylabel=unit,xlim=(ep.min(),ep.max()+1))
        ax.xaxis.set_major_locator(MaxNLocator(5,integer=True));ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(True,which='major',color='.87',lw=.45);ax.set_axisbelow(True)
        ax.text(.0,1.055,f'({chr(97+i)}) {name}',transform=ax.transAxes,fontweight='bold',va='bottom')
        ax.text(.98,.96,f'$e^*={best}$',transform=ax.transAxes,ha='right',va='top',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',pad=1.1,alpha=.9))
        selected.append(dict(method=name,run=tag,epochs=len(ep),selected_epoch=best,train_loss=tr[idx],validation_loss=va[idx],validation_loss_definition=valcol))
    from matplotlib.lines import Line2D
    legend=[Line2D([0],[0],color='.25',ls='--',lw=1.2,label='Training'),Line2D([0],[0],color='.25',ls='-',lw=1.3,label='Validation'),Line2D([0],[0],color='.25',ls=':',lw=.9,label='Selected epoch')]
    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,1.0),ncol=3,frameon=False)
    out.mkdir(parents=True,exist_ok=False)
    for ext in ('pdf','svg','png'):fig.savefig(out/f'appendix_training_losses.{ext}')
    plt.close(fig)
    with (out/'selected_checkpoint_losses.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
    print('PASS:',out);print(*selected,sep='\n')

if __name__=='__main__': main()
