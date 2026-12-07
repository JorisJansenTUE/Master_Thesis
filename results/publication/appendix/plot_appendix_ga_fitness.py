"""Paired actual/predicted fitness of all unique GA candidates, by run."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .appendix_common import ROOT,WIDTH,COLORS,style,save,run
from results.publication.plot_f2 import load_archive

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--out',type=Path);p.add_argument('--run123',type=Path);p.add_argument('--run321',type=Path);p.add_argument('--verified123',type=Path);p.add_argument('--verified321',type=Path);p.add_argument('--usetex',action='store_true');a=p.parse_args();out=a.out or a.root/'publication_plots'/'appendix';out.mkdir(parents=True,exist_ok=True);style(a.usetex)
    ds=[];stats=[]
    for seed in (123,321):
        d,g,b,*_=load_archive(getattr(a,f'run{seed}') or run(a.root,seed),getattr(a,f'verified{seed}'));d=d.copy();d['seed']=seed;d['baseline_fitness']=b;d['error_pp']=100*(d.predicted_fitness-d.verified_fitness);ds.append(d)
        for label,q in [('all',d),('top80',d.sort_values(['predicted_fitness','config_hash'],ascending=[False,True]).head(80))]:
            stats.append(dict(seed=seed,subset=label,n=len(q),mae_pp=q.error_pp.abs().mean(),rmse_pp=np.sqrt(np.mean(q.error_pp**2)),bias_pp=q.error_pp.mean(),spearman=q.predicted_fitness.rank().corr(q.verified_fitness.rank())))
    if not np.isclose(ds[0].baseline_fitness.iloc[0],ds[1].baseline_fitness.iloc[0],rtol=0,atol=1e-12):raise ValueError('Different baselines')
    b=ds[0].baseline_fitness.iloc[0];all_=pd.concat(ds,ignore_index=True);all_.to_csv(out/'ga_fitness_pairs.csv',index=False);pd.DataFrame(stats).to_csv(out/'ga_fitness_statistics.csv',index=False)
    lo=min(b,all_.predicted_fitness.min(),all_.verified_fitness.min());hi=max(b,all_.predicted_fitness.max(),all_.verified_fitness.max());pad=.035*max(hi-lo,1e-5);lims=(lo-pad,hi+pad)
    fig,axs=plt.subplots(1,2,figsize=(WIDTH,3.55),sharex=True,sharey=True);fig.subplots_adjust(left=.12,right=.98,bottom=.21,top=.9,wspace=.13)
    for i,(ax,d) in enumerate(zip(axs,ds)):
        seed=int(d.seed.iloc[0]);ax.scatter(d.verified_fitness,d.predicted_fitness,s=4,color=COLORS[seed],alpha=.20,linewidths=0,label='All candidates');ax.plot(lims,lims,color='.35',ls='--',lw=.8,label='Perfect prediction');ax.axhline(b,color='.65',ls=':',lw=.7);ax.axvline(b,color='.65',ls=':',lw=.7,label='Baseline fitness')
        best=d.sort_values(['predicted_fitness','config_hash'],ascending=[False,True]).iloc[0];truth=d.sort_values(['verified_fitness','config_hash'],ascending=[False,True]).iloc[0]
        ax.scatter(best.verified_fitness,best.predicted_fitness,s=35,marker='^',facecolor='white',edgecolor='black',lw=.9,zorder=5,label='Best predicted');ax.scatter(truth.verified_fitness,truth.predicted_fitness,s=35,marker='D',facecolor='white',edgecolor='black',lw=.9,zorder=5,label='Best verified');ax.set(xlim=lims,ylim=lims,aspect='equal',title=f'({chr(97+i)}) Run {i+1}',xlabel='MATSim-verified fitness');ax.grid(color='.93',lw=.4)
    axs[0].set_ylabel('Predicted fitness');handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.005));save(fig,out,'app_ga_fitness_parity')
    # A second, more diagnostic plot: signed fitness error by generation.
    fig,axs=plt.subplots(2,1,figsize=(WIDTH,3.8),sharex=True,sharey=True);fig.subplots_adjust(left=.13,right=.98,bottom=.13,top=.93,hspace=.22)
    for i,(ax,d) in enumerate(zip(axs,ds)):
        seed=int(d.seed.iloc[0]);grp=d.groupby('generation').error_pp;qs=grp.quantile([.1,.5,.9]).unstack();ax.fill_between(qs.index.to_numpy(),qs[.1].to_numpy(),qs[.9].to_numpy(),color=COLORS[seed],alpha=.20,label='10th–90th percentile');ax.plot(qs.index,qs[.5],color=COLORS[seed],lw=1.3,label='Median');ax.axhline(0,color='.4',ls='--',lw=.7);ax.set(title=f'({chr(97+i)}) Run {i+1}',ylabel='Fitness error [pp]');ax.grid(axis='y',color='.9',lw=.4)
    axs[0].legend(frameon=False,loc='best');axs[-1].set_xlabel('First evaluation generation');save(fig,out,'app_ga_fitness_error_generation')
if __name__=='__main__':main()
