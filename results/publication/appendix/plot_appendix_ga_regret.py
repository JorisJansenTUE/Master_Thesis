"""Retrospective within-archive screening regret and cumulative discovery."""
import argparse
import numpy as np
import pandas as pd
from results.publication import plot_f2 as f2
from results.publication.appendix.appendix_common import *

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run1',type=Path,default=RUNS[0]); p.add_argument('--run2',type=Path,default=RUNS[1]); p.add_argument('--verified1',type=Path); p.add_argument('--verified2',type=Path); p.add_argument('--out',type=Path,default=OUT/'ga_regret'); p.add_argument('--usetex',action='store_true'); a=p.parse_args(); style(a.usetex); a.out.mkdir(parents=True,exist_ok=True)
    colors=['#0072B2','#D55E00']; frames=[]; discoveries=[]; bases=[]; states=[]
    fig,axs=plt.subplots(2,1,figsize=(COLUMN_WIDTH,3.65)); fig.subplots_adjust(left=.20,right=.97,bottom=.13,top=.96,hspace=.48)
    for i,(run,ver) in enumerate(zip((a.run1,a.run2),(a.verified1,a.verified2))):
        d,g,f0,_,_=f2.load_archive(run,ver); bases.append(f0); states.append(read_json(run/'optimization_state.json')); scale=100/(1-f0)
        d=d.sort_values(['predicted_fitness','config_hash'],ascending=[False,True]); k=np.arange(1,len(d)+1); v=d.verified_fitness.to_numpy(); pred=d.predicted_fitness.to_numpy(); best=v.max(); maxpred=pred.max()
        regret=scale*(best-np.maximum.accumulate(v)); predregret=scale*(maxpred-np.maximum.accumulate(pred))
        frames.append(pd.DataFrame({'run':i+1,'k':k,'verified_regret_pp':regret,'predicted_self_regret_pp':predregret,'best_verified_reduction_pct':scale*(np.maximum.accumulate(v)-f0)}))
        axs[0].plot(k,regret,color=colors[i],label=f'Run {i+1}',lw=1.3)
        rows=[]
        for gen in g:
            q=d[d.generation<=gen]
            if q.empty: continue
            chosen=q.iloc[0]; oracle=q.verified_fitness.max()
            rows.append({'run':i+1,'generation':gen,'predicted_reduction_pct':scale*(chosen.predicted_fitness-f0),'selected_verified_reduction_pct':scale*(chosen.verified_fitness-f0),'oracle_reduction_pct':scale*(oracle-f0),'selection_regret_pp':scale*(oracle-chosen.verified_fitness)})
        t=pd.DataFrame(rows); discoveries.append(t); axs[1].plot(t.generation,t.selection_regret_pp,color=colors[i],lw=1.3,label=f'Run {i+1}')
    np.testing.assert_allclose(*bases,rtol=0,atol=1e-12)
    for key in ('reference_sha256','attachment_sha256','fitness_settings','budget_m','baseline_hashes'): assert states[0][key]==states[1][key],key
    axs[0].set(xscale='log',xlabel='Retained candidates',ylabel='Verified regret [pp]'); axs[0].axvline(80,color='.7',lw=.7); axs[0].legend(frameon=False)
    axs[1].set(xlabel='Generation',ylabel='Selection regret [pp]')
    for ax in axs: ax.set_ylim(bottom=0); ax.grid(axis='y',alpha=.2)
    pd.concat(frames).to_csv(a.out/'archive_screening_regret.csv',index=False); t=pd.concat(discoveries); t.to_csv(a.out/'cumulative_discovery.csv',index=False); save(fig,a.out,'ga_archive_regret')
    fig,axs=plt.subplots(2,1,figsize=(COLUMN_WIDTH,3.5),sharex=True); fig.subplots_adjust(left=.19,right=.97,bottom=.13,top=.95,hspace=.22)
    for i,ax in enumerate(axs):
        q=t[t.run==i+1]; c=colors[i]
        for key,label,ls in [('predicted_reduction_pct','Predicted incumbent','--'),('selected_verified_reduction_pct','Verified incumbent','-'),('oracle_reduction_pct','Best verified discovered',':')]: ax.plot(q.generation,q[key],color=c,ls=ls,lw=1.3,label=label)
        ax.set_ylabel(f'Run {i+1} [%]'); ax.grid(axis='y',alpha=.2)
    axs[0].legend(frameon=False,fontsize=7); axs[1].set_xlabel('Generation'); fig.supylabel('Insufficiency reduction',x=.015,fontsize=8); save(fig,a.out,'ga_cumulative_discovery')
if __name__=='__main__': main()
