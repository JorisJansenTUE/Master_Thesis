"""Summarise both held-out sets and matched neural inference benchmark."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from .report import METHODS,COLORS,save

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('internal','external','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--benchmark',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    sets=[('Internal',a.internal),('Independent',a.external)];tables=[]
    for name,path in sets:
        t=pd.read_csv(path/'fitness_metrics.csv');t=t[t.subset=='All'].copy();t['test_set']=name;tables.append(t)
    table=pd.concat(tables,ignore_index=True);table.to_csv(a.out/'combined_fitness_metrics.csv',index=False)
    fig,axs=plt.subplots(1,3,figsize=(10,3.8),layout='constrained');names=['Internal','Independent'];x=np.arange(2);width=.23
    for ax,k,label,scale in zip(axs,['mae','rmse','spearman'],['MAE (pp)','RMSE (pp)','Spearman correlation'],[100,100,1]):
        for i,m in enumerate(METHODS):
            v=table[table.method==m].set_index('test_set').loc[names,k]*scale;ax.bar(x+(i-1)*width,v,width,label=m,color=COLORS[m]);
        ax.set_xticks(x,names);ax.set_ylabel(label)
    axs[0].legend(frameon=False,fontsize=8);save(fig,a.out,'heldout_comparison')
    for metric,label,file in [('recall_top10pct','Recall of true top 10%','recall_both_sets'),('regret','Best verified fitness regret (pp)','regret_both_sets')]:
        from matplotlib.ticker import PercentFormatter
        fig,axs=plt.subplots(1,2,figsize=(9,3.9),sharey=True,layout='constrained')
        for ax,(name,path) in zip(axs,sets):
            s=pd.read_csv(path/'screening.csv')
            for m,g in s.groupby('method',sort=False):ax.plot(g.fraction,g[metric]*(100 if metric=='regret' else 1),label=m,color=COLORS.get(m,'.45' if m=='Random' else '.15'),ls='--' if m=='Random' else ':' if m=='Oracle' else '-',lw=1.5)
            ax.set(title=name,xlabel='Fraction retained for MATSim');ax.set_xscale('log');ax.set_xticks([.001,.01,.05,.2,1]);ax.set_xticklabels(['0.1%','1%','5%','20%','100%']);
            if metric.startswith('recall'):ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(0,1.03)
        axs[0].set_ylabel(label);axs[1].legend(frameon=False,fontsize=8);save(fig,a.out,file)
    if a.benchmark:
        d=pd.read_csv(a.benchmark/'forward_timings.csv');d['milliseconds']=1000*d.forward_seconds
        summary=d.groupby('method').milliseconds.agg(['count','mean','median','std']);summary['p95']=d.groupby('method').milliseconds.quantile(.95);summary.to_csv(a.out/'matched_forward_timing_ms.csv')
        fig,ax=plt.subplots(figsize=(6,3.8),layout='constrained');b=ax.boxplot([d[d.method==m].milliseconds for m in METHODS],labels=METHODS,showfliers=False,patch_artist=True,whis=(5,95));
        for patch,m in zip(b['boxes'],METHODS):patch.set(facecolor=COLORS[m],alpha=.4)
        ax.set_ylabel('Neural forward pass (ms)');ax.set_title('Matched '+str(json.loads((a.benchmark/'hardware.json').read_text()).get('device','device')).upper()+', batch size 1; excludes routing and I/O');save(fig,a.out,'matched_forward_timing')
    print(f'PASS: combined report {a.out}')
if __name__=='__main__':main()
