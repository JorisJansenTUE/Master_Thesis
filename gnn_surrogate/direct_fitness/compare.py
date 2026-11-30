"""Compare scalar fitness accuracy and screening on an exactly paired test set."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd


def finite(v): return float(v) if math.isfinite(float(v)) else None

def metrics(y,p):
    e=p-y; sst=((y-y.mean())**2).sum()
    return dict(n=len(y),mae=float(abs(e).mean()),rmse=float(np.sqrt((e**2).mean())),
        r2=float(1-(e**2).sum()/sst) if sst>0 else None,
        pearson=finite(pd.Series(y).corr(pd.Series(p))) if np.std(y)>0 and np.std(p)>0 else None,
        spearman=finite(pd.Series(y).corr(pd.Series(p),method='spearman')) if np.std(y)>0 and np.std(p)>0 else None)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--direct',type=Path,required=True); p.add_argument('--indirect',type=Path)
    p.add_argument('--indirect-id',default='scenario'); p.add_argument('--indirect-truth',default='fitness_matsim'); p.add_argument('--indirect-prediction',default='fitness_gnn')
    p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    d=pd.read_csv(a.direct,dtype={'scenario':str}).sort_values('scenario').reset_index(drop=True)
    if d.scenario.duplicated().any(): raise ValueError('Duplicate direct predictions')
    if a.indirect:
        i=pd.read_csv(a.indirect,dtype={a.indirect_id:str}).rename(columns={a.indirect_id:'scenario',a.indirect_truth:'indirect_truth',a.indirect_prediction:'indirect_prediction'})
        if i.scenario.duplicated().any() or set(i.scenario)!=set(d.scenario): raise ValueError('Indirect/direct test scenario sets differ; do not silently intersect')
        d=d.merge(i[['scenario','indirect_truth','indirect_prediction']],on='scenario',validate='one_to_one')
        if not np.allclose(d.fitness_actual,d.indirect_truth,rtol=0,atol=1e-8): raise ValueError('Ground truth differs: verify Trial08 evaluator and reference')
    cols={'direct':'fitness_predicted','baseline':'fitness_baseline','training_mean':'fitness_train_mean'}
    if a.indirect: cols['indirect']='indirect_prediction'
    y=d.fitness_actual.to_numpy(float)
    if not len(y) or not np.isfinite(d[['fitness_actual',*cols.values()]].to_numpy(float)).all(): raise ValueError('Invalid prediction data')
    report={k:metrics(y,d[v].to_numpy(float)) for k,v in cols.items()}; n=len(y)
    # Deterministic scenario-ID tie-break; report random benchmark in expectation.
    truth=np.argsort(-y,kind='stable'); q=max(1,math.ceil(.1*n)); true_top=set(truth[:q]); best=float(y.max())
    ks=sorted({1,n,*[max(1,math.ceil(n*x/100)) for x in range(1,101)]}); rows=[]
    for key in ('direct','indirect'):
        if key not in cols: continue
        order=np.argsort(-d[cols[key]].to_numpy(float),kind='stable')
        for k in ks:
            ix=order[:k]; selected=float(y[ix].max())
            rows.append(dict(method=key,k=k,fraction=k/n,top10_recall=len(true_top.intersection(ix))/q,best_actual=selected,regret=best-selected))
    a.out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(rows).to_csv(a.out/'screening.csv',index=False)
    d.to_csv(a.out/'paired_predictions.csv',index=False)
    (a.out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    curves=pd.DataFrame(rows)
    for column,ylabel,name in [('top10_recall','Top 10% recovery','screening_recall'),('regret','Fitness regret','screening_regret')]:
        fig,ax=plt.subplots(figsize=(7,4.5))
        for key,g in curves.groupby('method'): ax.plot(g.fraction,g[column],label=key)
        if column=='top10_recall':
            x=np.array([0.,q/n,1.]); ax.plot(x,np.minimum(x*n/q,1),linestyle='--',label='perfect'); ax.plot([0,1],[0,1],linestyle=':',label='random expectation')
        ax.set(xlabel='Fraction retained',ylabel=ylabel); ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(a.out/(name+'.png'),dpi=180); plt.close(fig)
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
