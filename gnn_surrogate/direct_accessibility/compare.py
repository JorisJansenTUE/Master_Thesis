"""Three-way paired ranking comparison. Never silently intersect scenario sets."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr
from gnn_surrogate.direct_accessibility.metrics import regression
from gnn_surrogate.direct_accessibility.common import write

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('accessibility','fitness','travel-time','out'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--tt-id',default='scenario'); p.add_argument('--tt-truth',default='fitness_matsim'); p.add_argument('--tt-pred',default='fitness_gnn'); a=p.parse_args()
    datasets=[('accessibility',a.accessibility,'scenario','fitness_actual','fitness_predicted'),('fitness',a.fitness,'scenario','fitness_actual','fitness_predicted'),('travel_time',a.travel_time,a.tt_id,a.tt_truth,a.tt_pred)]
    table=None
    for name,path,idcol,truthcol,predcol in datasets:
        d=pd.read_csv(path,dtype={idcol:str})[[idcol,truthcol,predcol]].rename(columns={idcol:'scenario',truthcol:name+'_truth',predcol:name})
        if d.scenario.duplicated().any() or d.scenario.isna().any() or not np.isfinite(d[[name+'_truth',name]].to_numpy(dtype=float)).all(): raise ValueError(f'Invalid {name} rows')
        if table is None: table=d
        else:
            if set(table.scenario)!=set(d.scenario): raise ValueError(f'{name} test IDs differ')
            table=table.merge(d,on='scenario',validate='one_to_one')
    table=table.sort_values('scenario').reset_index(drop=True); y=table.accessibility_truth.to_numpy(); n=len(y)
    if n==0: raise ValueError('Empty evaluation')
    if any(not np.allclose(y,table[k+'_truth'],rtol=0,atol=1e-8) for k, *_ in datasets): raise ValueError('MATSim fitness truth differs across models')
    true_top=set(np.argsort(-y,kind='stable')[:max(1,int(np.ceil(.1*n)))]); rows=[]; metrics={}
    for name,*_ in datasets:
        pred=table[name].to_numpy(); nonconstant=n>=2 and np.std(y)>0 and np.std(pred)>0
        metrics[name]={**regression(y,pred),'pearson':float(pearsonr(y,pred)[0]) if nonconstant else None,'spearman':float(spearmanr(y,pred)[0]) if nonconstant else None}
        order=np.argsort(-pred,kind='stable')
        for k in sorted({1,n,*[max(1,int(np.ceil(n*i/100))) for i in range(1,101)]}):
            retained=order[:k]; rows.append(dict(method=name,k=k,fraction=k/n,top10_recall=len(true_top.intersection(retained))/len(true_top),regret=float(y.max()-y[retained].max())))
    a.out.mkdir(parents=True,exist_ok=False);table.to_csv(a.out/'paired_predictions.csv',index=False); pd.DataFrame(rows).to_csv(a.out/'screening.csv',index=False);write(a.out/'metrics.json',metrics)

if __name__=='__main__': main()
