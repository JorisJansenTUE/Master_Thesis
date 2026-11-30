"""Vectorised form of Trial08 population-weighted squared shortfall.
Preparation checks equivalence to production score_rows for every scenario.
"""
import numpy as np

def fitness_from_jobs(jobs,population,threshold):
    jobs=np.asarray(jobs,dtype=np.float64); pop=np.asarray(population,dtype=np.float64)
    if jobs.ndim<2 or jobs.shape[-2:]!=(len(pop),3) or not np.isfinite(jobs).all() or (jobs<0).any() or not np.isfinite(pop).all() or (pop<0).any() or pop.sum()<=0 or not np.isfinite(threshold) or threshold<=0:
        raise ValueError('Invalid effective accessibility, population or threshold')
    return 1.-(np.maximum(0.,1.-jobs/threshold)**2 * (pop/pop.sum())[:,None]).sum(axis=-2).mean(axis=-1)

def regression(actual,pred):
    a=np.asarray(actual,dtype=float); p=np.asarray(pred,dtype=float); e=p-a
    denom=((a-a.mean())**2).sum()
    return {'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt((e**2).mean())),
            'r2':float(1-(e**2).sum()/denom) if denom>0 else None,'bias':float(e.mean())}
