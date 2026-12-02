"""Paired surrogate report, with vector figures and auditable tables. No silent intersections."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr,kendalltau,rankdata,hypergeom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

METHODS=['Travel time','Direct accessibility','Direct fitness']
COLORS=dict(zip(METHODS,['#0072B2','#009E73','#D55E00']))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':9,'figure.dpi':150,'savefig.dpi':350,'pdf.fonttype':42,'svg.fonttype':'none','axes.grid':False})

def save(fig,out,name):
    for ext in ('pdf','svg','png'): fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

def finite_corr(fn,y,p):
    return float(fn(y,p)[0]) if len(y)>1 and np.ptp(y)>0 and np.ptp(p)>0 else np.nan

def regress(y,p,base):
    e=p-y; mse=np.mean(e**2); denom=np.mean((y-y.mean())**2); bmse=np.mean((base-y)**2)
    return dict(n=len(y),mae=np.mean(abs(e)),rmse=np.sqrt(mse),median_ae=np.median(abs(e)),p95_ae=np.quantile(abs(e),.95),bias=e.mean(),r2=1-mse/denom if denom else np.nan,skill_vs_baseline=1-mse/bmse if bmse else np.nan,pearson=finite_corr(pearsonr,y,p),spearman=finite_corr(spearmanr,y,p),kendall_tau_b=finite_corr(kendalltau,y,p))

def order(v): return np.argsort(-v,kind='stable') # rows sorted by scenario, deterministic ties

def rank_metrics(y,p,base):
    r=regress(y,p,base); d=y-base; dp=p-base; idx=d!=0
    r['direction_accuracy']=np.mean(np.sign(d[idx])==np.sign(dp[idx])) if idx.any() else np.nan
    n=len(y); o=order(p); t=order(y); r['true_best_rank']=int(np.flatnonzero(o==t[0])[0]+1);r['top1_regret']=y.max()-y[o[0]];r['top1_verified_fitness']=y[o[0]]
    for q in (.01,.05,.1):
        k=max(1,int(np.ceil(q*n))); r[f'top{int(q*100)}pct_overlap']=len(set(o[:k])&set(t[:k]))/k
    return r

def load_case(acc,fit,tt,idcol,truthcol,predcol,manifest):
    paths=[(tt,idcol,truthcol,predcol),(acc,'scenario','fitness_actual','fitness_predicted'),(fit,'scenario','fitness_actual','fitness_predicted')]
    result=None; full={}
    for name,(path,i,y,p) in zip(METHODS,paths):
        d=pd.read_csv(path,dtype={i:str}); full[name]=d.rename(columns={i:'scenario'}); z=d[[i,y,p]].rename(columns={i:'scenario',y:name+' truth',p:name})
        if z.scenario.isna().any() or z.scenario.duplicated().any() or not np.isfinite(z.iloc[:,1:].to_numpy(float)).all(): raise ValueError(f'Invalid rows: {path}')
        if result is None: result=z
        else:
            if set(result.scenario)!=set(z.scenario): raise ValueError(f'Scenario mismatch {path}: missing {len(set(result.scenario)-set(z.scenario))}, extra {len(set(z.scenario)-set(result.scenario))}')
            result=result.merge(z,on='scenario',validate='one_to_one')
    result=result.sort_values('scenario').reset_index(drop=True); result['actual']=result[METHODS[0]+' truth']
    if len(result)==0 or not all(np.allclose(result.actual,result[m+' truth'],atol=1e-8,rtol=0) for m in METHODS): raise ValueError('MATSim fitness mismatch: compare exact same Trial08 definition')
    if not result.actual.between(0,1).all(): raise ValueError('Invalid actual fitness')
    result=result.drop(columns=[m+' truth' for m in METHODS]); aux=full[METHODS[1]].set_index('scenario').loc[result.scenario]
    for c in ('fitness_baseline','fitness_train_mean','group'): result[c]=aux[c].to_numpy()
    auxfit=full[METHODS[2]].set_index('scenario').loc[result.scenario]
    for c in ('fitness_baseline','fitness_train_mean'):
        if not np.allclose(result[c],auxfit[c],atol=1e-8,rtol=0): raise ValueError(f'Baseline/training mean differs: {c}')
    if not np.isfinite(result[['fitness_baseline','fitness_train_mean']]).all().all() or result.fitness_baseline.nunique()!=1 or result.fitness_train_mean.nunique()!=1: raise ValueError('Nonconstant benchmarks')
    aux=full[METHODS[0]].set_index('scenario').loc[result.scenario]
    for col in ('budget_used_m','budget_m','intervention_length_m'):
        if col in aux:
            result['budget_km']=pd.to_numeric(aux[col],errors='coerce').to_numpy()/1000.; break
    if manifest:
        m=pd.read_csv(manifest,dtype={'scenario':str});m=m[m.split=='test']
        if m.scenario.duplicated().any() or set(m.scenario)!=set(result.scenario): raise ValueError('Manifest/test coverage mismatch')
        if 'created_generation' in m: result['created_generation']=pd.to_numeric(m.set_index('scenario').loc[result.scenario,'created_generation'],errors='coerce').to_numpy()
    return result

def screening(d,label):
    y=d.actual.to_numpy(); n=len(y); t=order(y); rows=[]; base=d.fitness_baseline.iloc[0]
    # Top 1%, 5% and 10% as reference positive pools. Equal-value ties broken by scenario ID.
    ks=sorted({1,n,*[min(n,k) for k in (5,10,20,40,80,100,200,500)],*[int(np.ceil(n*q/100)) for q in range(1,101)]})
    for name in METHODS+['Oracle','Random']:
        o=order(d[name].to_numpy()) if name in METHODS else t
        for k in ks:
            row=dict(test_set=label,method=name,k=k,fraction=k/n)
            if name=='Random':
                # Exact distribution of the best order statistic for uniform sampling without replacement.
                r=np.arange(1,n+1)
                surv=hypergeom.pmf(0,n,r-1,k); survnext=hypergeom.pmf(0,n,r,k); weights=surv-survnext
                expected=float(np.dot(weights,y[t])); row.update(best_verified_fitness=expected,regret=y.max()-expected,global_best_captured=k/n,mean_selected_fitness=y.mean(),fraction_improving=np.mean(y>base))
                for q in (1,5,10): row[f'recall_top{q}pct']=k/n
            else:
                keep=o[:k]; row.update(best_verified_fitness=y[keep].max(),regret=y.max()-y[keep].max(),global_best_captured=float(t[0] in keep),mean_selected_fitness=y[keep].mean(),fraction_improving=np.mean(y[keep]>base))
                for q in (1,5,10):
                    nt=max(1,int(np.ceil(n*q/100)));row[f'recall_top{q}pct']=len(set(keep)&set(t[:nt]))/nt
            rows.append(row)
    return pd.DataFrame(rows)

def fitplots(d,out):
    base=d.fitness_baseline.iloc[0]; a=100*(d.actual.to_numpy()-base)
    lo=min(a.min(),*[100*(d[m].min()-base) for m in METHODS]);hi=max(a.max(),*[100*(d[m].max()-base) for m in METHODS]); pad=max(.001,(hi-lo)*.04);lo-=pad;hi+=pad
    fig,axs=plt.subplots(1,3,figsize=(10.5,3.55),sharex=True,sharey=True,layout='constrained')
    for ax,m in zip(axs,METHODS):
        b=100*(d[m].to_numpy()-base);ax.scatter(a,b,s=8,alpha=.3,color=COLORS[m],edgecolors='none',rasterized=True);ax.plot([lo,hi],[lo,hi],color='.3',ls='--',lw=.8);ax.axhline(0,color='.75',lw=.6);ax.axvline(0,color='.75',lw=.6);ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect='equal',title=m,xlabel='MATSim change (pp)');rho=finite_corr(spearmanr,a,b);ax.text(.04,.96,f'MAE = {np.mean(abs(b-a)):.3f} pp\nSpearman = {rho:.3f}',transform=ax.transAxes,va='top',fontsize=8,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
    axs[0].set_ylabel('Predicted change (pp)');save(fig,out,'fitness_parity')
    fig,ax=plt.subplots(figsize=(6,3.6),layout='constrained');err=[100*(d[m]-d.actual) for m in METHODS];bp=ax.boxplot(err,labels=METHODS,showfliers=False,patch_artist=True,whis=(5,95));
    for patch,m in zip(bp['boxes'],METHODS):patch.set(facecolor=COLORS[m],alpha=.35)
    ax.axhline(0,color='.35',ls='--',lw=.9);ax.set_ylabel('Prediction error (pp)');ax.set_title('Median, interquartile range and 5–95% whiskers');save(fig,out,'fitness_residual_boxplots')
    fig,ax=plt.subplots(figsize=(6,3.6),layout='constrained');
    for m in METHODS:
        e=np.sort(abs(100*(d[m]-d.actual)));ax.plot(e,np.arange(1,len(e)+1)/len(e),label=m,color=COLORS[m],lw=1.6)
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set(xlabel='Absolute fitness error (pp)',ylabel='Empirical cumulative share');ax.legend(frameon=False);save(fig,out,'absolute_error_ecdf')
    fig,axs=plt.subplots(1,3,figsize=(10.5,3.35),sharex=True,sharey=True,layout='constrained');
    for ax,m in zip(axs,METHODS):
        ax.scatter(rankdata(-d.actual)/len(d),rankdata(-d[m])/len(d),s=7,alpha=.25,color=COLORS[m],edgecolors='none',rasterized=True);ax.plot([0,1],[0,1],ls='--',lw=.8,color='.3');ax.set(title=m,xlabel='MATSim rank percentile',aspect='equal');ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1))
    axs[0].set_ylabel('Predicted rank percentile');save(fig,out,'rank_parity')
    if 'budget_km' in d and d.budget_km.notna().any():
        fig,axs=plt.subplots(1,3,figsize=(10.5,3.4),sharey=True,layout='constrained')
        for ax,m in zip(axs,METHODS):ax.scatter(d.budget_km,100*(d[m]-d.actual),s=7,alpha=.25,color=COLORS[m],rasterized=True);ax.axhline(0,color='.4',ls='--');ax.set(title=m,xlabel='Intervention length (km)')
        axs[0].set_ylabel('Fitness error (pp)');save(fig,out,'residual_by_budget')

def screenplots(s,out):
    for metric,ylab,filename in [('recall_top10pct','Recall of true top 10%','screening_recall'),('regret','Best verified fitness regret (pp)','screening_regret'),('mean_selected_fitness','Mean selected fitness','screening_mean_fitness')]:
        fig,ax=plt.subplots(figsize=(6.3,3.9),layout='constrained')
        for m,g in s.groupby('method',sort=False):
            style=dict(color=COLORS.get(m,'.45' if m=='Random' else '.15'),ls='--' if m=='Random' else ':' if m=='Oracle' else '-',lw=1.6)
            ax.plot(g.fraction,g[metric]*(100 if metric=='regret' else 1),label=m,**style)
        ax.set(xlabel='Fraction retained for MATSim',ylabel=ylab);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xscale('log');ax.set_xticks([.001,.01,.05,.1,.2,.5,1]);ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=1));ax.legend(frameon=False,loc='best',ncol=2)
        if metric.startswith('recall'):ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(0,1.03)
        save(fig,out,filename)

def spatial(accpath,ttpath,d,out):
    data={}
    for name,path in [('Direct accessibility',accpath),('Travel time',ttpath)]:
        if not path:continue
        with np.load(path,allow_pickle=False) as z: x={k:z[k] for k in z.files}
        ids=x['scenario_ids'].astype(str);h=x['hex_ids'].astype(str);m=x['modes'].astype(str)
        if len(set(ids))!=len(ids) or set(ids)!=set(d.scenario) or len(set(h))!=len(h) or set(m)!=set(['car','bike','pt']):raise ValueError(f'Spatial IDs mismatch {name}')
        data[name]=x
    ref=data.get('Direct accessibility');
    if ref is None:return
    order_ids=d.scenario.tolist();hexids=ref['hex_ids'].astype(str).tolist();modes=['car','bike','pt'];pop=ref['population'];rows=[];maps=[]
    for name,x in data.items():
        si={s:i for i,s in enumerate(x['scenario_ids'].astype(str))};hi={s:i for i,s in enumerate(x['hex_ids'].astype(str))};mi={s:i for i,s in enumerate(x['modes'].astype(str))};ix=[si[s] for s in order_ids];hx=[hi[h] for h in hexids];mx=[mi[m] for m in modes];y=x['actual'][np.ix_(ix,hx,mx)];p=x['predicted'][np.ix_(ix,hx,mx)];b=x['baseline'][np.ix_(hx,mx)]
        if not np.isfinite(y).all() or not np.isfinite(p).all() or not np.allclose(x['population'][hx],pop,atol=1e-10,rtol=0):raise ValueError('Invalid spatial data')
        if name=='Direct accessibility':truth=y.copy();baseline=b.copy()
        elif not np.allclose(y,truth,atol=1e-8,rtol=0) or not np.allclose(b,baseline,atol=1e-8,rtol=0):raise ValueError('Spatial truth or baseline differs')
        for j,m in enumerate(modes):
            for sub,mask in [('All',np.ones(len(pop),bool)),('Populated',pop>0),('Unpopulated',pop==0)]:
                if not mask.any():continue
                t=y[:,mask,j];v=p[:,mask,j];bs=np.broadcast_to(b[mask,j],t.shape);e=v-t;den=((t-bs)-(t-bs).mean())**2
                rows.append(dict(method=name,mode=m,subset=sub,n_hexagons=int(mask.sum()),mae=np.mean(abs(e)),rmse=np.sqrt(np.mean(e**2)),bias=e.mean(),delta_r2=1-np.sum(e**2)/den.sum() if den.sum() else np.nan,baseline_mae=np.mean(abs(t-bs)),baseline_rmse=np.sqrt(np.mean((t-bs)**2)),population_weighted_mae=np.sum(abs(e)*pop[mask])/(len(t)*pop[mask].sum()) if pop[mask].sum() else np.nan))
            for h,hid in enumerate(hexids):maps.append(dict(method=name,mode=m,hex_id=hid,population=pop[h],mae=np.mean(abs(p[:,h,j]-y[:,h,j])),bias=np.mean(p[:,h,j]-y[:,h,j]),baseline_mae=np.mean(abs(b[h,j]-y[:,h,j]))))
    tab=pd.DataFrame(rows);tab.to_csv(out/'spatial_metrics.csv',index=False);pd.DataFrame(maps).to_csv(out/'hexagon_errors_for_qgis.csv',index=False)
    fig,axs=plt.subplots(1,3,figsize=(10.3,3.45),layout='constrained',sharey=False)
    for ax,m in zip(axs,modes):
        t=tab[(tab['mode']==m)&(tab.subset=='All')];names=list(t.method)+['No change'];vals=list(t.population_weighted_mae)+[np.sum(np.abs(truth[:,:,modes.index(m)]-baseline[:,modes.index(m)])*pop)/(len(d)*pop.sum())];ax.bar(range(len(vals)),vals,color=[COLORS.get(n,'.65') for n in names]);ax.set_xticks(range(len(vals)),[{'Direct accessibility':'ACC','Travel time':'TT','No change':'Baseline'}[n] for n in names]);ax.set_title(m.upper());ax.set_ylabel('Population-weighted MAE (jobs)')
    save(fig,out,'spatial_population_weighted_mae')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('accessibility','fitness','travel-time','out'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('manifest','accessibility-spatial','travel-time-spatial'):p.add_argument('--'+k,type=Path)
    p.add_argument('--tt-id',default='scenario');p.add_argument('--tt-truth',default='fitness_matsim');p.add_argument('--tt-pred',default='fitness_gnn');p.add_argument('--label',default='Internal');a=p.parse_args()
    d=load_case(a.accessibility,a.fitness,a.travel_time,a.tt_id,a.tt_truth,a.tt_pred,a.manifest);a.out.mkdir(parents=True,exist_ok=False);d.to_csv(a.out/'paired_predictions.csv',index=False)
    groups=[('All',d),*[(str(g),x) for g,x in d.groupby('group')]]
    if 'created_generation' in d and d.created_generation.notna().any():
        for g,x in d.groupby(pd.cut(d.created_generation,[-1,9,19,29,39,49,59,np.inf]),observed=True):groups.append(('Creation generation '+str(g),x))
    if 'budget_km' in d:
        for g,x in d.groupby(pd.cut(d.budget_km,[-.00001,10,15,20,30,40,50,np.inf]),observed=True):groups.append(('Budget '+str(g)+' km',x))
    rows=[]
    for g,x in groups:
        if len(x)==0:continue
        for m in METHODS+['No change','Training mean']:
            pred=x[m] if m in METHODS else x['fitness_baseline' if m=='No change' else 'fitness_train_mean'];r=rank_metrics(x.actual.to_numpy(),pred.to_numpy(),x.fitness_baseline.to_numpy()) if m in METHODS else regress(x.actual.to_numpy(),pred.to_numpy(),x.fitness_baseline.to_numpy());rows.append(dict(test_set=a.label,subset=g,method=m,**r))
    table=pd.DataFrame(rows);table.to_csv(a.out/'fitness_metrics.csv',index=False);main=table[table.subset=='All'][['method','n','mae','rmse','bias','r2','pearson','spearman','kendall_tau_b','skill_vs_baseline','direction_accuracy']].copy()
    for k in ('mae','rmse','bias'):main[k]*=100
    main=main.rename(columns={k:k+'_pp' for k in ('mae','rmse','bias')});main.to_csv(a.out/'fitness_table_pp.csv',index=False,float_format='%.6g')
    try:
        (a.out/'fitness_table.tex').write_text(main.to_latex(index=False,float_format='%.3f',na_rep='--',escape=True))
    except ImportError:
        print('Optional LaTeX table requires jinja2; CSV table still available',flush=True)
    s=screening(d,a.label);s.to_csv(a.out/'screening.csv',index=False);s[s.k.isin([1,5,10,20,40,80,100,200,500])].to_csv(a.out/'screening_fixed_k.csv',index=False)
    fitplots(d,a.out);screenplots(s,a.out)
    if a.accessibility_spatial:spatial(a.accessibility_spatial,a.travel_time_spatial,d,a.out)
    print(f'PASS: paired {len(d)} scenarios; results in {a.out}',flush=True)
if __name__=='__main__':main()
