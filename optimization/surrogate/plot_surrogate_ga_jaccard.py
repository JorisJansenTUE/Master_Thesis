#!/usr/bin/env python3
"""Compare frozen equal-budget strategies using existing MATSim collector outputs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS={'fitness_only':'Fitness only','jaccard_085':'Jaccard 0.85','jaccard_070':'Jaccard 0.70','jaccard_060':'Jaccard 0.60','hybrid_20_60':'Hybrid 20/60'}
COLORS=['#0072B2','#56B4E9','#009E73','#D55E00','#CC79A7']

def read(p): return json.loads(p.read_text())
def save(fig,out,name):
    for ext in ['png','svg']: fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--dataset',type=Path,required=True); a=p.parse_args()
    root=a.dataset; v=root/'verification'; out=root/'analysis_jaccard_selection'
    design=read(v/'jaccard_selection_design.json'); n=design['union_size']
    f0=float(read(root/'analysis_progression/summary.json')['baseline_fitness'])
    def load(size):
        d=pd.read_csv(v/f'verified_fitness_{size}.csv'); m=read(v/f'shortlist_{size}.json')
        if m['evaluation_provenance']!=design['evaluation_provenance'] or len(d)!=len(m['rows']) or d.config_hash.duplicated().any() or set(d.config_hash)!=set(r['config_hash'] for r in m['rows']): raise ValueError(f'Shortlist mismatch: {size}')
        cols=['config_hash','scenario','predicted_rank','predicted_fitness','budget_used_m']
        z=d.merge(pd.DataFrame(m['rows'])[cols],on='config_hash',suffixes=('','_frozen'),validate='one_to_one')
        for c in ['predicted_rank','predicted_fitness','budget_used_m']:
            if not np.allclose(z[c],z[c+'_frozen'],rtol=0,atol=1e-8): raise ValueError(f'Mismatch {size}: {c}')
        if not z.scenario.eq(z.scenario_frozen).all(): raise ValueError('Scenario mismatch')
        if not np.isfinite(d.loc[d.status.eq('verified'),'verified_fitness']).all(): raise ValueError('Nonfinite verified score')
        return d
    union=load(n); old=pd.concat([load(i) for i in [80,40,480,400]],ignore_index=True)
    ref=pd.concat([old,union],ignore_index=True); ref=ref[ref.status.eq('verified')].copy()
    if ((ref.groupby('config_hash').verified_fitness.max()-ref.groupby('config_hash').verified_fitness.min())>1e-10).any(): raise ValueError('Conflicting verified scores: recollect')
    ref=ref.drop_duplicates('config_hash').sort_values(['verified_fitness','config_hash'],ascending=[False,True]); best_ref=float(ref.verified_fitness.iloc[0]); top10=set(ref.head(10).config_hash)
    old_ok=old[old.status.eq('verified')].drop_duplicates('config_hash'); old_best=float(old_ok.verified_fitness.max())
    old_top10=set(old_ok.sort_values(['verified_fitness','config_hash'],ascending=[False,True]).head(10).config_hash)
    if best_ref<=f0: raise ValueError('Reference does not improve baseline')
    out.mkdir(exist_ok=True); stats=[]; members=[]; curves=[]; sets={}
    for label,s in design['strategies'].items():
        m=pd.DataFrame(s['rows']); d=m[['config_hash','selection_order','max_similarity_to_prior']].merge(union,on='config_hash',how='left',validate='one_to_one').sort_values('selection_order')
        if len(d)!=80 or d.status.isna().any(): raise ValueError(f'Incomplete shortlist {label}')
        d['strategy']=label; d['verified_gain_pp']=np.where(d.status.eq('verified'),100*(d.verified_fitness-f0),np.nan); members.append(d); sets[label]=set(d.config_hash)
        q=d[d.status.eq('verified')].sort_values(['verified_fitness','config_hash'],ascending=[False,True]); complete=len(q)==80
        if q.empty: raise ValueError(f'No verified results {label}')
        best=q.iloc[0]; top=q.head(10); regret=100*(best_ref-best.verified_fitness)
        stats.append(dict(strategy=label,selected=len(d),verified=len(q),all_verified=complete,best_scenario=best.scenario,best_global_rank=int(best.predicted_rank),best_fitness=best.verified_fitness,best_gain_pp=best.verified_gain_pp,best_budget_km=best.budget_used_m/1000,mean_top10_gain_pp=top.verified_gain_pp.mean() if len(q)>=10 else np.nan,tenth_gain_pp=top.verified_gain_pp.iloc[-1] if len(q)>=10 else np.nan,observed_recall_at10=len(set(q.config_hash)&top10)/10,prior_reference_top10_overlap=len(set(q.config_hash)&old_top10)/10,regret_pp=regret,retained_improvement_pct=100*(best.verified_fitness-f0)/(best_ref-f0),mean_pairwise_jaccard=s['mean_pairwise_jaccard'],max_pairwise_jaccard=s['max_pairwise_jaccard'],max_archive_rank=int(d.predicted_rank.max()),mean_prediction_bias_pp=100*(q.predicted_fitness-q.verified_fitness).mean()))
        seen=[]
        for r in d.itertuples():
            if np.isfinite(r.verified_gain_pp): seen.append(r.verified_gain_pp)
            curves.append(dict(strategy=label,selected=r.selection_order,best_gain_pp=max(seen) if seen else np.nan,tenth_gain_pp=sorted(seen,reverse=True)[9] if len(seen)>=10 else np.nan))
    stats=pd.DataFrame(stats); members=pd.concat(members); curves=pd.DataFrame(curves)
    stats.to_csv(out/'strategy_summary.csv',index=False); members.to_csv(out/'strategy_members.csv',index=False); curves.to_csv(out/'recovery_curves.csv',index=False)
    ref.to_csv(out/'combined_reference.csv',index=False); ref.head(10).to_csv(out/'best_observed_10.csv',index=False)
    overlap=pd.DataFrame({k:{j:len(s&t) for j,t in sets.items()} for k,s in sets.items()}); overlap.to_csv(out/'strategy_overlap.csv')
    (out/'summary.json').write_text(json.dumps(dict(union_size=n,prior_verified=len(old_ok),prior_best=old_best,combined_verified=len(ref),combined_best=best_ref,all_strategies_complete=bool(stats.all_verified.all())),indent=2)+'\n')
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,1,figsize=(8,7),layout='constrained',sharex=True)
    for (label,g),c in zip(curves.groupby('strategy',sort=False),COLORS):
        for ax,col in zip(axes,['best_gain_pp','tenth_gain_pp']): ax.step(g.selected,g[col],where='post',label=LABELS[label],color=c,lw=1.8)
    for ax,y in zip(axes,['Best verified gain (pp)','10th-best verified gain (pp)']): ax.set_ylabel(y); ax.grid(alpha=.2)
    axes[0].axhline(100*(best_ref-f0),color='black',ls=':',label='Best observed reference'); axes[0].legend(ncol=2,fontsize=8); axes[-1].set_xlabel('Selected configurations (in selection order)'); axes[-1].set_xlim(1,80); save(fig,out,'01_recovery')
    fig,axes=plt.subplots(1,2,figsize=(9,4.7),layout='constrained'); x=np.arange(len(stats)); labs=[LABELS[k] for k in stats.strategy]
    for ax,col,y in zip(axes,['retained_improvement_pct','mean_pairwise_jaccard'],['Retained observed improvement (%)','Mean pairwise Jaccard']):
        bars=ax.bar(x,stats[col],color=COLORS); ax.set_xticks(x,labs,rotation=35,ha='right'); ax.set_ylabel(y); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True); ax.bar_label(bars,fmt='%.2f',padding=3); ax.set_ylim(0,110 if col.startswith('retained') else 1.1)
    save(fig,out,'02_quality_and_diversity')
    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    for i,(label,g) in enumerate(members.groupby('strategy',sort=False)):
        q=g[g.status.eq('verified')]; jitter=np.linspace(-.17,.17,len(q)); ax.scatter(i+jitter,q.verified_gain_pp,s=17,color=COLORS[i],alpha=.6); ax.scatter(i,q.verified_gain_pp.max(),marker='D',s=55,color=COLORS[i],edgecolor='black',zorder=3)
    ax.axhline(100*(best_ref-f0),ls=':',color='black',label='Best observed reference'); ax.set_xticks(x,labs,rotation=20,ha='right'); ax.set_ylabel('Verified fitness gain (pp)'); ax.legend(); ax.grid(axis='y',alpha=.2); save(fig,out,'03_verified_distributions')
    print(stats[['strategy','verified','best_fitness','best_global_rank','observed_recall_at10','retained_improvement_pct','mean_pairwise_jaccard']].to_string(index=False)); print(f'Outputs: {out}')
    if not stats.all_verified.all(): print('WARNING: some selections not verified; metrics are observed, not complete equal-budget results.')

if __name__=='__main__': main()
