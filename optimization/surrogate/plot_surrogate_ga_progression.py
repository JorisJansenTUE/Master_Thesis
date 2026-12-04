#!/usr/bin/env python3
"""Read-only analysis of a completed frozen TT surrogate GA (Trial08).
No MATSim, routing, inference or changes to the optimisation archive.
Requires pandas, numpy, matplotlib. Outputs PNG, SVG, CSV and JSON.
"""
import argparse
import json
from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path.home() / 'locarno_ETH_Model'
DEFAULT = BASE / 'GA_surrogate/tt_v3_50km_seed123_parallel'
BLUE, GREY, ORANGE = '#0072B2', '#64748b', '#D55E00'
MODES = {'car': ('Car', '#64748b'), 'bike': ('Bicycle', '#009E73'), 'pt': ('Public transport', '#0072B2')}
TYPES = {'protected_bike_lane': ('Protected bicycle lanes', '#007f70'),
         'bicycle_street': ('Bicycle streets', '#2664ae'),
         'dedicated_bus_lane': ('Dedicated bus lanes', '#b52d82'),
         'destination_only': ('Destination-only streets', '#d67a16')}

def read(p):
    return json.loads(p.read_text())

def jaccard(sets):
    vals = [len(a & b)/len(a | b) if a | b else 1. for a,b in combinations(sets,2)]
    return float(np.mean(vals)) if vals else None

def keys(e):
    return {(str(i['segment_id']), i['intervention_type'], i.get('road_space_variant'),
             tuple(sorted(map(str, i.get('target_link_ids') or [])))) for i in e['interventions']}

def save(fig, out, stem):
    for ext in ('png','svg'):
        fig.savefig(out/f'{stem}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved',stem)

def axis(ax, ylabel, xlabel='Generation'):
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)

def qband(ax, frame, col, color=BLUE, label='New candidates: median and IQR'):
    q = frame.groupby('generation')[col].quantile([.25,.5,.75]).unstack()
    x=q.index.to_numpy(float)
    ax.fill_between(x,q[.25].to_numpy(float),q[.75].to_numpy(float),color=color,alpha=.16)
    ax.plot(x,q[.5].to_numpy(float),color=color,lw=1.8,label=label)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=DEFAULT)
    p.add_argument('--output',type=Path)
    p.add_argument('--baseline-fitness',type=float,help='Explicit baseline fitness if cache unavailable; record override in summary')
    a=p.parse_args(); root=a.dataset.resolve(); out=a.output or root/'analysis_progression'
    s=read(root/'optimization_state.json')
    if s.get('phase')!='complete' or s.get('evaluation_backend')!='surrogate_tt':
        raise ValueError('Expected completed surrogate_tt GA')
    h=pd.DataFrame(s['history']).sort_values('generation').reset_index(drop=True)
    if h.generation.tolist()!=list(range(s['generations'])):
        raise ValueError('Missing or duplicated completed generations')
    # Use the actual fixed baseline cache, not a rounded value from slides.
    bp=Path(s['baseline'])/'accessibility_trial08/fitness.json'
    if a.baseline_fitness is None:
        b=read(bp)
        if b.get('fitness_version')!=s.get('fitness_version') or b.get('reference_sha256')!=s.get('reference_sha256'):
            raise ValueError('Baseline fitness cache is incompatible with GA state')
        f0=float(b['fitness']); base_source=str(bp)
    else:
        f0=a.baseline_fitness; base_source='explicit --baseline-fitness override'
    if not 0<=f0<1: raise ValueError('Invalid baseline fitness')
    # Each intervention record consumes its physical segment length, including
    # separately counted bus directions. Match the production budget definition.
    seg=pd.read_csv(root/'street_segments.csv.gz',dtype={'segment_id':str})
    if seg.segment_id.duplicated().any(): raise ValueError('Duplicate segment IDs')
    lengths=seg.set_index('segment_id').length_m.to_dict()
    rows=[]; entries={}
    for key,e in s['archive'].items():
        if e.get('fitness_source')!='surrogate_tt': continue
        f=float(e['fitness'])
        if not np.isfinite(f) or not 0<=f<=1: raise ValueError(f'Invalid score: {key}')
        comp={c['mode']:float(c['mode_score']) for c in e['components']}
        if set(comp)!=set(MODES) or not np.isclose(np.mean(list(comp.values())),f,atol=1e-10,rtol=0):
            raise ValueError(f'Modal score mismatch: {key}')
        km={k:0. for k in TYPES}; count=Counter()
        for iv in e['interventions']:
            k=iv['intervention_type']; km[k]+=float(lengths[str(iv['segment_id'])])/1000; count[k]+=1
        budget=float(e['budget_used_m'])/1000
        if not np.isclose(sum(km.values()),budget,atol=1e-7,rtol=0):
            raise ValueError(f'Budget mismatch: {key}')
        diag=e.get('prediction_diagnostics',{}); n=diag.get('car_predicted_count',0)
        row=dict(config_hash=key,scenario=e['scenario'],generation=int(e['evaluated_generation']),
                 created_generation=int(e['created_generation']),fitness=f,budget_km=budget,
                 operator=e.get('ancestry',{}).get('operator','initial'),interventions=len(e['interventions']),
                 **{m+'_score':v for m,v in comp.items()}, **{k+'_km':v for k,v in km.items()},
                 **{k+'_count':count[k] for k in TYPES}, **e.get('timings',{}),
                 floor_clip_pct=100*diag.get('clipped_to_freeflow',0)/n if n else np.nan,
                 failed_attempts=e.get('surrogate_failed_attempts',0))
        rows.append(row); entries[key]=e
    d=pd.DataFrame(rows)
    if d.empty: raise ValueError('No valid surrogate evaluations')
    if d.scenario.duplicated().any() or not set(d.generation).issubset(set(h.generation)):
        raise ValueError('Unexpected archive rows')
    d=d.sort_values(['fitness','config_hash'],ascending=[False,True]).reset_index(drop=True)
    d['archive_rank']=np.arange(1,len(d)+1)
    d['gain_pp']=100*(d.fitness-f0)
    h['best_gain_pp']=100*(h.best_fitness-f0)
    h['mean_gain_pp']=100*(h.mean_successful_fitness-f0)
    by=d.groupby('generation'); counts=by.size().reindex(h.generation,fill_value=0)
    h['new_surrogate_evaluations']=counts.to_numpy(); h['cumulative_evaluations']=counts.cumsum().to_numpy()
    # The full historical populations are not saved. Archive elite trajectories
    # below use all configurations evaluated up to each checkpoint, NOT population membership.
    elite=[]
    for g in h.generation:
        top=d.loc[d.generation<=g].head(10)
        if top.empty: continue
        top_sets=[keys(entries[k]) for k in top.config_hash]
        elite.append(dict(generation=int(g),archive_top10_exact_jaccard=jaccard(top_sets),
                          archive_best_fitness=float(top.iloc[0].fitness),
                          **{k+'_km':float(top[k+'_km'].mean()) for k in TYPES},
                          **{m+'_score':float(top[m+'_score'].mean()) for m in MODES}))
    el=pd.DataFrame(elite).set_index('generation').reindex(h.generation)
    if not np.allclose(el.archive_best_fitness,h.best_fitness,atol=1e-10,rtol=0):
        print('NOTE: cumulative archive best differs from current population best; curves labelled separately.')
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':12,'axes.titlesize':15,'axes.labelsize':12,'legend.fontsize':10,
                         'figure.titlesize':18,'svg.fonttype':'none','font.family':'DejaVu Sans'})
    # 1. Full-population convergence and unique evaluation count.
    fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for panel,x,xlabel in zip(ax,[h.generation,h.cumulative_evaluations],['Generation','Cumulative unique surrogate evaluations']):
        panel.plot(x,h.best_gain_pp,color=BLUE,lw=2.3,label='Population best (predicted)')
        panel.plot(x,h.mean_gain_pp,color=GREY,lw=1.8,label='Population mean (successful)')
        panel.axhline(0,color='#9ca3af',ls='--',lw=1,label='Baseline')
        axis(panel,'Fitness gain over baseline (pp)',xlabel)
    ax[0].legend(loc='best',frameon=False)
    fig.suptitle('Surrogate GA convergence',fontweight='bold'); save(fig,out,'01_convergence')
    # 2. Distribution of new candidates, separate from population summaries.
    fig,ax=plt.subplots(figsize=(11,4.8),layout='constrained')
    ax.scatter(d.generation,d.gain_pp,s=6,alpha=.13,color=BLUE,rasterized=True,label='Newly evaluated configurations')
    qband(ax,d,'gain_pp'); ax.plot(h.generation,h.best_gain_pp,color=ORANGE,lw=2,label='Population best')
    ax.axhline(0,color=GREY,ls='--',lw=1); axis(ax,'Predicted fitness gain (pp)'); ax.legend(frameon=False,ncol=2)
    ax.set_title('Distribution of newly evaluated candidates',fontweight='bold'); save(fig,out,'02_candidate_distribution')
    # 3. Actual population budget and diversity; archived elite diversity uses
    # exact intervention keys, whereas population history uses physical segment IDs.
    fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True,layout='constrained')
    for c,l,col in [('mean_budget_km','Population mean',GREY),('best_budget_km','Population best',BLUE),('top10_mean_budget_km','Population top 10 mean',ORANGE)]:
        ax[0].plot(h.generation,h[c],label=l,color=col,lw=1.8)
    ax[0].axhline(s['budget_m']/1000,color='#9ca3af',ls='--',label='Budget ceiling'); axis(ax[0],'Intervention length (km)',''); ax[0].legend(frameon=False,ncol=2)
    ax[1].plot(h.generation,h.mean_segment_jaccard,color=BLUE,lw=2,label='Population: segment Jaccard')
    ax[1].plot(el.index,el.archive_top10_exact_jaccard,color=ORANGE,lw=1.8,label='Archive top 10: exact intervention Jaccard')
    ax[1].set_ylim(0,1.02); axis(ax[1],'Mean pairwise Jaccard similarity'); ax[1].legend(frameon=False)
    fig.suptitle('Budget use and search diversity',fontweight='bold'); save(fig,out,'03_budget_diversity')
    # 4. Composition of newly evaluated candidates and cumulative archive elite.
    fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True,layout='constrained')
    for panel,table,title in [(ax[0],by[[k+'_km' for k in TYPES]].mean(),'Mean of newly evaluated configurations'),(ax[1],el,'Mean of cumulative archive top 10')]:
        panel.stackplot(table.index,*[table[k+'_km'].to_numpy(float) for k in TYPES],colors=[v[1] for v in TYPES.values()],labels=[v[0] for v in TYPES.values()],alpha=.9)
        panel.set_title(title,loc='left'); axis(panel,'Intervention length (km)','' if panel is ax[0] else 'Generation'); panel.set_ylim(0,s['budget_m']/1000*1.03)
    ax[0].legend(frameon=False,ncol=2,loc='upper left'); fig.suptitle('Evolution of intervention composition',fontweight='bold'); save(fig,out,'04_intervention_composition')
    # 5. Modal fitness of cumulative elite + diagnostic freeflow clipping.
    fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for m,(label,color) in MODES.items():
        ax[0].plot(el.index,100*el[m+'_score'],label=label,color=color,lw=2)
    axis(ax[0],'Predicted modal fitness (%)'); ax[0].set_title('Cumulative archive top 10'); ax[0].legend(frameon=False)
    if d.floor_clip_pct.notna().any():
        qband(ax[1],d,'floor_clip_pct',label='Median and IQR'); ax[1].legend(frameon=False)
    else: ax[1].text(.5,.5,'No clipping diagnostics recorded',transform=ax[1].transAxes,ha='center')
    axis(ax[1],'Road predictions clipped to free flow (%)'); ax[1].set_title('Newly evaluated candidates')
    fig.suptitle('Modal scores and surrogate diagnostics',fontweight='bold'); save(fig,out,'05_modal_and_floor_diagnostics')
    # 6. Wall-clock phases (do not sum overlapping subphases) and per-case worker time.
    timing=pd.DataFrame([dict(generation=int(g),**v) for g,v in s.get('surrogate_timings',{}).items()]).sort_values('generation')
    timing=timing[timing.generation.isin(h.generation)]
    jobs=pd.read_csv(root/'surrogate_job_timings.csv') if (root/'surrogate_job_timings.csv').exists() else pd.DataFrame()
    totals={}; worker={}
    if not timing.empty:
        phases={'initial_sampling_s':'Initial sampling','preparation_s':'Scenario preparation','scoring_wall_s':'Surrogate scoring','operator_s':'Genetic operators'}
        totals={label:float(timing[k].fillna(0).sum()) for k,label in phases.items() if k in timing}
        parts={'dynamic_s':'Features','inference_s':'GNN inference','reconstruction_s':'TT reconstruction','accessibility_s':'Accessibility'}
        worker={label:float(d[k].median()) for k,label in parts.items() if k in d}
        fig,ax=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
        ax[0].barh(list(totals),[v/3600 for v in totals.values()],color=BLUE); ax[0].invert_yaxis(); axis(ax[0],'','Recorded phase time (hours)'); ax[0].set_title('GA wall-clock phases')
        ax[1].barh(list(worker),list(worker.values()),color=GREY); ax[1].invert_yaxis(); axis(ax[1],'','Median time per candidate (s)'); ax[1].set_title('Surrogate worker breakdown')
        fig.suptitle('Computational performance',fontweight='bold'); save(fig,out,'06_runtime')
        timing.to_csv(out/'generation_timings.csv',index=False)
    # Operator diagnostics, no claims about causal operator quality.
    opfile=root/'optimization_operator_outcomes.csv'
    if opfile.exists():
        ops=pd.read_csv(opfile); ops=ops.merge(d[['scenario','config_hash']],on='scenario',how='inner',validate='one_to_one')
        ops['gain_over_best_parent']=pd.to_numeric(ops.gain_over_best_parent,errors='coerce')
        stats=[]
        for name,group in ops.groupby('operator'):
            gain=group.gain_over_best_parent.dropna()
            stats.append(dict(operator=name,evaluated=len(group),with_parent_comparison=len(gain),
                              median_gain_pp=100*gain.median() if len(gain) else np.nan,
                              improved_parent_pct=100*(gain>0).mean() if len(gain) else np.nan))
        pd.DataFrame(stats).to_csv(out/'operator_summary.csv',index=False)
    d.to_csv(out/'archive_scores.csv',index=False); h.to_csv(out/'population_history.csv',index=False); el.to_csv(out/'archive_elite_history.csv')
    top=d.iloc[0]; top80=d.head(80); sets=[keys(entries[k]) for k in top80.config_hash]
    final=[entries[k] for k in s['population'] if k in entries]
    summary=dict(dataset=str(root),baseline_fitness=f0,baseline_source=base_source,fitness_source='surrogate_tt',
        completed_generations=len(h),population_size=s['population_size'],archive_entries=len(s['archive']),unique_surrogate_evaluations=len(d),
        non_surrogate_archive_entries=len(s['archive'])-len(d),initial_best_predicted=float(h.best_fitness.iloc[0]),
        final_population_best_predicted=float(h.best_fitness.iloc[-1]),initial_mean_predicted=float(h.mean_successful_fitness.iloc[0]),
        final_mean_predicted=float(h.mean_successful_fitness.iloc[-1]),best_scenario=str(top.scenario),best_generation=int(top.generation),
        best_predicted_fitness=float(top.fitness),best_predicted_gain_pp=float(top.gain_pp),
        best_predicted_relative_insufficiency_reduction_pct=100*(float(top.fitness)-f0)/(1-f0),
        best_budget_km=float(top.budget_km),best_intervention_count=int(top.interventions),
        best_interventions_km={k:float(top[k+'_km']) for k in TYPES},
        initial_population_segment_jaccard=float(h.mean_segment_jaccard.iloc[0]),final_population_segment_jaccard=float(h.mean_segment_jaccard.iloc[-1]),
        final_population_exact_jaccard=jaccard([keys(e) for e in final]),top80_exact_jaccard=jaccard(sets),
        top80_shared_interventions=len(set.intersection(*sets)),
        surrogate_failed_attempts=int(d.failed_attempts.sum()),phase_walltime_s=totals,median_worker_component_s=worker,
        summed_job_elapsed_s=float(jobs.elapsed_s.sum()) if 'elapsed_s' in jobs else None,
        note='Predictions only. New-candidate distributions and cumulative archive elites are not historical full populations. Job elapsed sum includes recorded restarts; phase totals exclude uninstrumented overhead and may include repeated work.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2)); print('Output:',out)

if __name__=='__main__': main()
