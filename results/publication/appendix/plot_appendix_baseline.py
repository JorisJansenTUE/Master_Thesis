"""Baseline maps and population-weighted distributions from verified Trial08 cache."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap, AsinhNorm
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
from .appendix_common import ROOT, OUT, WIDTH, COL, MODES, COLORS, style, save, read, run, table
import results.publication.plot_f4 as f4

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--run',type=Path);p.add_argument('--out',type=Path);p.add_argument('--origins',type=Path);p.add_argument('--municipalities',type=Path);p.add_argument('--usetex',action='store_true');a=p.parse_args()
    out=a.out or a.root/'publication_plots'/'appendix';out.mkdir(parents=True,exist_ok=True);style(a.usetex)
    s=read((a.run or run(a.root,321))/'optimization_state.json');base=Path(s['baseline']);ref=Path(s['reference']);orig=a.origins or Path(s['spatial_dir'])/'origins.gpkg'
    if f4.sha(ref)!=s['reference_sha256']: raise ValueError('Reference hash changed')
    if f4.sha(ref.with_name(ref.stem+'_attachments.json'))!=s['attachment_sha256']:raise ValueError('Attachment reference changed')
    r=read(ref); threshold=.5*float(r['mean_car_jobs'][f4.COL]);raw,score=f4.load_cache(base,ref,threshold)
    grid=gpd.read_file(orig,layer='origins').to_crs('EPSG:2056')[['hex_id','geometry']].copy();grid['hex_id']=grid.hex_id.astype(str)
    if not grid.hex_id.is_unique:raise ValueError('Duplicate origins')
    stats=[];pop=None
    for m in MODES:
        q=raw[raw['mode'].eq(m)].set_index('hex_id');
        if set(q.index)!=set(grid.hex_id):raise ValueError('Origin set mismatch')
        q=q.loc[grid.hex_id];w=q.population.to_numpy(float);j=q.effective_jobs.to_numpy(float)
        if pop is None:pop=w
        if not np.array_equal(pop,w) or w.sum()<=0:raise ValueError('Population mismatch')
        u=np.maximum(0,1-j/threshold)**2;c=w*u/(3*w.sum())
        comp=next(x for x in score['components'] if x['mode']==m)
        if not np.isclose(1-np.average(u,weights=w),comp['mode_score'],atol=1e-10,rtol=0):raise ValueError('Modal score mismatch')
        grid[m+'_jobs']=j;grid[m+'_local']=u;grid[m+'_weighted']=1e5*c;grid[m+'_attached']=q.attached.to_numpy(bool)
        stats.append([MODES[m],np.average(j,weights=w),100*w[j>=threshold].sum()/w.sum(),100*np.average(u,weights=w),100*c.sum()])
    grid['population']=pop
    if not np.isclose(sum(x[-1] for x in stats),100*(1-score['fitness']),atol=1e-8,rtol=0):raise ValueError('Baseline objective mismatch')
    if not np.isclose(stats[0][1],2*threshold,atol=1e-6):raise ValueError('Threshold mismatch')
    pd.DataFrame(grid.drop(columns='geometry')).to_csv(out/'baseline_hexagons.csv',index=False)
    pd.DataFrame(stats,columns=['mode','mean_jobs','sufficient_pct','modal_insufficiency_pct','objective_contribution_pp']).to_csv(out/'baseline_modal_stats.csv',index=False)
    table(out,'app_baseline_stats','Population-weighted baseline accessibility and insufficiency.', ['Mode','Jobs','Suff. [%]','Insuff. [%]'],[[x[0],round(x[1]),round(x[2],2),round(x[3],2)] for x in stats],wide=True)
    bounds=f4.shared_extent([(grid,None,None)]);muni=f4.boundary(grid,a.municipalities)
    # Accessibility maps show all attached origins, not only inhabited ones.
    # Weighted insufficiency maps show no-resident cells in F4 grey.
    jobsmax=max(float(grid[m+'_jobs'].max()) for m in MODES)
    weighted=np.concatenate([grid.loc[pop>0,m+'_weighted'].to_numpy() for m in MODES]);pos=weighted[weighted>0]
    vmax=float(pos.max()) if len(pos) else 1.; lin=float(np.median(pos)) if len(pos) else 1.
    seq_jobs=LinearSegmentedColormap.from_list('jobs',['#f7fbff','#9acde5','#3988bc','#174d80'])
    seq_bad=LinearSegmentedColormap.from_list('bad',['#ffffff','#f5bc78','#da7621','#9b410b'])
    for kind,cmap,norm,label in [('jobs',seq_jobs,Normalize(0,jobsmax),'Employment opportunities within 20 min [jobs]'),('weighted',seq_bad,AsinhNorm(linear_width=max(lin,1e-12),vmin=0,vmax=vmax),'Contribution to baseline insufficiency [0.001 pp]')]:
        fig,axs=plt.subplots(1,3,figsize=(WIDTH,3.0));fig.subplots_adjust(left=.02,right=.98,top=.88,bottom=.22,wspace=.04)
        for i,(ax,m) in enumerate(zip(axs,MODES)):
            valid=grid[m+'_attached'] if kind=='jobs' else pop>0
            grid.loc[~valid].plot(ax=ax,color=f4.NO_RESIDENTS,edgecolor='white',linewidth=.12) if (~valid).any() else None
            grid.loc[valid].plot(ax=ax,column=m+'_'+kind,cmap=cmap,norm=norm,edgecolor='white',linewidth=.12) if valid.any() else None
            f4.outline(ax,grid,muni);f4.frame(ax,bounds,i==0)
            ax.set_title(f'({chr(97+i)}) {MODES[m]}'+(f'\n{stats[i][2]:.1f}% sufficient' if kind=='weighted' else ''))
        cax=fig.add_axes([.22,.13,.56,.035]);cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal');cb.set_label(label)
        fig.legend(handles=[Patch(facecolor=f4.NO_RESIDENTS,label='Unattached origin' if kind=='jobs' else 'No weighted residents')],loc='lower center',frameon=False,bbox_to_anchor=(.5,.005))
        save(fig,out,'app_baseline_'+kind+'_maps')
    # Two complementary empirical distributions. Exact weighted steps, including mass at zero.
    for kind in ('jobs','local'):
        fig,ax=plt.subplots(figsize=(COL,2.4));fig.subplots_adjust(left=.19,right=.96,bottom=.20,top=.96)
        for m in MODES:
            vals=grid.loc[pop>0,m+'_'+kind].to_numpy();weights=pop[pop>0];order=np.argsort(vals);v=vals[order];w=weights[order];unique,idx=np.unique(v,return_index=True);mass=np.add.reduceat(w,idx);cdf=100*np.cumsum(mass)/w.sum();ax.step(np.r_[0,unique],np.r_[0,cdf],where='post',color=COLORS[m],label=MODES[m],lw=1.3)
        if kind=='jobs':ax.axvline(threshold,color='.35',ls='--',lw=.8,label='Sufficiency threshold');ax.set_xlabel('Employment opportunities within 20 min [jobs]');ax.set_xlim(left=0)
        else:ax.set(xlabel='Local accessibility insufficiency',xlim=(0,1))
        ax.set(ylabel='Cumulative population [%]',ylim=(0,102));ax.grid(axis='y',color='.90',lw=.4);ax.legend(frameon=False,loc='lower right');save(fig,out,'app_baseline_'+kind+'_distribution')
    print('Baseline fitness',score['fitness'],'threshold',threshold,'weighted population',pop.sum());print(pd.DataFrame(stats).to_string(index=False,header=False))
if __name__=='__main__':main()
