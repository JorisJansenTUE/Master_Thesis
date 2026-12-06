"""Screening regret and recall@10, using matched held-out fitness records."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator, MaxNLocator, FuncFormatter

TAG='tt_delay_trial08_added'
METHODS={'TT':'Travel time','ACC':'Direct accessibility','FIT':'Direct fitness','UD':'UD'}
COLORS={'TT':'#377EB8','ACC':'#EF8A32','FIT':'#39965C','UD':'#777777'}
STYLES={'TT':'-','ACC':'-','FIT':'-','UD':':'}
PLOT_METHODS=tuple(METHODS)
COLUMN_WIDTH=252/72.27


def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def load(v3,dataset,label,n,ud_root=None):
    report=v3/'comparison_report'/label/'paired_predictions.csv'
    ranking=dataset/'runs'/TAG/'ranking_trial08_production_freeflow'
    cfg=read(ranking/'evaluation_config.json')
    ud=(v3/'comparison_predictions'/label/'unchanged_delay'
        if ud_root is None else ud_root/label)
    uc=read(ud/'provenance.json'); us=read(ud/'summary.json')
    assert cfg['truth_policy']=='production' and cfg['floor']=='freeflow'
    assert uc['method']==us['method']=='unchanged_delay' and us['count']==n
    assert uc['ranking_sha256']==sha(ranking/'scenario_fitness.csv')
    assert uc['ranking_config_sha256']==sha(ranking/'evaluation_config.json')
    ids=read(dataset/'splits.json')['test']
    assert len(set(ids))==len(ids)==n and cfg['split_sha256']==sha(dataset/'splits.json')
    manifest=dataset/'preparation_metadata'/'source_manifest.csv'
    assert cfg['manifest_sha256']==sha(manifest)
    m=pd.read_csv(manifest,dtype=str); m=m[m.split=='test']
    assert set(m.scenario)==set(ids) and len(m)==n and m.fingerprint.notna().all() and m.fingerprint.nunique()==n
    fingerprints=set(m.fingerprint)
    d=pd.read_csv(report,dtype={'scenario':str}).set_index('scenario',verify_integrity=True)
    u=pd.read_csv(ud/'fitness_predictions.csv',dtype={'scenario':str}).set_index('scenario',verify_integrity=True)
    tt=pd.read_csv(ranking/'scenario_fitness.csv',dtype={'scenario':str}).set_index('scenario',verify_integrity=True)
    assert set(d.index)==set(u.index)==set(tt.index)==set(ids)
    u=u.loc[d.index];tt=tt.loc[d.index]
    assert np.allclose(d.actual,u.fitness_actual,atol=1e-8,rtol=0)
    assert np.allclose(d.actual,tt.fitness_matsim,atol=1e-8,rtol=0)
    assert np.allclose(d['Travel time'],tt.fitness_gnn,atol=1e-8,rtol=0)
    d['UD']=u.fitness_predicted
    cols=['actual','fitness_baseline',*METHODS.values()]
    assert np.isfinite(d[cols].to_numpy(float)).all()
    assert d[cols].ge(0).all().all() and d[cols].le(1).all().all()
    b=read(dataset/'accessibility_targets'/'provenance.json')['baseline_fitness']
    assert np.allclose(d.fitness_baseline,b,atol=1e-10,rtol=0) and b<1
    return d[cols].reset_index(),cfg,b,fingerprints


def screening(d,b):
    # Sort ties by scenario ID. Exact best-fitness recovery accepts tied optima.
    d=d.sort_values('scenario').reset_index(drop=True)
    y=d.actual.to_numpy(float); n=len(y); k=np.arange(1,n+1)
    true=np.argsort(-y,kind='stable'); top10=true[:10]; best=y.max()
    pieces=[]
    for method in PLOT_METHODS:
        order=np.argsort(-d[METHODS[method]].to_numpy(float),kind='stable')
        cum=np.maximum.accumulate(y[order]); regret=best-cum
        recall=np.cumsum(np.isin(order,top10))/10
        pieces.append(pd.DataFrame(dict(method=method,k=k,best_verified_fitness=cum,
            regret_fitness_pp=100*regret,regret_insufficiency_pp=100*regret/(1-b),recall_at_10=recall)))
    return pd.concat(pieces,ignore_index=True)


def plot(curves,out,name,usetex):
    plt.rcParams.update({'font.family':'serif','font.serif':['Computer Modern Roman','STIXGeneral','DejaVu Serif'] if usetex else ['STIXGeneral','DejaVu Serif'],
        'mathtext.fontset':'stix','text.usetex':usetex,'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
        'legend.fontsize':8,'axes.linewidth':.6,'axes.spines.top':True,'axes.spines.right':True,
        'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':600,
        'xtick.major.size':2.8,'ytick.major.size':2.8,'xtick.major.width':.6,'ytick.major.width':.6})
    fig,axs=plt.subplots(2,1,figsize=(COLUMN_WIDTH,3.35),sharex=True)
    fig.subplots_adjust(left=.18,right=.94,bottom=.135,top=.94,hspace=.25)
    n=int(curves.k.max())
    visible=curves[curves.method.isin(PLOT_METHODS)]

    # Solid colored surrogates, a neutral dash-dot analytical benchmark.
    # Plot the reference behind the measured curves, with no competing dashes.
    for ax in axs:
        ax.set_xscale('log')
        ax.set_xlim(1,n)
        ax.margins(x=0)
        ax.grid(axis='y',which='major',color='.90',lw=.4)
        ax.set_axisbelow(True)
        ax.axvline(80,color='.72',ls='-',lw=.7,zorder=1)
        ax.tick_params(axis='both',which='major',pad=3)
        # Keep the boundary curves visible when they coincide with y=0 or y=1.
        for spine in ax.spines.values():
            spine.set_zorder(2)

    for method in ('UD','ACC','FIT','TT'):
        d=visible[visible.method==method].sort_values('k')
        for ax,metric in zip(axs,('regret_insufficiency_pp','recall_at_10')):
            ax.step(d.k,d[metric],where='post',color=COLORS[method],
                    ls=STYLES[method],lw=1.2,
                    label=method,zorder=4 if method=='TT' else 3,
                    solid_capstyle='butt',dash_capstyle='butt',clip_on=False)

    for i,ax in enumerate(axs):
        ax.text(0,1.025,f'({chr(97+i)})',transform=ax.transAxes,
                va='bottom',ha='left',fontweight='bold',fontsize=8)

    # Zero is the lower axis boundary. The upper limit is a major tick too.
    ymax=float(visible.regret_insufficiency_pp.max())
    if ymax<=0:
        ymax=1.0
    locator=MaxNLocator(nbins=5,steps=[1,2,2.5,5,10])
    yticks=locator.tick_values(0,ymax)
    yticks=yticks[yticks>=0]
    axs[0].set_ylim(0,yticks[-1])
    axs[0].set_yticks(yticks)
    axs[0].set_ylabel('Regret [pp]')
    axs[0].yaxis.set_major_formatter(FuncFormatter(lambda x,pos: f'{x:g}'))

    axs[1].set_ylim(0,1)
    axs[1].set_yticks([0,.2,.4,.6,0.8,1])
    axs[1].set_ylabel('Top-10 recall')
    axs[1].yaxis.set_major_formatter(FuncFormatter(lambda x,pos: f'{x:g}'))
    axs[1].set_xlabel('Retained intervention sets',labelpad=5)

    # Label the actual shortlist threshold; 80 replaces 100 to avoid crowding.
    # The first and last ticks coincide exactly with the edges in every panel.
    ticks=sorted({1,n,*[k for k in (10,80,1000) if 1<k<n]})
    axs[1].xaxis.set_major_locator(FixedLocator(ticks))
    axs[1].xaxis.set_major_formatter(FixedFormatter([str(x) for x in ticks]))
    axs[1].xaxis.set_minor_locator(NullLocator())
    axs[0].tick_params(axis='x',length=0,labelbottom=False)

    handles,labels=axs[0].get_legend_handles_labels()
    legend=dict(zip(labels,handles))
    boxed_legend=axs[0].legend(
        [legend[m] for m in PLOT_METHODS], PLOT_METHODS,
        loc='upper right', ncol=1, frameon=True, fancybox=False, shadow=False,
        facecolor='white', edgecolor='.65', framealpha=1,
        borderpad=.35, labelspacing=.24, handlelength=2.1,
        handletextpad=.45, borderaxespad=.45)
    boxed_legend.get_frame().set_linewidth(.5)
    for ext in ('pdf','svg','png'):
        fig.savefig(out/f'{name}.{ext}')
    plt.close(fig)


def replot(source,out,usetex):
    # Use the exact numerical curves already exported by the audited original script.
    out.mkdir(parents=True,exist_ok=False)
    for name,n in [('combined',6280),('low',3173),('high',3107)]:
        f=source/f'f1_{name}_curves.csv'
        d=pd.read_csv(f)
        assert set(PLOT_METHODS)<=set(d.method)<=set(PLOT_METHODS)|{'Oracle'},f
        for method in PLOT_METHODS:
            q=d[d.method==method].sort_values('k')
            assert np.array_equal(q.k,np.arange(1,n+1)),(name,method)
            r=q.regret_insufficiency_pp.to_numpy(float); c=q.recall_at_10.to_numpy(float)
            assert np.isfinite(r).all() and np.isfinite(c).all()
            assert (r>=-1e-10).all() and (np.diff(r)<=1e-10).all() and abs(r[-1])<=1e-10
            assert (c>=0).all() and (c<=1).all() and (np.diff(c)>=-1e-10).all() and c[-1]==1
        plot(d,out,f'f1_{name}',usetex)
        # Preserve the original numeric strings; omit the unused oracle rows.
        with f.open(newline='') as src, (out/f.name).open('w',newline='') as dst:
            reader=csv.DictReader(src)
            writer=csv.DictWriter(dst,fieldnames=reader.fieldnames)
            writer.writeheader()
            writer.writerows(row for row in reader if row['method'] in PLOT_METHODS)
    print('PASS: replotted existing numerical curves:',out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'locarno_ETH_Model');p.add_argument('--out',type=Path,default=None);p.add_argument('--ud-root',type=Path,default=None,help='Optional directory containing internal/ and external/ UD outputs');p.add_argument('--usetex',action='store_true');p.add_argument('--curves-dir',type=Path,help='Replot previously exported F1 curves without repeating input audit');a=p.parse_args()
    if a.out is None: a.out=a.root/'publication_plots'/'f1_final'
    if a.curves_dir is not None:
        replot(a.curves_dir,a.out,a.usetex);return
    v3=a.root/'gnn_training_tt_delay_expanded_v3';ext=a.root/'gnn_training_tt_delay_trial08_seed123_test'
    lo,c1,b1,fp1=load(v3,v3,'internal',3173,a.ud_root);hi,c2,b2,fp2=load(v3,ext,'external',3107,a.ud_root)
    for key in ('fitness_version','settings','truth_policy','floor','reference_sha256','mask_sha256','checkpoint_sha256'):
        assert c1[key]==c2[key],key
    assert np.isclose(b1,b2,atol=1e-10,rtol=0) and not set(lo.scenario)&set(hi.scenario)
    assert not fp1 & fp2, 'Duplicate intervention fingerprints across test sets'
    original=pd.read_csv(v3/'preparation_metadata'/'source_manifest.csv',dtype=str)
    assert not fp2 & set(original.fingerprint), 'High-budget test fingerprint already present in V3 dataset'
    a.out.mkdir(parents=True,exist_ok=False)
    for name,d,b in [('combined',pd.concat([lo,hi],ignore_index=True),b1),('low',lo,b1),('high',hi,b2)]:
        curves=screening(d,b);curves.to_csv(a.out/f'f1_{name}_curves.csv',index=False)
        plot(curves,a.out,f'f1_{name}',a.usetex)
        for method in PLOT_METHODS:
            q=curves[curves.method==method]; first=int(q.loc[q.regret_fitness_pp==0,'k'].min());r80=float(q.loc[q.k==80,'recall_at_10'].iloc[0]);print(name,method,'first zero regret',first,'recall@10 at 80',r80,flush=True)
            if name=='combined' and method=='TT' and (first!=13 or not np.isclose(r80,.8)):print('WARNING: historical screening check differs; inspect tied best scores and input versions.')
    print('PASS:',a.out)

if __name__=='__main__':main()
