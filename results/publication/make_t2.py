"""Generate T2 from the established comparison reports, optionally adding UD.
Run in .venv-gnn. Never modify previous evaluation outputs.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

METHODS = {'TT': 'Travel time', 'ACC': 'Direct accessibility', 'FIT': 'Direct fitness'}
MODES = ('car', 'bike', 'pt')
BS = [('internal', 'Low budget', 3173), ('external', 'High budget', 3107)]


def align_spatial(path, ids, hexids=None):
    with np.load(path, allow_pickle=False) as z:
        h = pd.Index(z['hex_ids'].astype(str)); s = pd.Index(z['scenario_ids'].astype(str)); m = pd.Index(z['modes'].astype(str))
        assert h.is_unique and s.is_unique and m.is_unique
        assert set(s) == set(ids) and set(m) == set(MODES)
        if hexids is None: hexids = h.tolist()
        assert set(h) == set(hexids)
        i = s.get_indexer(ids); j = h.get_indexer(hexids); k = m.get_indexer(MODES)
        x = {name: z[name][np.ix_(i,j,k)] for name in ('actual','predicted')}
        x['baseline'] = z['baseline'][np.ix_(j,k)]; x['population'] = z['population'][j]
        x['hex_ids'] = hexids
    assert all(np.isfinite(x[k]).all() for k in ('actual','predicted','baseline','population'))
    assert (x['population']>=0).all()
    return x


def spatial_rows(x):
    pop = x['population']; mask = pop>0
    assert mask.sum() == 248 and len(pop) == 669
    rows=[]
    for i,mode in enumerate(MODES):
        y=x['actual'][:,mask,i]; p=x['predicted'][:,mask,i]; b=x['baseline'][mask,i]
        error=p-y; delta=y-b; den=np.sum((delta-delta.mean())**2)
        rows.append(dict(mode=mode, delta_r2=1-np.sum(error**2)/den if den else np.nan,
                         population_weighted_mae=np.sum(np.abs(error)*pop[mask])/(len(y)*pop[mask].sum())))
    return rows


def spearman(y, p):
    # Pearson correlation of average ranks, including tied values.
    if np.ptp(y) == 0 or np.ptp(p) == 0:
        return np.nan
    ry = pd.Series(y).rank(method="average").to_numpy(float)
    rp = pd.Series(p).rank(method="average").to_numpy(float)
    return float(np.corrcoef(ry, rp)[0, 1])


def fit_row(y,p):
    e=p-y; den=np.mean((y-y.mean())**2)
    return dict(n=len(y),mae_pp=100*np.mean(np.abs(e)),rmse_pp=100*np.sqrt(np.mean(e**2)),bias_pp=100*np.mean(e),r2=1-np.mean(e**2)/den if den else np.nan,spearman=spearman(y,p))


def verify_close(a,b,rtol=0,atol=1e-8):
    np.testing.assert_allclose(a,b,rtol=rtol,atol=atol)


def load(v3,dataset,label,n,require_ud):
    r=v3/'comparison_report'/label; d=v3/'comparison_predictions'/label
    paired=pd.read_csv(r/'paired_predictions.csv',dtype={'scenario':str}).set_index('scenario',verify_integrity=True)
    ids=json.loads((dataset/'splits.json').read_text())['test']
    assert len(set(ids))==len(ids)==n and set(paired.index)==set(ids)
    paired=paired.loc[ids]
    y=paired.actual.to_numpy(float); b=paired.fitness_baseline.to_numpy(float)
    assert np.isfinite(paired[['actual','fitness_baseline',*METHODS.values()]].to_numpy(float)).all()
    verify_close(b,b[0],atol=1e-10)
    f=pd.read_csv(r/'fitness_table_pp.csv').set_index('method',verify_integrity=True)
    a=pd.read_csv(r/'spatial_metrics.csv'); a=a[a.subset=='Populated'].set_index(['method','mode'],verify_integrity=True)
    fitness=[]; accessibility=[]
    for short,long in METHODS.items():
        row=fit_row(y,paired[long].to_numpy(float)); assert int(f.loc[long,'n'])==n
        for k in ('mae_pp','rmse_pp','bias_pp','r2','spearman'): verify_close(row[k],f.loc[long,k],rtol=1e-5,atol=1e-7)
        fitness.append(dict(method=short,**row))
        if short!='FIT':
            for m in MODES:
                x=a.loc[(long,m)]; assert x.n_hexagons==248
                accessibility.append(dict(method=short,mode=m,delta_r2=x.delta_r2,population_weighted_mae=x.population_weighted_mae))
    if require_ud:
        ud=d/'unchanged_delay'; tt=d/'travel_time'
        meta=json.loads((ud/'summary.json').read_text())
        assert meta['count']==n and meta['method']=='unchanged_delay' and meta['floor']=='freeflow'
        u=pd.read_csv(ud/'fitness_predictions.csv',dtype={'scenario':str}).set_index('scenario',verify_integrity=True)
        assert set(u.index)==set(ids); u=u.loc[ids]
        verify_close(u.fitness_actual,y)
        assert np.isfinite(u.fitness_predicted).all() and u.fitness_predicted.between(0,1).all()
        fitness.append(dict(method='UD',**fit_row(y,u.fitness_predicted.to_numpy(float))))
        x=align_spatial(tt/'accessibility_predictions.npz',ids)
        z=align_spatial(ud/'accessibility_predictions.npz',ids,x['hex_ids'])
        for k in ('actual','baseline','population'): verify_close(x[k],z[k])
        # Cycling is independent of the learned congestion response.
        verify_close(x['predicted'][:,:,1],x['actual'][:,:,1]); verify_close(x['predicted'][:,:,1],z['predicted'][:,:,1])
        # Confirm identical metric convention to the existing report.
        for row in spatial_rows(x):
            old=a.loc[('Travel time',row['mode'])]
            for k in ('delta_r2','population_weighted_mae'): verify_close(row[k],old[k],rtol=1e-7)
        accessibility.extend(dict(method='UD',**row) for row in spatial_rows(z))
    return fitness,accessibility,float(b[0])


def make_tex(out, rows, spatial, require_ud):
    order=(['UD'] if require_ud else [])+(['TT','ACC'] if spatial else ['TT','ACC','FIT'])
    ncols=len(order)+1
    if spatial:
        name='t2_accessibility'; label='tab:accessibility_prediction'
        caption=(r'Employment accessibility prediction at populated origins. '
                 r'$R^2$ refers to baseline-relative accessibility changes; '
                 r'MAE is population-weighted. $^*$Deterministic cycling calculation.')
    else:
        name='t2_fitness'; label='tab:fitness_prediction'
        caption='Scenario-level fitness prediction performance on the low- and high-budget test sets.'
    caption += ' TT: travel time; ACC: direct accessibility.' if spatial else ' TT: travel time; ACC: direct accessibility; FIT: direct fitness.'
    if require_ud: caption+=' UD: unchanged congestion delay.'
    header=' & '.join(['Mode' if spatial else 'Test set',*order])+r' \\'
    lines=[r'\begin{table}[t]',r'\centering',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\footnotesize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l'+'r'*len(order)+r'@{}}',r'\hline',header,r'\hline']

    def group(title):
        lines.append(r'\multicolumn{'+str(ncols)+r'}{@{}l}{\textit{'+title+r'}} \\')

    def add_row(label, data, metric, decimals, minimize, mode=None):
        missing = set(order) - set(data.index)
        if missing:
            raise ValueError(f"Missing methods for {label}, {metric}: {sorted(missing)}")
        vals=[float(data.loc[m,metric]) for m in order]
        finite=[v for v in vals if np.isfinite(v)]
        best=(min(finite) if minimize else max(finite)) if finite else np.nan
        cells=[]
        for m,v in zip(order,vals):
            if not np.isfinite(v):
                cells.append('--'); continue
            cell=f'{v:.{decimals}f}'
            if cell.startswith('-') and float(cell)==0: cell=cell[1:]
            # Highlight ties at displayed precision rather than claiming a visible difference.
            if f'{v:.{decimals}f}'==f'{best:.{decimals}f}': cell=r'\textbf{'+cell+'}'
            if spatial and m in ('TT','UD') and mode=='bike': cell+=r'$^*$'
            cells.append(cell)
        lines.append(' & '.join([label,*cells])+r' \\')

    if spatial:
        for metric,title,decimals,minimize in [('delta_r2',r'$R^2$ of accessibility changes',3,False),('population_weighted_mae','MAE [jobs]',0,True)]:
            for _,budget,_ in BS:
                group(budget+' -- '+title)
                for mode,display in [('car','Car'),('bike','Bicycle'),('pt','PT')]:
                    q=rows[(rows['test_set']==budget)&(rows['mode']==mode)].set_index('method',verify_integrity=True)
                    add_row(display,q,metric,decimals,minimize,mode)
                lines.append(r'\hline')
    else:
        for metric,title,decimals,minimize in [('r2',r'Coefficient of determination ($R^2$)',3,False),('mae_pp','MAE [pp]',3,True),('spearman',r'Spearman rank correlation ($\rho$)',3,False)]:
            group(title)
            for _,budget,_ in BS:
                q=rows[rows['test_set']==budget].set_index('method',verify_integrity=True)
                add_row(budget,q,metric,decimals,minimize)
            lines.append(r'\hline')
    lines.extend([r'\end{tabular*}',r'\end{table}'])
    (out/f'{name}.tex').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.home()/'locarno_ETH_Model');p.add_argument('--out',type=Path);p.add_argument('--include-ud',action='store_true'); a=p.parse_args()
    v3=a.root/'gnn_training_tt_delay_expanded_v3';ext=a.root/'gnn_training_tt_delay_trial08_seed123_test'
    out=a.out or a.root/'publication_plots'/('t2_revised' if a.include_ud else 't2_revised_preliminary')
    fit=[]; acc=[]; baselines=[]
    for label,budget,n in BS:
        f,s,b=load(v3,v3 if label=='internal' else ext,label,n,a.include_ud)
        fit.extend(dict(test_set=budget,**r) for r in f);acc.extend(dict(test_set=budget,**r) for r in s);baselines.append(b)
    verify_close(*baselines,atol=1e-10)
    out.mkdir(parents=True,exist_ok=False)
    f=pd.DataFrame(fit);s=pd.DataFrame(acc)
    f.to_csv(out/'t2_fitness.csv',index=False);s.to_csv(out/'t2_accessibility.csv',index=False)
    make_tex(out,f,False,a.include_ud);make_tex(out,s,True,a.include_ud)
    print(f.to_string(index=False));print(s.to_string(index=False));print('PASS:',out)

if __name__=='__main__': main()
