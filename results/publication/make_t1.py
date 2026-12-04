"""Aggregate raw held-out road-link predictions; no model inference or routing."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

TAG = 'tt_delay_trial08_added'
METHODS = ('NC', 'UD', 'TT')
TARGET = 'road_congestion_delay_change'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def close(a, b, label):
    if not np.isclose(a, b, rtol=2e-5, atol=2e-6):
        raise ValueError(f'{label}: {a} != {b}')


def evaluate(dataset, label, expected_n, checkpoint_hash):
    e = dataset / 'runs' / TAG / 'evaluation_test_parallel'
    splitfile = dataset / 'splits.json'
    ids = read(splitfile)['test']
    cfg = read(e / 'evaluation_config.json')
    summary = read(e / 'summary.json')
    assert len(ids) == len(set(ids)) == expected_n
    assert cfg['scenario_ids'] == ids and cfg['split'] == 'test'
    assert cfg['splits_sha256'] == sha(splitfile)
    assert cfg['checkpoint_sha256'] == checkpoint_hash
    assert cfg['target_type'] == summary['target_type'] == TARGET
    assert summary['split'] == 'test' and summary['scenarios'] == len(ids)
    with (e / 'scenario_metrics.csv').open() as f:
        source = list(csv.DictReader(f))
    records = {r['scenario']: r for r in source}
    assert len(records) == len(source) == len(ids) and set(records) == set(ids)
    assert {p.stem for p in (e / 'predictions').glob('*.npz')} == set(ids)
    names = read(dataset / 'dynamic' / ids[0] / 'dynamic_metadata.json')['feature_names']
    # Match train.py ErrorSummary: any nonzero dynamic feature on an eligible slot.
    regions = {s: dict(n=0, sums=np.zeros(3), squares=np.zeros(3),
                       ae=np.zeros(3), se=np.zeros(3))
               for s in ('all', 'modified', 'unchanged')}
    n_modified_scenarios = 0
    for i, sid in enumerate(ids, 1):
        d = dataset / 'dynamic' / sid
        meta = read(d / 'dynamic_metadata.json')
        assert meta['scenario'] == sid and meta['feature_names'] == names
        x = np.load(d / 'x_dynamic.npy', allow_pickle=False)
        with np.load(e / 'predictions' / f'{sid}.npz', allow_pickle=False) as z:
            mask = z['valid_mask']
            assert mask.dtype == bool and mask.ndim == 2 and mask.shape[1] == 1
            assert x.shape == (len(mask), len(names)) and np.isfinite(x).all()
            assert int(mask.sum()) == int(records[sid]['road_n']) > 0
            vals = []
            for k in ('actual_total_tt_change_s', 'actual_delay_change_s', 'actual_tt_s',
                      'predicted_total_tt_change_s', 'freeflow_change_s',
                      'predicted_delay_change_s', 'predicted_tt_s'):
                a = z[k]; assert a.shape == mask.shape
                vals.append(a[mask].astype(np.float64))
        y, delay, absolute, pred, ff, pred_delay, pred_absolute = vals
        assert all(np.isfinite(a).all() for a in vals)
        # Independent reconstruction checks, allowing float32 storage rounding.
        for a,b in ((y, delay+ff), (pred, pred_delay+ff), (pred-y, pred_absolute-absolute)):
            assert np.allclose(a, b, atol=2e-3, rtol=2e-5), sid
        err = np.column_stack((-y, ff-y, pred-y))
        for j,k in enumerate(('road_no_change_rmse_s','road_unchanged_delay_rmse_s','road_rmse_s')):
            close(np.sqrt(np.mean(err[:,j]**2)), float(records[sid][k]), (sid,k))
        changed = (x.astype(np.float32, copy=False) != 0).any(axis=1)[mask[:,0]]
        n_modified_scenarios += bool(changed.any())
        targets = np.column_stack((y,delay,absolute))
        for region, keep in (('all', np.ones(len(y),bool)), ('modified', changed), ('unchanged', ~changed)):
            s = regions[region]; t = targets[keep]; v = err[keep]
            s['n'] += len(t); s['sums'] += t.sum(axis=0); s['squares'] += (t*t).sum(axis=0)
            s['ae'] += np.abs(v).sum(axis=0); s['se'] += (v*v).sum(axis=0)
        if i % 500 == 0: print(label, i, '/',len(ids),flush=True)
    rows = []
    for region,s in regions.items():
        n = s['n']; assert n > 0, (label,region)
        sst = s['squares'] - s['sums']**2 / n
        for j,method in enumerate(METHODS):
            r2 = [float(1-s['se'][j]/v) if v > 1e-12 else None for v in sst]
            rows.append(dict(test_set=label, subset=region, method=method,
                             scenarios=len(ids), observations=n, rmse_s=float(np.sqrt(s['se'][j]/n)),
                             mae_s=float(s['ae'][j]/n), r2_total_delta=r2[0],
                             r2_delay_delta=r2[1] if method != 'NC' else None,
                             r2_absolute_tt=r2[2]))
    m = summary['metrics']['road']; by = {r['method']:r for r in rows if r['subset']=='all'}
    assert m['count'] == regions['all']['n']
    for method,key in zip(METHODS,('no_change_rmse_s','unchanged_delay_rmse_s','rmse_s')):
        close(by[method]['rmse_s'], m[key], (label,key))
    for key,source_key in [('mae_s','mae_s'),('r2_total_delta','r2_delta'),('r2_delay_delta','r2_delay_delta'),('r2_absolute_tt','r2_absolute_tt')]:
        close(by['TT'][key],m[source_key],(label,key))
    print(label, 'eligible observations:',regions['all']['n'], 'modified:',regions['modified']['n'],
          'scenarios with modified eligible links:',n_modified_scenarios,flush=True)
    return rows, summary


def write_table(path, rows):
    lookup = {(r['test_set'],r['subset'],r['method']):r for r in rows}
    def fmt(v,d): return '--' if v is None else f'{0.0 if round(v,d)==0 else v:.{d}f}'
    lines = [r'\begin{table}[t]',r'\centering',
             r'\caption{Raw link-level travel-time prediction performance on the low- and high-budget test sets. NC: no change in total travel time; UD: unchanged congestion delay; TT: travel-time surrogate.}',
             r'\label{tab:link_prediction}',r'\footnotesize',r'\setlength{\tabcolsep}{5pt}',
             r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}',r'\hline',
             r'Test set & NC & UD & TT \\',r'\hline']
    groups = [('all','rmse_s',r'RMSE of $\Delta t$ [s]',2),
              ('all','mae_s',r'MAE of $\Delta t$ [s]',2),
              ('all','r2_total_delta',r'$R^2$ of $\Delta t$',3),
              ('all','r2_delay_delta',r'$R^2$ of $\Delta D$',3),
              ('modified','rmse_s',r'RMSE on modified links [s]',2)]
    for subset,key,title,decimals in groups:
        lines.append(r'\multicolumn{4}{@{}l}{\textit{'+title+r'}} \\')
        for name,label in [('low','Low budget'),('high','High budget')]:
            lines.append(label+' & '+' & '.join(fmt(lookup[name,subset,m][key],decimals) for m in METHODS)+r' \\')
        lines.append(r'\hline')
    lines += [r'\end{tabular*}',r'\end{table}']
    path.write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'locarno_ETH_Model')
    p.add_argument('--out',type=Path,default=None)
    a=p.parse_args()
    if a.out is None: a.out=a.root/'publication_plots'/'t1'
    v3=a.root/'gnn_training_tt_delay_expanded_v3'; ext=a.root/'gnn_training_tt_delay_trial08_seed123_test'
    ck=v3/'runs'/TAG/'best.pt'; h=sha(ck)
    if a.out.exists(): raise FileExistsError(a.out)
    low,l=evaluate(v3,'low',3173,h); high,r=evaluate(ext,'high',3107,h)
    training=read(ck.parent/'summary.json')
    assert l['hour']==r['hour'] and l['best_epoch']==r['best_epoch']==training['best_epoch']
    rows=low+high
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'t1_link_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write_table(a.out/'t1_link_prediction.tex',rows)
    (a.out/'t1_provenance.json').write_text(json.dumps(dict(checkpoint_sha256=h, low=l, high=r,
        modified_definition='any nonzero dynamic feature, restricted to eligible car links',
        prediction_policy='raw, no free-flow floor; same as original evaluator'),indent=2)+'\n')
    for label in ('low','high'):
        x={r['method']:r for r in rows if r['test_set']==label and r['subset']=='all'}
        print(label, 'RMSE reduction TT vs UD (%)', 100*(1-x['TT']['rmse_s']/x['UD']['rmse_s']))
        print(label, 'RMSE reduction TT vs NC (%)', 100*(1-x['TT']['rmse_s']/x['NC']['rmse_s']))
    print('PASS:',a.out)

if __name__=='__main__': main()
