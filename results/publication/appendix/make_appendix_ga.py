"""GA parameters and statistics from the two final, verified states."""
import argparse,json
from pathlib import Path
import numpy as np
from .appendix_common import ROOT,run,read,table,fmt
from results.publication.plot_f2 import load_archive

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--out',type=Path);p.add_argument('--run123',type=Path);p.add_argument('--run321',type=Path);p.add_argument('--extra',type=Path,help='Optional audited JSON: {label: [run1 value, run2 value]}');a=p.parse_args()
    out=a.out or a.root/'publication_plots'/'appendix';out.mkdir(parents=True,exist_ok=True)
    dirs=[a.run123 or run(a.root,123),a.run321 or run(a.root,321)];states=[read(d/'optimization_state.json') for d in dirs]
    data=[load_archive(d,None) for d in dirs]
    if not np.isclose(data[0][2],data[1][2],atol=1e-12,rtol=0):raise ValueError('Different baselines')
    # Read actual state fields; avoid guessing unspecified operator settings.
    fields=[('Seed','seed'),('Population size','population_size'),('Generations','generations'),('Elite count','elites'),('Immigrant fraction','immigrants'),('Tournament size','tournament_size'),('Crossover probability','crossover_probability'),('Mutation probability','mutation_probability'),('Operator version','operator_version')]
    rows=[(label,*[s.get(key) for s in states]) for label,key in fields if any(key in s for s in states)]
    rows.append(('Budget [km]',*[s['budget_m']/1000 for s in states]))
    # Dump state metadata only (not the huge archive/history) for inspection.
    exclude={'archive','history','population','pending','rng_state','random_state'}
    meta=[{k:v for k,v in s.items() if k not in exclude} for s in states]
    (out/'ga_state_metadata.json').write_text(json.dumps(meta,indent=2))
    if a.extra:
        for label,values in read(a.extra).items():
            if not isinstance(values,list) or len(values)!=2:raise ValueError(f'Expected two values: {label}')
            rows.append((label,*values))
    table(out,'app_ga_parameters','Genetic algorithm parameters for the two optimization runs.',['Parameter','Run 1','Run 2'],rows,wide=True)
    stats=[]
    for label,fun in [('Unique evaluated candidates',lambda d,g,b:len(d)),('MATSim-verified candidates (research audit)',lambda d,g,b:len(d)),('Completed generations',lambda d,g,b:len(g)),('Baseline fitness',lambda d,g,b:b),('Best predicted fitness',lambda d,g,b:d.predicted_fitness.max()),('Best verified fitness',lambda d,g,b:d.verified_fitness.max()),('Best verified gain [pp]',lambda d,g,b:100*(d.verified_fitness.max()-b)),('Mean intervention count',None)]:
        if fun is None:values=[np.mean([len(s['archive'][h]['interventions']) for h in d.config_hash]) for s,(d,*_) in zip(states,data)]
        else:values=[fun(d,g,b) for d,g,b,*_ in data]
        stats.append((label,*values))
    table(out,'app_ga_statistics','Statistics of the fully verified optimization archives.',['Metric','Run 1','Run 2'],stats,wide=True)
    missing=[key for label,key in fields if not all(key in s for s in states)]
    print('Fields absent from state (inspect launch script/operator defaults; do not infer):',missing)
if __name__=='__main__':main()
