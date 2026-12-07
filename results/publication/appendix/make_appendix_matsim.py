"""Read separate baseline and regular MATSim settings; never assume template defaults."""
import argparse, gzip, re, json
from pathlib import Path
import xml.etree.ElementTree as ET
from .appendix_common import ROOT, run, read, table

def params(node): return {x.attrib['name']:x.attrib.get('value','') for x in node.findall('param')}
def load_modules(path):
    with (gzip.open(path, 'rb') if path.suffix == '.gz' else path.open('rb')) as stream:
        root = ET.parse(stream).getroot()
    return {x.attrib['name'].lower(): x for x in root.findall('module')}


def get(modules, mod, key):
    mod = 'controler' if mod == 'controller' and 'controller' not in modules else mod
    return params(modules[mod]).get(key) if mod in modules else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--run',type=Path,help='Override GA run directory (otherwise compare both production runs)')
    p.add_argument('--config','--baseline-config',dest='config',type=Path,required=True,help='Effective baseline MATSim output configuration')
    p.add_argument('--regular-config',type=Path,help='Effective regular intervention-scenario MATSim output configuration, if retained')
    p.add_argument('--out',type=Path)
    p.add_argument('--routing-extra',type=Path,help='Audited CSV with columns mode,parameter,value,source for custom Java/YAML routing parameters')
    a=p.parse_args()
    out=a.out or a.root/'publication_plots'/'appendix';out.mkdir(parents=True,exist_ok=True)
    run_paths=[a.run] if a.run else [run(a.root,123),run(a.root,321)]
    states=[read(path/'optimization_state.json') for path in run_paths]
    state=states[0];expected=state['expected_simulation'];f=state['fitness_settings']
    for other in states[1:]:
        for field in ('expected_simulation','fitness_settings','baseline'):
            if other[field]!=state[field]:raise ValueError(f'GA runs differ in {field}; inspect separately with --run')
    if int(expected["last_iteration"]) != 100:
        raise ValueError(f'Expected 100 regular scenario iterations, found {expected["last_iteration"]}')
    baseline_modules=load_modules(a.config)
    if int(get(baseline_modules, "controller", "lastIteration")) != 200:
        raise ValueError("Expected the baseline configuration to specify lastIteration=200")
    regular_modules=load_modules(a.regular_config) if a.regular_config else None
    specs=[('controller','firstIteration','First iteration'),('controller','lastIteration','Last iteration'),('qsim','flowCapacityFactor','Flow capacity factor'),('qsim','storageCapacityFactor','Storage capacity factor'),('qsim','endTime','Simulation end time'),('qsim','linkDynamics','Link dynamics'),('qsim','trafficDynamics','Traffic dynamics'),('qsim','mainMode','Network-simulated modes'),('eqasim','sampleSize','Population sample fraction'),('linkstats','writeLinkStatsInterval','Link-statistics writing interval [iterations]'),('linkstats','averageLinkStatsOverIterations','Link-statistics averaging window [iterations]'),('global','randomSeed','Simulation random seed')]
    checked={('controller','lastIteration'):'last_iteration',('linkstats','writeLinkStatsInterval'):'linkstats_interval',('linkstats','averageLinkStatsOverIterations'):'linkstats_average_iterations'}
    baseline_status_path=Path(state['baseline'])/'run_status.json'
    baseline_status=read(baseline_status_path) if baseline_status_path.is_file() else {}
    rows=[]
    for mod,key,label in specs:
        b=get(baseline_modules,mod,key)
        r=get(regular_modules,mod,key) if regular_modules is not None else (100 if (mod,key)==("controller","lastIteration") else b)
        field=checked.get((mod,key))
        if field:
            actual_baseline=baseline_status.get(field)
            if field != 'last_iteration' and actual_baseline is not None and (b is None or int(b)!=int(actual_baseline)):
                raise ValueError(f'Baseline config differs from baseline run status: {field}: {b} vs {actual_baseline}')
            recorded=expected.get(field)
            if recorded is not None:
                if r is None or int(r)!=int(recorded):
                    raise ValueError(f'Regular config differs from production GA: {field}: {r} vs {recorded}')
        if b is None:print('Missing baseline parameter:',mod,key)
        if r is None:print('Unverified regular-scenario parameter:',mod,key)
        if b is not None or r is not None:rows.append((label,b,r))
    caption='MATSim simulation parametrization for the baseline and regular intervention scenarios.'
    if regular_modules is None:
        caption+=' The baseline and regular scenarios differ only in the last iteration (200 and 100, respectively); shared settings are taken from the baseline configuration.'
    table(out,'app_matsim_parameters',caption,['Parameter','Baseline','Regular scenarios'],rows,wide=True)
    # Use the actual regular configuration for route-choice extraction when available.
    modules=regular_modules if regular_modules is not None else baseline_modules
    route_source='regular scenario' if regular_modules is not None else 'baseline'
    # Export candidate car/bike router settings with XML context, including nested parameter sets.
    route=[]
    def visit(node,path,mode=''):
        par=params(node); mode=par.get('mode',mode); label='/'.join(path)
        context=(label+' '+mode).lower()
        for k,v in par.items():
            if k=='mode':continue
            hit=re.search(r'bike|bicycle|car|cyclestreet|destination|motorway|trunk|primary|secondary|disutility|sigmanoise|routingdistance|routingrandomness',k,re.I)
            if ('rout' in context or 'disutil' in context or 'eqasim' in context) and (hit or (re.search(r'\b(car|bike|bicycle)\b',context) and 'rout' in context)):
                route.append((label,mode,k,v))
        for child in node.findall('parameterset'):visit(child,path+[child.attrib.get('type','parameterset')],mode)
    for name,node in modules.items():visit(node,[name])
    import csv
    with (out/'routing_xml_candidates.csv').open('w',newline='') as stream:
        w=csv.writer(stream);w.writerow(['module_path','mode','key','value']);w.writerows(route)
    # Keep simulation route-choice params distinct from accessibility routing.
    acc=[('Car parking penalty [s]','car_parking_penalty_s'),('Bicycle speed [m/s]','bike_speed_m_s'),('Origin snap limit [m]','origin_snap_m'),('Job snap limit [m]','job_snap_m'),('Evaluation hour','hour_start'),('Link travel-time statistic','linkstats_statistic')]
    table(out,'app_accessibility_routing','Accessibility-routing settings recorded by the optimization.', ['Parameter','Value'],[(label,f[key]) for label,key in acc if key in f],wide=True)
    # XML fields whose names explicitly identify disutility/routing coefficients.
    selected=[(f'{mode+": " if mode else ""}{key}',value) for path,mode,key,value in route if re.search(r'disutility|sigmanoise|routingdistance|routingrandomness|cyclestreet|destination|motorway|trunk|primary|secondary',key,re.I)]
    if selected:table(out,'app_matsim_routing_xml',f'Explicit route-choice coefficients recovered from the {route_source} MATSim XML (verify against custom Java router).',['Parameter','Value'],list(dict.fromkeys(selected)),wide=True)
    if a.routing_extra:
        with a.routing_extra.open(newline='') as stream: extra=list(csv.DictReader(stream))
        if not extra or any(not all(x.get(k) for k in ('mode','parameter','value','source')) for x in extra):raise ValueError('Expected audited mode,parameter,value,source CSV')
        table(out,'app_matsim_car_bike_routing','Car and bicycle route-choice parameters.',['Mode / parameter','Value'],[(x['mode']+' / '+x['parameter'],x['value']) for x in extra],wide=True)
        (out/'routing_manual_provenance.json').write_text(json.dumps(extra,indent=2))
    (out/'matsim_config_provenance.json').write_text(json.dumps({'baseline_config':str(a.config),'regular_config':str(a.regular_config) if a.regular_config else None,'baseline_run_status':str(baseline_status_path) if baseline_status else None,'ga_states':[str(path/'optimization_state.json') for path in run_paths],'expected_simulation':expected,'fitness_settings':f,'routing_xml_source':route_source,'assumption': 'Baseline and regular scenarios share all listed settings except lastIteration' if regular_modules is None else None},indent=2))
    print('Inspect routing_xml_candidates.csv; custom Java or YAML constants may not be represented in XML.')
if __name__=='__main__':main()
