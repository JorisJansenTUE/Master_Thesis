"""Read MATSim template settings and recorded production overrides."""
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
    p.add_argument('--config',type=Path,required=True,help='MATSim input template (base_config.xml)')
    p.add_argument('--baseline-config',type=Path,help='Effective baseline output configuration, if available')
    p.add_argument('--baseline-last-iteration',type=int,default=200,help='User-confirmed baseline last iteration when no effective baseline config is available')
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
    template_modules=load_modules(a.config)
    baseline_modules=load_modules(a.baseline_config) if a.baseline_config else template_modules
    regular_modules=load_modules(a.regular_config) if a.regular_config else None
    specs=[('controller','firstIteration','First iteration'),('controller','lastIteration','Last iteration'),('qsim','flowCapacityFactor','Flow capacity factor'),('qsim','storageCapacityFactor','Storage capacity factor'),('qsim','endTime','Simulation end time'),('qsim','linkDynamics','Link dynamics'),('qsim','trafficDynamics','Traffic dynamics'),('qsim','mainMode','Network-simulated modes'),('eqasim','sampleSize','Population sample fraction'),('linkstats','writeLinkStatsInterval','Link-statistics writing interval [iterations]'),('linkstats','averageLinkStatsOverIterations','Link-statistics averaging window [iterations]'),('global','randomSeed','Simulation random seed')]
    checked={('controller','lastIteration'):'last_iteration',('linkstats','writeLinkStatsInterval'):'linkstats_interval',('linkstats','averageLinkStatsOverIterations'):'linkstats_average_iterations'}
    baseline_status_path=Path(state['baseline'])/'run_status.json'
    baseline_status=read(baseline_status_path) if baseline_status_path.is_file() else {}
    rows=[]; audit=[]
    for mod,key,label in specs:
        t=get(template_modules,mod,key)
        b=get(baseline_modules,mod,key)
        r=get(regular_modules,mod,key) if regular_modules is not None else t
        field=checked.get((mod,key))
        bs='effective baseline XML' if a.baseline_config else 'input template (assumed shared)'
        rs='effective regular XML' if regular_modules is not None else 'input template (assumed shared)'
        if field:
            actual_baseline=baseline_status.get(field)
            if a.baseline_config:
                if actual_baseline is not None and (b is None or int(b)!=int(actual_baseline)):
                    print(f'WARNING: effective baseline XML differs from baseline run status: {field}: {b} vs {actual_baseline}')
            elif field=='last_iteration':
                b=a.baseline_last_iteration; bs='user-confirmed baseline setting'
                if actual_baseline is not None and int(b)!=int(actual_baseline):
                    print(f'WARNING: baseline run status records {actual_baseline}; reporting user-confirmed {b} for baseline {field}.')
            else:
                b=actual_baseline; bs='baseline run status' if b is not None else 'unverified'
                if b is not None and (t is None or int(t)!=int(b)):
                    print(f'Baseline {field}: template={t}, recorded={b}')
            recorded=expected.get(field)
            if recorded is None:
                raise ValueError(f'GA state does not record {field}')
            if regular_modules is not None and (r is None or int(r)!=int(recorded)):
                raise ValueError(f'Effective regular config differs from production GA: {field}: {r} vs {recorded}')
            r=recorded; rs='production GA expected_simulation'
            if t is None or int(t)!=int(r):
                print(f'Production override {field}: template={t}, production={r}')
        if b is None:print('Unverified baseline parameter:',mod,key)
        if r is None:print('Unverified regular-scenario parameter:',mod,key)
        if b is not None or r is not None:rows.append((label,b,r))
        audit.append(dict(parameter=label,template=t,baseline=b,baseline_source=bs,regular=r,regular_source=rs))
    caption='MATSim simulation parametrization for the baseline and regular intervention scenarios.'
    if not a.baseline_config:
        caption+=' The baseline last iteration is user-confirmed; baseline link statistics settings are taken from the recorded run status.'
    if regular_modules is None or not a.baseline_config:
        caption+=' Other settings without effective output configurations are taken from the input template.'
    table(out,'app_matsim_parameters',caption,['Parameter','Baseline','Regular scenarios'],rows,wide=True)
    modules=regular_modules if regular_modules is not None else template_modules
    route_source='regular scenario' if regular_modules is not None else 'input template'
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
    (out/'matsim_config_provenance.json').write_text(json.dumps({'template_config':str(a.config),'baseline_config':str(a.baseline_config) if a.baseline_config else None,'regular_config':str(a.regular_config) if a.regular_config else None,'baseline_run_status':str(baseline_status_path) if baseline_status else None,'ga_states':[str(path/'optimization_state.json') for path in run_paths],'baseline_status_settings':{field:baseline_status.get(field) for field in checked.values()},'expected_simulation':expected,'fitness_settings':f,'routing_xml_source':route_source,'parameter_sources':audit},indent=2))
    print('Inspect routing_xml_candidates.csv; custom Java or YAML constants may not be represented in XML.')
if __name__=='__main__':main()
