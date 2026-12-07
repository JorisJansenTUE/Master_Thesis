"""Read effective MATSim config and GA fitness settings; never use template defaults."""
import argparse, gzip, re, json
from pathlib import Path
import xml.etree.ElementTree as ET
from .appendix_common import ROOT, run, read, table

def params(node): return {x.attrib['name']:x.attrib.get('value','') for x in node.findall('param')}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--run',type=Path);p.add_argument('--config',type=Path,required=True,help='Effective output config of a production MATSim simulation');p.add_argument('--out',type=Path);p.add_argument('--routing-extra',type=Path,help='Audited CSV with columns mode,parameter,value,source for custom Java/YAML routing parameters');a=p.parse_args()
    out=a.out or a.root/'publication_plots'/'appendix';out.mkdir(parents=True,exist_ok=True)
    state=read((a.run or run(a.root,321))/'optimization_state.json');expected=state['expected_simulation'];f=state['fitness_settings']
    with (gzip.open(a.config,'rb') if a.config.suffix=='.gz' else a.config.open('rb')) as stream:root=ET.parse(stream).getroot()
    modules={x.attrib['name'].lower():x for x in root.findall('module')}
    specs=[('controller','firstIteration','First iteration'),('controller','lastIteration','Last iteration'),('qsim','flowCapacityFactor','Flow capacity factor'),('qsim','storageCapacityFactor','Storage capacity factor'),('qsim','endTime','Simulation end time'),('qsim','linkDynamics','Link dynamics'),('qsim','trafficDynamics','Traffic dynamics'),('qsim','mainMode','Network-simulated modes'),('eqasim','sampleSize','Population sample fraction'),('linkstats','writeLinkStatsInterval','Link-statistics writing interval [iterations]'),('linkstats','averageLinkStatsOverIterations','Link-statistics averaging window [iterations]'),('global','randomSeed','Simulation random seed')]
    def get(mod,key):
        mod='controler' if mod=='controller' and 'controller' not in modules else mod
        return params(modules[mod]).get(key) if mod in modules else None
    rows=[]
    for mod,key,label in specs:
        val=get(mod,key)
        if val is None:print('Missing:',mod,key)
        else:rows.append((label,val))
    for mod,key,field in [('controller','lastIteration','last_iteration'),('linkstats','writeLinkStatsInterval','linkstats_interval'),('linkstats','averageLinkStatsOverIterations','linkstats_average_iterations')]:
        val=get(mod,key)
        if expected.get(field) is not None and (val is None or int(val)!=int(expected[field])):raise ValueError(f'Config differs from production GA: {field}: {val} vs {expected[field]}')
    table(out,'app_matsim_parameters','MATSim simulation parametrization.', ['Parameter','Value'],rows,wide=True)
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
    if selected:table(out,'app_matsim_routing_xml','Explicit route-choice coefficients recovered from the effective MATSim XML (verify against custom Java router).',['Parameter','Value'],list(dict.fromkeys(selected)),wide=True)
    if a.routing_extra:
        with a.routing_extra.open(newline='') as stream: extra=list(csv.DictReader(stream))
        if not extra or any(not all(x.get(k) for k in ('mode','parameter','value','source')) for x in extra):raise ValueError('Expected audited mode,parameter,value,source CSV')
        table(out,'app_matsim_car_bike_routing','Car and bicycle route-choice parameters.',['Mode / parameter','Value'],[(x['mode']+' / '+x['parameter'],x['value']) for x in extra],wide=True)
        (out/'routing_manual_provenance.json').write_text(json.dumps(extra,indent=2))
    (out/'matsim_config_provenance.json').write_text(json.dumps({'config':str(a.config),'expected_simulation':expected,'fitness_settings':f},indent=2))
    print('Inspect routing_xml_candidates.csv; custom Java or YAML constants may not be represented in XML.')
if __name__=='__main__':main()
