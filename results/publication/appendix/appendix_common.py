"""Shared publication styling and small LaTeX table writer."""
from pathlib import Path
import json, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path.home()/'locarno_ETH_Model'
OUT = ROOT/'publication_plots'/'appendix'
WIDTH = 516/72.27
COL = 252/72.27
MODES = {'car':'Car','bike':'Bicycle','pt':'Public transport'}
COLORS = {'car':'#377EB8','bike':'#39965C','pt':'#EF8A32','TT':'#377EB8','ACC':'#EF8A32','FIT':'#39965C',123:'#0072B2',321:'#D55E00'}
RUNS = {123:'tt_v3_50km_seed123_parallel',321:'tt_v3_50km_seed321_fast'}
def style(usetex=False):
    plt.rcParams.update({'font.family':'serif','font.serif':['Computer Modern Roman','STIXGeneral','DejaVu Serif'] if usetex else ['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','text.usetex':usetex,'font.size':8,'axes.titlesize':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.linewidth':.6,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
def save(fig,out,name):
    out.mkdir(parents=True,exist_ok=True)
    if plt.rcParams['text.usetex']:
        import re
        from matplotlib.text import Text
        for item in fig.findobj(match=Text):
            item.set_text(re.sub(r'(?<!\\)%',r'\\%',item.get_text()).replace('²',r'$^2$').replace('–','--'))
    for ext in ('pdf','svg','png'): fig.savefig(out/f'{name}.{ext}',dpi=600,facecolor='white')
    plt.close(fig)
def read(p): return json.loads(Path(p).read_text())
def run(root,seed): return root/'GA_surrogate'/RUNS[seed]
def esc(x):
    s=str(x)
    return ''.join({'&':r'\&','%':r'\%','_':r'\_','#':r'\#','$':r'\$','{':r'\{','}':r'\}','\\':r'\textbackslash{}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}.get(c,c) for c in s)
def fmt(v):
    if v is None:return '--'
    if isinstance(v,float):return f'{v:.6g}'
    if isinstance(v,(dict,list,tuple)):return json.dumps(v,sort_keys=True)
    return str(v)
def table(out,name,caption,headers,rows,wide=False):
    out.mkdir(parents=True,exist_ok=True); rows=list(rows)
    with (out/f'{name}.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(rows)
    env='table*' if wide else 'table'; width=r'\textwidth' if wide else r'\columnwidth'
    # Wrap parameter labels; numeric columns remain compact.
    first=r'p{0.44\textwidth}' if wide else r'p{0.53\columnwidth}'
    spec='@{}'+first+'r'*(len(headers)-1)+'@{}'
    lines=[r'\begin{'+env+'}[t]',r'\centering',r'\caption{'+caption+'}',r'\label{tab:'+name+'}',r'\footnotesize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{'+spec+'}',r'\hline',' & '.join(esc(x) for x in headers)+r' \\',r'\hline']
    lines += [' & '.join(esc(fmt(x)) for x in row)+r' \\' for row in rows]
    lines += [r'\hline',r'\end{tabular}',r'\end{'+env+'}']
    (out/f'{name}.tex').write_text('\n'.join(lines)+'\n')
