"""Generate publication Figures 2-8 directly from Supplementary Data S1.

The report-level workbook is the sole source of classifications. Figure 1
(PRISMA) is managed in the manuscript.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "Supplementary_Data_S1.xlsx"
WIDTH = 7.10
N_REPORTS = 419
STAGES = ('Prescreening','Screening','Diagnosis','Prognosis','Monitoring/intervention','Not specified')
METHODS = ('Machine Learning','Deep Learning','Hybrid','Not specified')
SOURCES = ('Neuroimaging','Structured clinical/questionnaire data','Behavioral images/video/gaze/movement','Physiological signals','Multiple source categories','Biological/omics','Text/language','Not specified','Audio/voice','Other biomedical/digital data')
PRACTICES = (('External validation','External validation'),('Multisource integration','Multisource integration'),('Explainability','Explainability (broad)'),('Cross-site or cross-dataset evaluation','Cross-site / cross-dataset evaluation'))
REPORTING = ('Reported','Not reported in assessed sources','Not ascertainable')
TIMINGS = ('Pre-decision','In-decision','Post-decision')
MATURITY = ('Research only','Proposed only','Evaluated AI use','Not ascertainable')
EVALUATED = {'Evaluated at point of use','Evaluated AI-supported intervention','Evaluated care-delivery platform'}
# Publication palette.
MATURITY_COLORS = ('#b8c0c8','#0072b2','#d55e00','#e69f00')
TIMING_COLORS = ('#0072b2','#e69f00','#009e73')
REPORTING_COLORS = ('#2a7f7b','#c9ced3','#c79a3b')
FAMILIES = ('Convolutional neural networks','Support vector machines / regression','Random forests','Transformers','Boosted-tree methods','Decision trees / rules','Logistic regression','Graph neural networks','MLP / feedforward neural networks','Clustering','Other specified computational methods','Other linear / regression models','Recurrent neural networks','k-nearest neighbors','Autoencoders','Discriminant analysis','Naive Bayes','Other specified neural architectures','Multiple models: no unique principal family','Neural networks: subtype unresolved','Principal family not resolved')
FAMILY_LABELS = ('CNN','SVM / SVR','Random forest','Transformer','Boosted trees','Decision trees / rules','Logistic regression','GNN','MLP / feedforward NN','Clustering','Other computational methods','Other linear / regression','Recurrent neural networks','k-nearest neighbors','Autoencoders','Discriminant analysis','Naive Bayes','Other neural architectures','Multiple models; no unique family','Neural network; subtype unresolved','Principal family not resolved')
SHORT_SRC = {'Structured clinical/questionnaire data':'Clinical/questionnaire','Behavioral images/video/gaze/movement':'Behavioral measures','Multiple source categories':'Multiple sources','Other biomedical/digital data':'Other biomedical/digital'}
SHORT_AI = dict(zip(METHODS,('ML','DL','H','NS')))
SHORT_STAGE = {'Monitoring/intervention':'Monitoring/int.'}
PRACTICE_HEADERS = ('External\nvalidation','Multisource\nintegration','Explainability\n(broad)','Cross-site /\ncross-dataset')
DOI_SHA256 = 'd0f6637fef940abfc9a43be61cbac8ec5b2d82493ebf1348d35323d4d9160ad7'
# Manuscript integrity checks; never used to generate labels.
MANUSCRIPT_STAGES = (9,109,212,22,38,29)
MANUSCRIPT_AI = (213,161,26,19)
MANUSCRIPT_SOURCE = (100,87,66,46,42,33,15,14,9,7)
MANUSCRIPT_FAMILY = (63,34,29,23,20,19,15,14,12,9,6,7,6,4,3,2,2,2,83,21,45)
MANUSCRIPT_MATURITY = (304,98,17,0)
MANUSCRIPT_REPORTING = ((41,371,7),(107,301,11),(248,170,1),(84,329,6))
MANUSCRIPT_TIMING = ((55,30,13),(3,1,13))


def load_data(path):
    df = pd.read_excel(path,sheet_name='02_Included_reports',header=1)
    df = df.loc[df['Report ID'].astype(str).str.fullmatch(r'S\d{3}')].copy()
    if df['Report ID'].tolist() != [f'S{i:03d}' for i in range(1,N_REPORTS+1)]:
        raise ValueError(f'Expected exactly S001-S{N_REPORTS:03d} in order.')
    doi = df['DOI'].astype(str).str.strip().str.lower().str.replace(r'^https?://(dx\.)?doi\.org/','',regex=True)
    if doi.duplicated().any() or hashlib.sha256(('\n'.join(doi)+'\n').encode()).hexdigest()!=DOI_SHA256:
        raise ValueError('DOI inventory mismatch.')
    df['Algorithm family'] = df['Algorithm family / identification status']
    df['Maturity'] = df['Application-evidence status'].map(lambda s: 'Evaluated AI use' if s in EVALUATED else s)
    # One decision-timing field: intended timing for proposed use, observed timing for evaluated use.
    df['Intended decision timing'] = df['Decision timing'].where(df['Maturity'].eq('Proposed only'))
    df['Observed decision timing'] = df['Decision timing'].where(df['Maturity'].eq('Evaluated AI use'))
    for field, allowed in [('Primary functional stage',STAGES),('AI category',METHODS),('Primary data source',SOURCES),('Algorithm family',FAMILIES),('Maturity',MATURITY),*[(f,REPORTING) for f,_ in PRACTICES]]:
        if df[field].isna().any() or not set(df[field]).issubset(allowed):
            raise ValueError(f'Unexpected or missing labels in {field}: {set(df[field])-set(allowed)}')
    return df


def counts(df, field, order):
    return tuple(int(df[field].eq(k).sum()) for k in order)


def profiles(df):
    cols=['Primary functional stage','Primary data source','AI category']
    z=df.loc[~df[cols].eq('Not specified').any(axis=1)]
    sizes=z.groupby(cols).size().to_dict()
    kept={k:n for k,n in sizes.items() if n>=8}
    for s in STAGES[:-1]:
        if not any(k[0]==s for k in kept):
            candidates=[(k,n) for k,n in sizes.items() if k[0]==s]
            if candidates:
                k,n=max(candidates,key=lambda p:(p[1],p[0][1],p[0][2])); kept[k]=n
    return sorted(kept.items(),key=lambda p:(STAGES.index(p[0][0]),-p[1],p[0][1],p[0][2]))


def timing_matrix(df):
    a=[]
    for group,col in [('Proposed only','Intended decision timing'),('Evaluated AI use','Observed decision timing')]:
        sub=df[df['Maturity'].eq(group)]
        v=counts(sub,col,TIMINGS)
        if sum(v)!=len(sub): raise ValueError(f'Unclassified decision timing for {group}')
        a.append(v)
    return np.array(a,dtype=int)


def check(df):
    p=profiles(df)
    d={'N':len(df),'stage_counts':dict(zip(STAGES,counts(df,'Primary functional stage',STAGES))),
       'method_counts':dict(zip(METHODS,counts(df,'AI category',METHODS))),
       'source_counts':dict(zip(SOURCES,counts(df,'Primary data source',SOURCES))),
       'family_counts':dict(zip(FAMILIES,counts(df,'Algorithm family',FAMILIES))),
       'integration_counts':dict(zip(MATURITY,counts(df,'Maturity',MATURITY))),
       'practice_reporting':{lbl:dict(zip(REPORTING,counts(df,f,REPORTING))) for f,lbl in PRACTICES},
       'practices_reported':{lbl:int(df[f].eq('Reported').sum()) for f,lbl in PRACTICES},
       'selected_profiles':{'n_profiles':len(p),'reports':int(sum(n for _,n in p))},
       'timing_counts':timing_matrix(df).tolist()}
    tests=[('stages',tuple(d['stage_counts'].values()),MANUSCRIPT_STAGES),('AI categories',tuple(d['method_counts'].values()),MANUSCRIPT_AI),('sources',tuple(d['source_counts'].values()),MANUSCRIPT_SOURCE),('families',tuple(d['family_counts'].values()),MANUSCRIPT_FAMILY),('evidence status',tuple(d['integration_counts'].values()),MANUSCRIPT_MATURITY),('RQ3',tuple(tuple(v.values()) for v in d['practice_reporting'].values()),MANUSCRIPT_REPORTING),('timing',tuple(map(tuple,d['timing_counts'])),MANUSCRIPT_TIMING),('profiles',(len(p),sum(n for _,n in p)),(16,267))]
    for name,got,expected in tests:
        if got!=expected: raise ValueError(f'{name}: {got} != manuscript {expected}. Use the publication workbook.')
    return d


def style():
    try: font_manager.findfont('Liberation Serif',fallback_to_default=False)
    except ValueError as exc: raise RuntimeError('Install Liberation Serif on the system; the repository font must not be silently substituted.') from exc
    plt.rcParams.update({'font.family':'Liberation Serif','font.size':9.0,'axes.labelsize':9.5,'xtick.labelsize':8.8,'ytick.labelsize':8.8,'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white','axes.unicode_minus':False})


def save(fig,out,n):
    for ext in ('png','pdf','svg'):
        fig.savefig(out/f'Figure_{n:02d}.{ext}',dpi=600 if ext=='png' else None,facecolor='white')
    plt.close(fig)


def bare(ax):
    ax.tick_params(length=0,pad=3)
    for sp in ax.spines.values(): sp.set_visible(False)


def ink(rgba):
    # WCAG relative luminance, choose dark/white for annotated cells.
    rgb=np.asarray(rgba[:3]); v=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    return '#20252b' if float(v@np.array([.2126,.7152,.0722]))>.35 else 'white'


def heat(ax,m,cmap,norm,labels=None,fontsize=8.8,mask_zero=False):
    cmap=plt.get_cmap(cmap).copy(); cmap.set_bad('#f3f5f6')
    data=np.ma.masked_where(m==0,m) if mask_zero else m
    im=ax.imshow(data,cmap=cmap,norm=norm,aspect='auto',interpolation='none')
    for i,j in np.ndindex(m.shape):
        t=labels[i,j] if labels is not None else str(int(m[i,j]))
        c='#666c70' if mask_zero and m[i,j]==0 else ink(cmap(norm(m[i,j])))
        ax.text(j,i,t,ha='center',va='center',fontsize=fontsize,color=c)
    ax.set_xticks(np.arange(-.5,m.shape[1],1),minor=True); ax.set_yticks(np.arange(-.5,m.shape[0],1),minor=True)
    ax.grid(which='minor',color='white',linewidth=.45); ax.tick_params(which='minor',length=0)
    bare(ax);return im


def colorbar(fig,im,rect,label,percent=False):
    cax=fig.add_axes(rect); cb=fig.colorbar(im,cax=cax,orientation='horizontal')
    cb.outline.set_linewidth(.4);cb.ax.tick_params(labelsize=8.5,length=2,pad=1)
    if percent: cb.set_ticks([0,.25,.5,.75,1],labels=['0%','25%','50%','75%','100%'])
    cb.set_label(label,labelpad=2,fontsize=8.8)


def draw_figure2(df,out):
    t=pd.crosstab(df['Algorithm family'],df['Primary functional stage']).reindex(index=FAMILIES,columns=STAGES,fill_value=0)
    assert t.values.sum()==N_REPORTS
    long=t.rename_axis(index='Algorithm_family',columns='Primary_functional_stage').stack().rename('Reports').reset_index()
    long.to_csv(out/'figure_02_algorithm_stage.csv',index=False)
    df[['Report ID','DOI','Primary functional stage','Algorithm family']].to_csv(out/'Figure_02_report_allocation.csv',index=False)
    # Identified families ordered by descending count; identification states last.
    order=sorted(range(18),key=lambda i:(-int(t.iloc[i].sum()),i))+list(range(18,21))
    t=t.iloc[order];labels=[FAMILY_LABELS[i] for i in order];m=t.to_numpy()
    fig=plt.figure(figsize=(WIDTH,4.75));ax=fig.add_axes([.355,.14,.575,.775])
    vmax=max(10,10*int(np.ceil(m.max()/10)));im=heat(ax,m,'viridis',Normalize(0,vmax),fontsize=8.5,mask_zero=True)
    ax.set_yticks(range(21),labels,fontsize=8.5)
    ax.set_xticks(range(6),['Pre-\nscreening','Screening','Diagnosis','Prognosis','Monitoring/\nintervention','Not\nspecified'],fontsize=8.5);ax.xaxis.tick_top()
    ax.axhline(17.5,color='#8795a2',linewidth=.8)
    tx=fig.add_axes([.943,.14,.047,.775]);tx.set_ylim(20.5,-.5);tx.axis('off');tx.text(.5,1.015,'Total',transform=tx.transAxes,ha='center',va='bottom',weight='bold',fontsize=8.7)
    for i,n in enumerate(m.sum(axis=1)):tx.text(.5,i,str(n),ha='center',va='center',weight='bold',fontsize=8.5)
    colorbar(fig,im,[.47,.076,.37,.018],'Reports (count)');save(fig,out,2)


def draw_figure3(df,out):
    c=Counter(zip(df['Primary functional stage'],df['AI category'],df['Primary data source']))
    rows=[(s,a,src,c[s,a,src]) for s in STAGES for a in METHODS for src in SOURCES]
    pd.DataFrame(rows,columns=['Stage','AI_category','Data_source','Reports']).to_csv(out/'figure_03_method_source_stage.csv',index=False)
    assert sum(r[-1] for r in rows)==N_REPORTS
    ms=[np.array([[c[s,a,src] for a in METHODS] for src in SOURCES]) for s in STAGES]
    vmax=max(10,10*int(np.ceil(max(m.max() for m in ms)/10)))
    fig=plt.figure(figsize=(WIDTH,4.95))
    for i,(s,m) in enumerate(zip(STAGES,ms)):
        row,col=divmod(i,3); ax=fig.add_axes([.295+col*.232,.55-row*.415,.217,.34])
        im=heat(ax,m,'YlGnBu',Normalize(0,vmax),fontsize=8.5)
        ax.set_xticks(range(4),[SHORT_AI[a] for a in METHODS],fontsize=8.7);ax.xaxis.tick_top()
        ax.set_title(f'({chr(97+i)}) {SHORT_STAGE.get(s,s)} (n={m.sum()})',fontsize=9.5,weight='bold',pad=19)
        ax.set_yticks(range(len(SOURCES)),[SHORT_SRC.get(src,src) for src in SOURCES] if col==0 else [],fontsize=8.7)
    colorbar(fig,im,[.37,.067,.40,.019],'Reports (count)');save(fig,out,3)


def bars_table(out,n,labels,m,colors,headers,xlabel,height,left=.27,barwidth=.34):
    den=m.sum(axis=1);assert np.all(den>0)
    shares=m/den[:,None]*100
    fig=plt.figure(figsize=(WIDTH,height));bottom=.21 if n==5 else .20;top=.79 if n==5 else .82
    ax=fig.add_axes([left,bottom,barwidth,top-bottom]);y=np.arange(len(labels));offset=np.zeros(len(labels))
    for j,c in enumerate(colors):
        ax.barh(y,shares[:,j],left=offset,color=c,edgecolor='white',linewidth=.45,height=.55)
        offset+=shares[:,j]
    ax.set_ylim(len(labels)-.5,-.5);ax.set_yticks(y,labels,fontsize=9.0);ax.set_xlim(0,100)
    ax.set_xticks([0,25,50,75,100],['0%','25%','50%','75%','100%']);ax.set_xlabel(xlabel,labelpad=4)
    ax.grid(axis='x',color='#e4e8ed',linewidth=.45);ax.set_axisbelow(True);bare(ax)
    tab_left=left+barwidth+.025;tab=fig.add_axes([tab_left,bottom,.988-tab_left,top-bottom]);tab.set_xlim(-.5,m.shape[1]-.5);tab.set_ylim(len(labels)-.5,-.5);tab.axis('off')
    for j,(name,c) in enumerate(zip(headers,colors)):
        tab.text(j,1.065,name,transform=tab.get_xaxis_transform(),ha='center',va='bottom',weight='bold',fontsize=8.7,linespacing=1.05)
        tab.plot([j-.37,j+.37],[1.027,1.027],transform=tab.get_xaxis_transform(),color=c,lw=1.25,clip_on=False)
        for i in range(len(labels)):
            tab.text(j,i,f'{m[i,j]} ({shares[i,j]:.1f}%)',ha='center',va='center',fontsize=8.7,color='#656b70' if m[i,j]==0 else '#20252b')
    for i in range(1,len(labels)):tab.axhline(i-.5,color='#e5e7eb',lw=.4)
    save(fig,out,n)


def draw_figure4(df,out):
    m=pd.crosstab(df['Primary functional stage'],df['Maturity']).reindex(index=STAGES,columns=MATURITY,fill_value=0).to_numpy()
    assert m.sum()==N_REPORTS
    pd.DataFrame([(s,a,int(m[i,j])) for i,s in enumerate(STAGES) for j,a in enumerate(MATURITY)],columns=['Stage','Maturity','Reports']).to_csv(out/'figure_04_integration_stage.csv',index=False)
    labels=[f'{s.replace("/","/"+chr(10))} (n={m[i].sum()})' for i,s in enumerate(STAGES)]
    bars_table(out,4,labels,m,MATURITY_COLORS,['Research\nonly','Proposed\nonly','Evaluated\nAI use','Not\nascertainable'],'Within-stage proportion (%)',3.0,left=.265,barwidth=.31)


def draw_figure5(df,out):
    m=timing_matrix(df);groups=('Proposed only','Evaluated AI use')
    pd.DataFrame([(g,t,int(m[i,j])) for i,g in enumerate(groups) for j,t in enumerate(TIMINGS)],columns=['Maturity','Timing','Reports']).to_csv(out/'figure_05_decision_timing.csv',index=False)
    bars_table(out,5,[f'{g} (n={m[i].sum()})' for i,g in enumerate(groups)],m,TIMING_COLORS,['Pre-\ndecision','In-\ndecision','Post-\ndecision'],'Within-group proportion (%)',1.85,left=.255,barwidth=.35)


def draw_figure6(df,out):
    m=np.array([counts(df,f,REPORTING) for f,_ in PRACTICES]);assert (m.sum(1)==N_REPORTS).all()
    pd.DataFrame([(l,s,int(m[i,j])) for i,(_,l) in enumerate(PRACTICES) for j,s in enumerate(REPORTING)],columns=['Practice','Reporting_status','Reports']).to_csv(out/'figure_06_practice_reporting.csv',index=False)
    labels=['External validation','Multisource integration','Explainability (broad)','Cross-site / cross-dataset\nevaluation']
    bars_table(out,6,labels,m,REPORTING_COLORS,['Reported','Not reported\nin assessed\nsources','Not\nascertainable'],f'Share of reports (N={N_REPORTS})',2.65,left=.285,barwidth=.335)


def draw_figure7(df,out):
    den=np.array(counts(df,'Primary functional stage',STAGES));m=np.array([[df.loc[df['Primary functional stage'].eq(s),f].eq('Reported').sum() for f,_ in PRACTICES] for s in STAGES],dtype=int)
    assert tuple(m.sum(axis=0))==tuple(int(df[f].eq('Reported').sum()) for f,_ in PRACTICES)
    pd.DataFrame([(s,l,int(den[i]),int(m[i,j])) for i,s in enumerate(STAGES) for j,(_,l) in enumerate(PRACTICES)],columns=['Stage','Practice','Denominator','Reported']).to_csv(out/'figure_07_practice_by_stage.csv',index=False)
    labels=np.array([[f'{n}/{d}' for n in row] for row,d in zip(m,den)])
    fig=plt.figure(figsize=(WIDTH,2.8));ax=fig.add_axes([.29,.26,.69,.58]);im=heat(ax,m/den[:,None],'Blues',Normalize(0,1),labels,fontsize=9.5)
    ax.set_xticks(range(4),PRACTICE_HEADERS,fontsize=9.0);ax.xaxis.tick_top()
    ax.set_yticks(range(6),[f'{SHORT_STAGE.get(s,s)} (n={d})' for s,d in zip(STAGES,den)],fontsize=9.4)
    colorbar(fig,im,[.37,.115,.45,.028],'Reports documenting the practice (%)',True);save(fig,out,7)


def draw_figure8(df,out):
    ps=profiles(df);rows=[];m=[];den=[]
    for (s,src,a),n in ps:
        sub=df[df['Primary functional stage'].eq(s)&df['Primary data source'].eq(src)&df['AI category'].eq(a)]
        r=[int(sub[f].eq('Reported').sum()) for f,_ in PRACTICES];m.append(r);den.append(n)
        rows.extend([(s,src,a,n,l,k) for (_,l),k in zip(PRACTICES,r)])
    pd.DataFrame(rows,columns=['Stage','Data_source','AI_category','Denominator','Practice','Reported']).to_csv(out/'figure_08_selected_profiles.csv',index=False)
    m=np.array(m);den=np.array(den);labels=np.array([[f'{n}/{d}' for n in row] for row,d in zip(m,den)])
    h=max(4.35,len(ps)*.215+.9);fig=plt.figure(figsize=(WIDTH,h));bottom=.15;top=.88
    ax=fig.add_axes([.495,bottom,.485,top-bottom]);im=heat(ax,m/den[:,None],'Blues',Normalize(0,1),labels,fontsize=8.9)
    ax.set_xticks(range(4),PRACTICE_HEADERS,fontsize=8.8);ax.xaxis.tick_top();ax.set_yticks([])
    left=fig.add_axes([.018,bottom,.468,top-bottom]);left.set_xlim(0,1);left.set_ylim(len(ps)-.5,-.5);left.axis('off')
    left.text(0,1.018,'Functional stage',transform=left.transAxes,ha='left',va='bottom',weight='bold',fontsize=9)
    left.text(.40,1.018,'Data source - AI category',transform=left.transAxes,ha='left',va='bottom',weight='bold',fontsize=9)
    prev=None
    for i,((s,src,a),d) in enumerate(ps):
        if s!=prev:
            if i:left.axhline(i-.5,color='#a0adb8',lw=.65);ax.axhline(i-.5,color='#a0adb8',lw=.65)
            left.text(0,i,SHORT_STAGE.get(s,s),ha='left',va='center',weight='bold',fontsize=8.9);prev=s
        left.text(.40,i,f'{SHORT_SRC.get(src,src)} - {SHORT_AI[a]}',ha='left',va='center',fontsize=8.9)
    colorbar(fig,im,[.40,.077,.42,.02],'Reports documenting the practice (%)',True);save(fig,out,8)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=SOURCE,help='Publication workbook (default: Supplementary_Data_S1.xlsx).')
    p.add_argument('--output-dir',type=Path,default=ROOT/'figures')
    p.add_argument('--figures',nargs='+',type=int,choices=range(2,9),default=list(range(2,9)))
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args(argv);df=load_data(a.input);summary=check(df)
    summary['source_file']=a.input.name;summary['source_sha256']=hashlib.sha256(a.input.read_bytes()).hexdigest();summary['doi_sha256']=DOI_SHA256
    print(json.dumps(summary,indent=2));
    if a.check_only:return
    style();a.output_dir.mkdir(parents=True,exist_ok=True)
    draws={2:draw_figure2,3:draw_figure3,4:draw_figure4,5:draw_figure5,6:draw_figure6,7:draw_figure7,8:draw_figure8}
    for n in a.figures:draws[n](df,a.output_dir)
    subset=df[df['Maturity'].isin(['Proposed only','Evaluated AI use'])]
    subset.groupby('Functional role').size().sort_values(ascending=False).rename('Reports').to_csv(a.output_dir/'table_03_functional_roles.csv')
    (a.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('Figures 2-8 and counts generated from the publication workbook.')

if __name__=='__main__':main()
