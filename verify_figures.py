"""Independently check every publication count table against Supplementary Data S1."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
from xml.etree import ElementTree

import pandas as pd
from openpyxl import load_workbook
from PIL import Image
from generate_manuscript_figures import (
    ROOT, SOURCE, STAGES, METHODS, SOURCES, FAMILIES, MATURITY, EVALUATED,
    PRACTICES, REPORTING, TIMINGS, DOI_SHA256, N_REPORTS, load_data, check,
)

SOURCE_SHA256 = '378613fff313401e9cc9d10cf65cf29fb302f4e7da83d71603be92db863910d6'


def verify(out: Path):
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise AssertionError('Publication workbook fingerprint mismatch')
    wb = load_workbook(SOURCE, read_only=True, data_only=False)
    assert wb.sheetnames == ['01_Search_strategies','02_Included_reports','03_Coding_framework']
    ws = wb['02_Included_reports']; ws.reset_dimensions()
    rows = list(ws.values)
    assert len(rows)==N_REPORTS+2 and len(rows[1])==19
    assert rows[1][10]=='Algorithm family / identification status' and rows[1][11]=='Application-evidence status' and rows[1][-1]=='Model configuration'
    assert all(not (isinstance(x,str) and x.startswith('=')) for sheet in wb for row in sheet.values for x in row)
    wb.close()
    df = load_data(SOURCE); summary = check(df)
    summary.update(source_file=SOURCE.name,source_sha256=SOURCE_SHA256,doi_sha256=DOI_SHA256)
    assert json.loads((out/'summary.json').read_text(encoding='utf-8')) == summary
    stage = 'Primary functional stage'; family = 'Algorithm family'; src = 'Primary data source'; ai = 'AI category'
    def table(file,cols,expected):
        actual = pd.read_csv(out/file,keep_default_na=False)
        assert actual.columns.tolist()==cols, file
        assert not actual.duplicated().any(), file
        assert Counter(map(tuple,actual.itertuples(index=False,name=None))) == Counter(expected), file
    c = Counter(zip(df[family],df[stage]))
    table('figure_02_algorithm_stage.csv',['Algorithm_family','Primary_functional_stage','Reports'],[(f,s,c[f,s]) for f in FAMILIES for s in STAGES])
    allocation=['Report ID','DOI',stage,family]
    table('Figure_02_report_allocation.csv',allocation,list(df[allocation].itertuples(index=False,name=None)))
    c = Counter(zip(df[stage],df[ai],df[src]))
    table('figure_03_method_source_stage.csv',['Stage','AI_category','Data_source','Reports'],[(s,m,d,c[s,m,d]) for s in STAGES for m in METHODS for d in SOURCES])
    c = Counter(zip(df[stage],df['Maturity']))
    table('figure_04_integration_stage.csv',['Stage','Maturity','Reports'],[(s,m,c[s,m]) for s in STAGES for m in MATURITY])
    timing=[]
    for g,col in [('Proposed only','Intended decision timing'),('Evaluated AI use','Observed decision timing')]:
        c=Counter(df.loc[df['Maturity']==g,col]); timing.extend((g,t,c[t]) for t in TIMINGS)
    table('figure_05_decision_timing.csv',['Maturity','Timing','Reports'],timing)
    table('figure_06_practice_reporting.csv',['Practice','Reporting_status','Reports'],[(label,r,int((df[field]==r).sum())) for field,label in PRACTICES for r in REPORTING])
    stage_rows=[]
    for s in STAGES:
        part=df[df[stage]==s]; stage_rows.extend((s,label,len(part),int((part[field]=='Reported').sum())) for field,label in PRACTICES)
    table('figure_07_practice_by_stage.csv',['Stage','Practice','Denominator','Reported'],stage_rows)
    # Independent profile selection and reconstruction of all 64 plotted cells.
    groups={key:g for key,g in df.groupby([stage,src,ai]) if 'Not specified' not in key}
    keep={key:g for key,g in groups.items() if len(g)>=8}
    for s in STAGES[:-1]:
        if not any(key[0]==s for key in keep):
            choices=[key for key in groups if key[0]==s]
            if choices:
                best=max(choices,key=lambda key:(len(groups[key]),key[1],key[2])); keep[best]=groups[best]
    assert (len(keep),sum(map(len,keep.values())))==(16,267)
    table('figure_08_selected_profiles.csv',['Stage','Data_source','AI_category','Denominator','Practice','Reported'],[(s,d,m,len(part),label,int((part[field]=='Reported').sum())) for (s,d,m),part in keep.items() for field,label in PRACTICES])
    roles=Counter(df.loc[df['Maturity'].isin(['Proposed only','Evaluated AI use']),'Functional role'])
    table('table_03_functional_roles.csv',['Functional role','Reports'],list(roles.items()))
    expected_files={f'Figure_{n:02}.{ext}' for n in range(2,9) for ext in ('png','pdf','svg')} | {
        'figure_02_algorithm_stage.csv','Figure_02_report_allocation.csv','figure_03_method_source_stage.csv',
        'figure_04_integration_stage.csv','figure_05_decision_timing.csv','figure_06_practice_reporting.csv',
        'figure_07_practice_by_stage.csv','figure_08_selected_profiles.csv','table_03_functional_roles.csv','summary.json'}
    assert {f.name for f in out.iterdir()}==expected_files, 'Unexpected or missing figure files'
    for n in range(2,9):
        prefix=out/f'Figure_{n:02}'
        with Image.open(prefix.with_suffix('.png')) as img:
            img.load(); dpi=img.info.get('dpi',(0,0)); assert img.width==4260 and all(abs(x-600)<1 for x in dpi), n
        assert prefix.with_suffix('.pdf').read_bytes().startswith(b'%PDF-')
        assert ElementTree.parse(prefix.with_suffix('.svg')).getroot().tag.endswith('}svg')
    print(f'Verified: {N_REPORTS} reports, all figure tables, 480 positive RQ3 fields, 16 profiles / 267 reports; all 21 graphics present.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'figures')
    verify(parser.parse_args().output_dir)
