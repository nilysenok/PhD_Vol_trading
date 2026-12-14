"""Independent arithmetic of registered 501 report; no model/panel reads."""
from pathlib import Path
import importlib.util
import re
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked501',Path(__file__).with_name('krug501.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def audit():
 rez=pd.read_csv(a.DOC/'proverka/BOUND501_REZ_INDEPENDENT.csv');papers=pd.read_csv(a.DOC/'proverka/BOUND501_PAPERS_INDEPENDENT.csv');a.check(rez,papers)
 text=(a.DOC/'krug_501/OTCHET.md').read_text();deep=(a.DOC/'deep_501/ANALIZ.md').read_text();score=rez.set_index(['period','h','pravilo']);by=papers.set_index(['period','h','pravilo','ticker']);assert (rez.m17<rez.target).all() and not rez.blocked.any()
 rows=re.findall(r'^\s*(full|2019)\s+(1|5|22)\s+(,\d{3})\s+(,\d{6})\s+(,\d{6})\s+(,\d{6})\s*$',text,re.M);assert len(rows)==6 and len({(r[0],r[1]) for r in rows})==6
 for period,h,target,*values in rows:
  period='T2019' if period=='2019' else period;h=int(h);assert target==f'{a.GOALS[period][h]:.3f}'.replace('0.',',')
  for name,token in zip(a.RULES,values):assert token==f"{score.loc[(period,h,name),'m17']:.6f}".replace('0.',',')
 assert 'Никакая планка не присвоена' in text and '1053' in text and '39488' in text and '4284' in text and '18 итогов, 306 групп' in text
 reference=pd.read_csv(a.DOC/'krug_152/REZ.csv').set_index(['period','h','pravilo']).loc[('T2019',22,'H152_P22'),'m17'];distance=reference-.310
 for value in (reference,distance):assert f'{value:.6f}'.replace('.',',') in deep
 for name in a.RULES:
  saving=reference-score.loc[('T2019',22,name),'m17'];assert f'{saving:.6f}'.replace('.',',') in deep
  paper=by.loc[('T2019',22,name,'MTLR'),'lower_bound'];assert f'{paper:.6f}'.replace('.',',') in deep
 assert round(100*distance/(reference-score.loc[('T2019',22,'LB501_ADD'),'m17']))==37
 assert 'суммировать их нельзя' in deep and 'цель задана по м17' in deep.lower()
 print('PASS 501 report:all6rows/18scores/targets,18+306counts,no assigned level,baseline gap/3savings/37percent/3paper examples; no new model evaluations',flush=True)
if __name__=='__main__':audit()
