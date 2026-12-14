"""Independent checks of the published 477–479 report, no new forecasts."""
from pathlib import Path
import importlib.util
import re
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checkedflags',Path(__file__).with_name('svod_150_254.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
ROOT=old.ROOT

def audit():
 text=(ROOT/'OTCHET_krugi_477_479.md').read_text();expected_rules={f'H{n}_P{k}' for n in (477,478,479) for k in (5,22,63)}
 overview={}
 for m in re.finditer(r'^(H(?:477|478|479)_P(?:5|22|63))\s+(\d)/6\s+(\d)/6\s+([+−-])\s+([+−-])\s+([+−-])\s+([+−-])\s*$',text,re.M):overview[m[1]]=m.groups()[1:]
 assert set(overview)==expected_rules
 sections=dict(re.findall(r'^### (H(?:477|478|479)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)',text,re.M|re.S));assert set(sections)==expected_rules
 ref=old.read(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo'])
 base=np.array([ref.loc[(p,h,'H152_P22'),'m17'] for p in ('full','T2019') for h in (1,5,22)])
 losses=p_cells=0
 for rule,section in sections.items():
  n=int(re.search(r'H(\d+)',rule)[1]);score=old.read(ROOT/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo'])
  dm=old.read(ROOT/f'krug_{n}/DM_BENCHMARKS.csv');dm=dm.loc[dm.pravilo.eq(rule)&dm.benchmark.eq('harj')].set_index(['period','h']).sort_index()
  extended=old.read(ROOT/f'krug_{n}/ZNACH.csv').set_index(['period','h','pravilo'])
  values=[float(score.loc[(p,h,rule),'m17']) for p in ('full','T2019') for h in (1,5,22)]
  flags=old.flags(values,dm.loc[('full',),:].loc[[1,5,22]].p2.to_numpy(),dm.loc[('full',),:].loc[[1,5,22]].mean_d.to_numpy(),base)
  expected=(str(flags['beats_best']),str(flags['targets']),*('+' if flags[f'level{i}'] else '−' for i in range(4)))
  assert overview[rule]==expected,(rule,overview[rule],expected)
  rows=re.findall(r'^(2017–25|2019|03\.02)\s+(1|5|22)\s+([0-9.]+)\s+([0-9.]+)\s+([+−-][0-9.]+)\s+(да|нет)\s*$',section,re.M)
  assert len(rows)==9 and len({(r[0],r[1]) for r in rows})==9
  for period,h,goal,fact,delta,hit in rows:
   h=int(h);period={'2017–25':'full','2019':'T2019','03.02':'extended'}[period]
   target=old.GOAL[(3 if period=='T2019' else 0)+[1,5,22].index(h)];value=float(score.loc[(period,h,rule),'m17'])
   assert float(goal)==target and fact==f'{value:.6f}' and delta.replace('−','-')==f'{value-target:+.6f}'
   assert hit==('да' if value<=target else 'нет');losses+=1
  rows=re.findall(r'^\s*(1|5|22)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s*$',section,re.M)
  assert len(rows)==3
  for h,*tokens in rows:
   h=int(h);full=dm.loc[('full',h)];no22=dm.loc[('full_bez2022',h)]
   expected=[full.p2,full.p2_holm3_harj,full.p2_holm9,no22.p2,extended.loc[('extended',h,rule),'p2']]
   assert tokens==[f'{v:.4g}' for v in expected],(rule,h,tokens,expected);p_cells+=5
 pop=old.read(ROOT/'POPYTKI.csv');pop=pop.loc[pop.nomer<=pop.loc[pop.krug.eq(479),'nomer'].max()]
 openings=old.read(ROOT/'OTKRYTIYA.csv');openings=openings.loc[openings.nomer<=openings.loc[openings.krug.eq(479),'nomer'].max()].sort_values('nomer')
 assert int(re.search(r'учтено\s+(\d+)\s+попыток',text)[1])==len(pop)
 counts=tuple(map(int,re.search(r'открыто\s+(\d+)\s+и\s+(\d+)\s+пар,\s+(\d+)\s+и\s+(\d+)\s+чисел',text).groups()))
 expected=tuple(int(openings.iloc[-1][col]) for col in ['nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019'])
 assert counts==expected
 joint=old.read(ROOT/'deep_479/JOINT.csv').set_index(['k','period','h'])
 oracle=joint.loc[(22,'T2019',22),'oracle'];distance=ref.loc[('T2019',22,'H152_P22'),'m17']-.310
 assert f'{oracle:.6f}'.replace('.',',') in text
 assert 'У P22' in text and 'переключения с базой' in text
 print('PASS 9 rule flags; 81 loss/goal/delta/status rows;',p_cells,'DM/Holm cells; cumulative counters; three-rule oracle interpretation')
 print('oracle',oracle,'distance',distance,'attempts',len(pop),'openings',counts,'no new forecasts or scores')


def registered_prose():
 text=(ROOT/'OTCHET_krugi_477_479.md').read_text();ref=old.read(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo'])
 for n in (477,478,479):
  p=old.read(ROOT/f'krug_{n}/REZ.csv');test=p.loc[p.period.eq('T2019')&p.h.eq(22)]
  assert len(test)==3 and (test.m17<ref.loc[('T2019',22,'H152_P22'),'m17']).all()
  for row in p.loc[p.period.eq('full')].itertuples(index=False):assert row.m17<=old.GOAL[[1,5,22].index(row.h)]
 joint=old.read(ROOT/'deep_479/JOINT.csv').set_index(['k','period','h']);test=joint.loc[(22,'T2019',22)];full=joint.loc[(22,'full',22)]
 assert f'{min(test.c12,test.c13,test.c23):.3f}'.replace('.',',') in text
 assert f'{max(test.c12,test.c13,test.c23):.3f}'.replace('.',',') in text
 assert int(test.any_win)==2404 and int(test.all_win)==1519
 assert f'{full.oracle:.6f}'.replace('.',',') in text
 distance=ref.loc[('T2019',22,'H152_P22'),'m17']-.310;assert f'{distance:.6f}'.replace('.',',') in text
 for block in re.findall(r'```(.*?)```',text,re.S):
  for line in block.splitlines():assert len(line)<=60,(len(line),line)
 print('PASS all nine h22 T2019 improve baseline; all full goals; registered P22 oracle/correlation/counts; tables<=60')
 for n,control in ((477,474),(479,478)):
  current=old.read(ROOT/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo']);reference=old.read(ROOT/f'krug_{control}/REZ.csv').set_index(['period','h','pravilo'])
  for k in (5,22,63):assert current.loc[('T2019',22,f'H{n}_P{k}'),'m17']>reference.loc[('T2019',22,f'H{control}_P{k}'),'m17']
 print('PASS declared stock-normalization interpretation:477>474 and479>478, T2019h22 all3k; no new forecasts or cuts')

if __name__=='__main__':audit();registered_prose()
