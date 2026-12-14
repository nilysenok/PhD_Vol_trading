"""Independent checks of the published 480–482 report, no new forecasts."""
from pathlib import Path
import importlib.util
import re
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checkedflags',Path(__file__).with_name('svod_150_254.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
ROOT=old.ROOT

def audit():
 text=(ROOT/'OTCHET_krugi_480_482.md').read_text();expected_rules={f'H{n}_P{k}' for n in (480,481,482) for k in (5,22,63)}
 overview={}
 for m in re.finditer(r'^(H(?:480|481|482)_P(?:5|22|63))\s+(\d)/6\s+(\d)/6\s+([+−-])\s+([+−-])\s+([+−-])\s+([+−-])\s*$',text,re.M):overview[m[1]]=m.groups()[1:]
 assert set(overview)==expected_rules
 sections=dict(re.findall(r'^### (H(?:480|481|482)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)',text,re.M|re.S));assert set(sections)==expected_rules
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
 pop=old.read(ROOT/'POPYTKI.csv');pop=pop.loc[pop.nomer<=pop.loc[pop.krug.eq(482),'nomer'].max()]
 openings=old.read(ROOT/'OTKRYTIYA.csv');openings=openings.loc[openings.nomer<=openings.loc[openings.krug.eq(482),'nomer'].max()].sort_values('nomer')
 assert int(re.search(r'учтено\s+(\d+)\s+попыток',text)[1])==len(pop)
 counts=tuple(map(int,re.search(r'открыто\s+(\d+)\s+и\s+(\d+)\s+пар,\s+(\d+)\s+и\s+(\d+)\s+чисел',text).groups()))
 expected=tuple(int(openings.iloc[-1][col]) for col in ['nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019'])
 assert counts==expected
 joint=old.read(ROOT/'deep_482/JOINT.csv').set_index(['k','period','h'])
 oracle=joint.loc[(22,'T2019',22),'oracle'];distance=ref.loc[('T2019',22,'H152_P22'),'m17']-.310
 assert f'{oracle:.6f}'.replace('.',',') in text
 assert 'P22' in text and 'между тремя и опорой' in text
 print('PASS 9 rule flags; 81 loss/goal/delta/status rows;',p_cells,'DM/Holm cells; cumulative counters; three-rule oracle interpretation')
 print('oracle',oracle,'distance',distance,'attempts',len(pop),'openings',counts,'no new forecasts or scores')


def registered_prose():
 text=(ROOT/'OTCHET_krugi_480_482.md').read_text();tables={};base=old.read(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo'])
 for n in (480,481,482):
  scores=old.read(ROOT/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo'])
  for k in (5,22,63):
   assert scores.loc[('T2019',1,f'H{n}_P{k}'),'m17']<base.loc[('T2019',1,'H152_P22'),'m17']
   for h in (5,22):assert scores.loc[('T2019',h,f'H{n}_P{k}'),'m17']>base.loc[('T2019',h,'H152_P22'),'m17']
  tables[n]=old.read(ROOT/f'deep_{n}/SUMMARY.csv').set_index(['rule','period','h'])
 assert tables[482].loc[('H482_P22','full',22),'dq']<tables[481].loc[('H481_P22','full',22),'dq']
 assert tables[482].loc[('H482_P22','T2019',22),'new']>tables[481].loc[('H481_P22','T2019',22),'new']
 joint=old.read(ROOT/'deep_482/JOINT.csv').set_index(['k','period','h'])
 for period in ('full','T2019'):
  j=joint.loc[(22,period,22)]
  for value in (min(j[['c12','c13','c23']]),max(j[['c12','c13','c23']])):assert f'{value:.3f}'.replace('.',',').replace('-','−') in text
 assert int(j.all_win)==1550 and int(j.any_win)==2065
 assert f"{joint.loc[(22,'full',22),'oracle']:.6f}".replace('.',',') in text
 group=old.read(ROOT/'deep_482/GROUPS.csv');g=group.loc[group.rule.eq('H482_P22')&group.period.eq('T2019')&group.h.eq(22)&group.axis.eq('direction')].set_index('key');assert f"{g.loc['down','dq']:.6f}".replace('.',',') in text
 np.testing.assert_allclose(g.dq.sum(),tables[482].loc[('H482_P22','T2019',22),'dq'],rtol=1e-12,atol=1e-14)
 assert g.loc['down','new']==tables[482].loc[('H482_P22','T2019',22),'new'] and g.loc['up','dq']<0
 print('PASS registered prose:9 T2019 signs,h22 curvature/new counts,correlation bounds,1550/2065,full oracle,and saved down-direction contribution')

if __name__=='__main__':
 audit();registered_prose()
