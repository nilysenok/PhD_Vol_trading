"""Independent checks of the published 372–374 report, no new forecasts."""
from pathlib import Path
import importlib.util
import re
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checkedflags',Path(__file__).with_name('svod_150_254.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
ROOT=old.ROOT

def deep_text():
 expected={372:((1,2,'HYDR','SBER'),(39,4,3,'MTSS','LSRG'),(0,0,0,13)),373:((2,5,'IRAO','SBER'),(37,4,4,'MTSS','LSRG'),(0,0,0,11)),374:((2,3,'HYDR','SBER'),(38,3,4,'OGKB','LSRG'),(0,0,1,11))}
 for n,(tc,fc,cross) in expected.items():
  groups=old.read(ROOT/f'deep_{n}/GROUPS.csv');name=f'H{n}_P22'
  table=old.read(ROOT/f'deep_{n}/SUMMARY.csv').set_index(['rule','period','h'])
  for period in ('full','T2019'):
   p=groups.loc[groups.rule.eq(name)&groups.period.eq(period)&groups.h.eq(22)]
   get=lambda axis:p.loc[p.axis.eq(axis)]
   paper=get('ticker');best=paper.loc[paper.dq.idxmin(),'key'];worst=paper.loc[paper.dq.idxmax(),'key']
   vals=(int(get('month').dq.lt(0).sum()),int(paper.dq.lt(0).sum()),best,worst)
   if period=='T2019':assert vals==tc
   else:assert (vals[0],int(get('year').dq.lt(0).sum()),*vals[1:])==fc
  t=table.loc[(name,'T2019',22)];f=table.loc[(name,'full',22)]
  assert (int(t.fixed),int(t.new),int(f.fixed),int(f.new))==cross
  assert t.dmse>0 and t.dmae>0 and f.dmse<0 and f.dmae<0
  assert f['mean']<f.mean0 and f.lrv>f.lrv0 and f.dm<f.dm0
  text=(ROOT/f'deep_{n}/ANALIZ.md').read_text()
  assert f'{abs(f.dm-f.dm0):.6f}'.replace('.',',') in text
  if n in (372,373):
   for value in (1e4*(t.rmse-t.rmse0),1e4*(t.mae-t.mae0)):assert f'{value:.6f}'.replace('.',',') in text
  else:
   for value in (1e4*(f.rmse0-f.rmse),1e4*(f.mae0-f.mae)):assert f'{value:.6f}'.replace('.',',') in text
  if n==373:
   state=groups.loc[groups.rule.eq(name)&groups.period.eq('full')&groups.h.eq(22)&groups.axis.eq('state')&groups.key.astype(str).eq('0'),'dq'].iloc[0]
   assert f'{state:.6f}'.replace('.',',') in text
  expected_short={372:((13,6),(14,5)),373:((12,4),(12,4)),374:((12,5),(12,5))}[n]
  for h,counts in zip((1,5),expected_short):
   q=groups.loc[groups.rule.eq(name)&groups.period.eq('T2019')&groups.h.eq(h)]
   assert (int(q.loc[q.axis.eq('ticker'),'dq'].lt(0).sum()),int(q.loc[q.axis.eq('month'),'dq'].lt(0).sum()))==counts
  print('PASS DEEP prose quantitative claims',n)
 joint=old.read(ROOT/'deep_374/JOINT.csv').set_index(['k','period','h']).loc[(22,'T2019',22)]
 text=(ROOT/'deep_374/ANALIZ.md').read_text();cor=[joint[c] for c in ('c12','c13','c23')]
 for value in (min(cor),max(cor)):assert f'{value:.3f}'.replace('.',',') in text
 print('PASS joint correlation range; no-flags terminology means state=0, jump/volume')

def audit():
 text=(ROOT/'OTCHET_krugi_372_374.md').read_text();expected_rules={f'H{n}_P{k}' for n in (372,373,374) for k in (5,22,63)}
 overview={}
 for m in re.finditer(r'^(H(?:372|373|374)_P(?:5|22|63))\s+(\d)/6\s+(\d)/6\s+([+−-])\s+([+−-])\s+([+−-])\s+([+−-])\s*$',text,re.M):overview[m[1]]=m.groups()[1:]
 assert set(overview)==expected_rules
 sections=dict(re.findall(r'^### (H(?:372|373|374)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)',text,re.M|re.S));assert set(sections)==expected_rules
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
 pop=old.read(ROOT/'POPYTKI.csv');pop=pop.loc[pop.krug<=374]
 openings=old.read(ROOT/'OTKRYTIYA.csv');openings=openings.loc[openings.krug<=374].sort_values('nomer')
 assert int(re.search(r'учтено\s+(\d+)\s+попыток',text)[1])==len(pop)
 counts=tuple(map(int,re.search(r'открыто\s+(\d+)\s+и\s+(\d+)\s+пар,\s+(\d+)\s+и\s+(\d+)\s+чисел',text).groups()))
 expected=tuple(int(openings.iloc[-1][col]) for col in ['nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019'])
 assert counts==expected
 joint=old.read(ROOT/'deep_374/JOINT.csv').set_index(['k','period','h'])
 oracle=joint.loc[(22,'T2019',22),'oracle'];distance=ref.loc[('T2019',22,'H152_P22'),'m17']-.310
 assert f'{oracle:.6f}'.replace('.',',') in text
 assert re.search(r'(тремя\s+P22\s+и\s+базой|трёх\s+P22\s+и\s+базы)',text)
 print('PASS 9 rule flags; 81 loss/goal/delta/status rows;',p_cells,'DM/Holm cells; cumulative counters; three-rule oracle interpretation')
 print('oracle',oracle,'distance',distance,'attempts',len(pop),'openings',counts,'no new forecasts or scores')


if __name__=='__main__':
 audit();deep_text()
