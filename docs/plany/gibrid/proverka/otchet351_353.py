"""Independent checks of the published 351–353 report, no new forecasts."""
from pathlib import Path
import importlib.util
import re
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checkedflags',Path(__file__).with_name('svod_150_254.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
ROOT=old.ROOT

def deep_text():
 expected={351:((5,3,'PHOR','IRAO'),(47,5,3,'LSRG','MTLR'),(0,0,22,32)),352:((4,6,'MTLR','IRAO'),(48,4,7,'LKOH','TATN'),(0,1,36,28)),353:((6,4,'PHOR','IRAO'),(40,2,2,'PHOR','MTLR'),(0,8,25,77))}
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
  if n==351:
   assert t.dmse>0 and t.dmae>0 and f.dmse>0 and f.dmae>0 and f['mean']<f.mean0 and f.lrv>f.lrv0
   h1=table.loc[(name,'T2019',1)];assert h1.dq<0 and h1.dmse<0 and h1.dmae<0
  if n==352:
   assert t.dmse<0 and t.dmae>0 and f.dmse<0 and f.dmae>0
   text=(ROOT/f'deep_{n}/ANALIZ.md').read_text();assert f'{100*(f.lrv/f.lrv0-1):.2f}'.replace('.',',') in text
   for h in (1,5):
    row=table.loc[(name,'T2019',h)];assert row.dq>0 and row.dmse>0 and row.dmae>0
  if n==353:
   assert t.dmse>0 and t.dmae<0 and f.dmse>0 and f.dmae>0
   text=(ROOT/f'deep_{n}/ANALIZ.md').read_text();assert f'{100*(1-f["mean"]/f.mean0):.2f}'.replace('.',',') in text
   shock=get('shock');assert shock.dq.gt(0).all()
   joint=old.read(ROOT/'deep_353/JOINT.csv').set_index(['k','period','h']).loc[(22,'T2019',22)]
   for col in ('c12','c13','c23'):assert f'{joint[col]:.3f}'.replace('.',',').replace('-','−') in text
  print('PASS DEEP prose quantitative claims',n)

def audit():
 text=(ROOT/'OTCHET_krugi_351_353.md').read_text();expected_rules={f'H{n}_P{k}' for n in (351,352,353) for k in (5,22,63)}
 overview={}
 for m in re.finditer(r'^(H(?:351|352|353)_P(?:5|22|63))\s+(\d)/6\s+(\d)/6\s+([+−-])\s+([+−-])\s+([+−-])\s+([+−-])\s*$',text,re.M):overview[m[1]]=m.groups()[1:]
 assert set(overview)==expected_rules
 sections=dict(re.findall(r'^### (H(?:351|352|353)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)',text,re.M|re.S));assert set(sections)==expected_rules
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
  assert flags['goals_full']==3 and flags['goals_test']==0 and not flags['level2']
 pop=old.read(ROOT/'POPYTKI.csv');pop=pop.loc[pop.krug<=353]
 openings=old.read(ROOT/'OTKRYTIYA.csv');openings=openings.loc[openings.krug<=353].sort_values('nomer')
 assert int(re.search(r'учтено\s+(\d+)\s+попыток',text)[1])==len(pop)
 counts=tuple(map(int,re.search(r'открыто\s+(\d+)\s+и\s+(\d+)\s+пар,\s+(\d+)\s+и\s+(\d+)\s+чисел',text).groups()))
 expected=tuple(int(openings.iloc[-1][col]) for col in ['nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019'])
 assert counts==expected
 joint=old.read(ROOT/'deep_353/JOINT.csv').set_index(['k','period','h'])
 oracle=joint.loc[(22,'T2019',22),'oracle'];distance=ref.loc[('T2019',22,'H152_P22'),'m17']-.310
 assert f'{oracle:.6f}'.replace('.',',') in text
 assert re.search(r'(тремя\s+P22\s+и\s+базой|трёх\s+P22\s+и\s+базы)',text)
 print('PASS 9 rule flags; 81 loss/goal/delta/status rows;',p_cells,'DM/Holm cells; cumulative counters; three-rule oracle interpretation')
 print('oracle',oracle,'distance',distance,'attempts',len(pop),'openings',counts,'no new forecasts or scores')


if __name__=='__main__':
 audit();deep_text()
