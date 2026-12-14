"""Independent checks of the published 378–380 report, no new forecasts."""
from pathlib import Path
import importlib.util
import re
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checkedflags',Path(__file__).with_name('svod_150_254.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
ROOT=old.ROOT

def deep_text():
 expected={378:((3,6,'PHOR','RTKM'),(51,1,2,'LSRG','MTLR'),(0,4,24,78)),379:((4,5,'MTSS','RTKM'),(48,3,7,'MTSS','MTLR'),(0,7,45,126)),380:((2,5,'PHOR','MTLR'),(45,3,2,'LSRG','MTLR'),(0,5,36,77))}
 for n,(tc,fc,cross) in expected.items():
  groups=old.read(ROOT/f'deep_{n}/GROUPS.csv');name=f'H{n}_P22'
  table=old.read(ROOT/f'deep_{n}/SUMMARY.csv').set_index(['rule','period','h'])
  text=(ROOT/f'deep_{n}/ANALIZ.md').read_text()
  for period in ('full','T2019'):
   p=groups.loc[groups.rule.eq(name)&groups.period.eq(period)&groups.h.eq(22)]
   paper=p.loc[p.axis.eq('ticker')];best=paper.loc[paper.dq.idxmin(),'key'];worst=paper.loc[paper.dq.idxmax(),'key']
   vals=(int(p.loc[p.axis.eq('month'),'dq'].lt(0).sum()),int(paper.dq.lt(0).sum()),best,worst)
   if period=='T2019':assert vals==tc
   else:assert (vals[0],int(p.loc[p.axis.eq('year'),'dq'].lt(0).sum()),*vals[1:])==fc
  t=table.loc[(name,'T2019',22)];f=table.loc[(name,'full',22)]
  assert (int(t.fixed),int(t.new),int(f.fixed),int(f.new))==cross
  if n==378:
   assert t.dmse>0 and t.dmae>0 and f.dmse<0 and f.dmae>0
   for value in (1e4*(t.rmse-t.rmse0),1e4*(t.mae-t.mae0)):assert f'{value:.5f}'.replace('.',',') in text
   past=old.read(ROOT/'deep_375/SUMMARY.csv').set_index(['rule','period','h']).loc[('H375_P22','T2019',22)]
   for value in (past.dq,t.dq):assert f'{value:.6f}'.replace('.',',') in text
   for source in (375,378):
    ch=old.read(ROOT/f'deep_{source}/CHANNELS.csv').set_index(['h','channel']).loc[(22,'x3'),'mean_abs'];assert f'{ch:.5f}'.replace('.',',') in text
   year=groups.loc[groups.rule.eq(name)&groups.period.eq('full')&groups.h.eq(22)&groups.axis.eq('year')]
   assert year.loc[year.dq.lt(0),'key'].astype(str).tolist()==['2022']
  if n==379:
   assert t.dmse>0 and t.dmae<0
   h5=table.loc[(name,'full',5)];assert h5.dq<0 and h5.dmse>0 and h5.dmae>0 and h5.dm>h5.dm0
   for value in (100*(h5['mean']/h5.mean0-1),100*(h5.lrv/h5.lrv0-1)):assert f'{value:.2f}'.replace('.',',') in text
   h5groups=groups.loc[groups.rule.eq(name)&groups.period.eq('full')&groups.h.eq(5)]
   assert tuple(int(h5groups.loc[h5groups.axis.eq(axis),'dq'].lt(0).sum()) for axis in ('ticker','year','month'))==(15,4,53)
  if n==380:
   assert t.dmse>0 and t.dmae>0 and f.dmse>0 and f.dmae>0
   for value in (100*(1-f['mean']/f.mean0),100*(f.lrv/f.lrv0-1)):assert f'{value:.2f}'.replace('.',',') in text
   h1=table.loc[(name,'T2019',1)];assert h1.dq<0 and f'{-h1.dq:.6f}'.replace('.',',') in text
   h1groups=groups.loc[groups.rule.eq(name)&groups.period.eq('T2019')&groups.h.eq(1)]
   assert tuple(int(h1groups.loc[h1groups.axis.eq(axis),'dq'].lt(0).sum()) for axis in ('month','ticker'))==(8,6)
   papers=h1groups.loc[h1groups.axis.eq('ticker')];assert papers.loc[papers.key.ne('LSRG'),'dq'].sum()>0
  print('PASS DEEP prose and earlier-block comparisons',n)

def audit():
 text=(ROOT/'OTCHET_krugi_378_380.md').read_text();expected_rules={f'H{n}_P{k}' for n in (378,379,380) for k in (5,22,63)}
 overview={}
 for m in re.finditer(r'^(H(?:378|379|380)_P(?:5|22|63))\s+(\d)/6\s+(\d)/6\s+([+−-])\s+([+−-])\s+([+−-])\s+([+−-])\s*$',text,re.M):overview[m[1]]=m.groups()[1:]
 assert set(overview)==expected_rules
 sections=dict(re.findall(r'^### (H(?:378|379|380)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)',text,re.M|re.S));assert set(sections)==expected_rules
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
 pop=old.read(ROOT/'POPYTKI.csv');pop=pop.loc[pop.krug<=380]
 openings=old.read(ROOT/'OTKRYTIYA.csv');openings=openings.loc[openings.krug<=380].sort_values('nomer')
 assert int(re.search(r'учтено\s+(\d+)\s+попыток',text)[1])==len(pop)
 counts=tuple(map(int,re.search(r'открыто\s+(\d+)\s+и\s+(\d+)\s+пар,\s+(\d+)\s+и\s+(\d+)\s+чисел',text).groups()))
 expected=tuple(int(openings.iloc[-1][col]) for col in ['nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019'])
 assert counts==expected
 joint=old.read(ROOT/'deep_380/JOINT.csv').set_index(['k','period','h'])
 oracle=joint.loc[(22,'T2019',22),'oracle'];distance=ref.loc[('T2019',22,'H152_P22'),'m17']-.310
 assert f'{oracle:.6f}'.replace('.',',') in text
 assert re.search(r'(тремя\s+P22\s+и\s+базой|трёх\s+P22\s+и\s+базы)',text)
 print('PASS 9 rule flags; 81 loss/goal/delta/status rows;',p_cells,'DM/Holm cells; cumulative counters; three-rule oracle interpretation')
 print('oracle',oracle,'distance',distance,'attempts',len(pop),'openings',counts,'no new forecasts or scores')


if __name__=='__main__':
 audit();deep_text()
