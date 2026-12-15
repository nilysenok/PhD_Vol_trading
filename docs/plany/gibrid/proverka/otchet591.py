"""Independent numerical prose audit of registered early K594 results."""
from pathlib import Path
from math import fsum
import pandas as pd,numpy as np
import krug591 as a
R=a.R;read=lambda p:pd.read_csv(p,float_precision='round_trip')
def main():
 text=(R/'deep_591/ANALIZ.md').read_text();v=read(a.OWN/'ledger.csv').set_index(['branch','block','h','rule']);g=pd.read_csv(a.OWN/'groups.csv',float_precision='round_trip',dtype={'key':str,'block':str});s=read(a.OWN/'support.csv');gate=read(R/'proverka/ADMISSION_591.csv');errors=[]
 def token(value,st):
  if st.replace('.',',').replace('-','−') not in text:errors.append((st,'absent'))
  if f'{value:.{len(st.split(".")[1])}f}'!=st:errors.append((value,st,'rounding'))
 assert len(v)==1350 and not gate.passed.any()
 expected={'2016':{'B':.333242,'POV':.346512,'PAV':.348137,'PCV':.345159,'PJV':.346079,'PCF':.347544,'MCV':.345668,'ECV':.345821,'MCF':.376830},'2018':{'B':.501598,'POV':.501784,'PAV':.502907,'PCV':.498594,'PJV':.501311,'PCF':.505946,'MCV':.498369,'ECV':.498441,'MCF':.470315}}
 for year,items in expected.items():
  branch='full' if year=='2016' else 'T2019'
  for rule,value in items.items():assert round(v.loc[(branch,year,22,rule),'loss'],6)==value
  for rule,st in [('PCV','0.001353' if year=='2016' else '0.003190'),('PJV','0.000433' if year=='2016' else '0.000473')]:token(v.loc[(branch,year,22,'POV'),'loss']-v.loc[(branch,year,22,rule),'loss'],st)
  assert v.loc[(branch,year,22,'PAV'),'loss']>v.loc[(branch,year,22,'POV'),'loss']
  for sig in ('A','C','J'):
   assert gate[gate.signal.eq(sig)&gate.h.eq(22)].full_quarters.item()==0 and gate[gate.signal.eq(sig)&gate.h.eq(22)].T2019_quarters.item()==0
   assert (v.loc[(branch,year,5,'P'+sig+'V'),'loss']<v.loc[(branch,year,5,'B'),'loss'])==(year=='2018')
   if year=='2018':assert g[g.branch.eq(branch)&g.h.eq(22)&g.rule.eq('P'+sig+'V')&g.axis.eq('month')].dq.lt(0).sum()<=6
  row=s[s.branch.eq(branch)&s.block.eq(year)&s.h.eq(22)]
  assert (row.n.min(),row.n.max())==((251,292) if year=='2016' else (755,796))
  assert row['shift'].sum()==672 and row.pairs.sum()==2*(39024 if year=='2016' else 107568)
  assert v.loc[(branch,year,22,'PCV'),'loss']<v.loc[(branch,year,22,'PCF'),'loss']
 assert gate[gate.signal.eq('J')&gate.h.eq(22)].T2019_annual.item() and gate[gate.signal.eq('J')&gate.h.eq(22)].T2019_names.item()==7
 assert gate[gate.signal.eq('A')&gate.h.eq(1)].T2019_quarters.item()==4
 for branch,year in [('full','2016'),('T2019','2018')]:assert v.loc[(branch,year,1,'PAV'),'loss']<v.loc[(branch,year,1,'B'),'loss']
 def group(branch,rule,axis,key):return g[g.branch.eq(branch)&g.h.eq(22)&g.rule.eq(rule)&g.axis.eq(axis)&g.key.eq(key)].dq.item()
 for branch,names,months in [('full',7,3),('T2019',8,6)]:
  for axis,n in [('ticker',names),('month',months)]:assert g[g.branch.eq(branch)&g.h.eq(22)&g.rule.eq('PCV')&g.axis.eq(axis)].dq.lt(0).sum()==n
 token(group('full','PCV','ticker','MTLR'),'0.005241');token(group('full','PCV','ticker','OGKB'),'-0.000580');token(group('T2019','PCV','ticker','SBER'),'-0.002460');token(group('T2019','PCV','ticker','LSRG'),'0.001176')
 assert group('full','PCV','t','0')>group('full','PCV','t','1')>0
 total=v.loc[('T2019','2018',22,'PCV'),'loss']-v.loc[('T2019','2018',22,'B'),'loss'];assert -group('T2019','PCV','ticker','SBER')> -total/2
 for rule in ('PAV','PJV'):
  z=g[g.branch.eq('full')&g.h.eq(22)&g.rule.eq(rule)&g.axis.eq('ticker')].set_index('key');assert z.dq.idxmax()=='MTLR'
 for branch,year,items in [('full','2016',[('B',4.84892,2.86392),('PCV',4.89830,2.87393)]),('T2019','2018',[('B',8.27584,3.05651),('PCV',8.28255,3.04511)])]:
  for rule,rmse,mae in items:
   z=v.loc[(branch,year,22,rule)];assert round(z.rmse*10000,5)==rmse and round(z.mae*10000,5)==mae
 assert v.loc[('full','2016',22,'MCV'),'loss']<v.loc[('full','2016',22,'MCF'),'loss'] and v.loc[('T2019','2018',22,'MCV'),'loss']>v.loc[('T2019','2018',22,'MCF'),'loss']
 assert not errors,errors
 f=read(R/'proverka/FORECAST_COMPARE_591.csv');assert f.n.sum()==1925250 and len(f)==1350
 print('PASS591 all reported numerical results, examples, groups,1350attempts and1925250forecasts; author run/test counts require separate logs',flush=True)
if __name__=='__main__':main()
