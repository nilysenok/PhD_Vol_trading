"""Independent checks of registered502 report and DEEP narrative, no new cuts."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def read(p):return pd.read_csv(p,float_precision='round_trip')
def token(x,n):return f'{x:.{n}f}'.replace('.',',')
def audit():
 text=(ROOT/'krug_502/OTCHET.md').read_text();rez=read(ROOT/'krug_502/REZ.csv').set_index(['period','h','pravilo']);dm=read(ROOT/'krug_502/DM_BENCHMARKS.csv');z=read(ROOT/'krug_502/ZNACH.csv').set_index(['period','h','pravilo'])
 sections=re.split(r'^### (H502_P(?:5|22|63))\s*$',text,flags=re.M);assert len(sections)==7
 count=0;cells=0
 for rule,section in zip(sections[1::2],sections[2::2]):
  table=dm.loc[dm.pravilo.eq(rule)&dm.benchmark.eq('harj')].set_index(['period','h'])
  rows=re.findall(r'^\s*(2017–25|2019|03\.02)\s+(1|5|22)\s+([0-9.]+)\s+([0-9.]+)\s+([+−-]?[0-9.]+)\s+(да|нет)\s*$',section,re.M);assert len(rows)==9
  for period,h,goal,fact,delta,hit in rows:
   h=int(h);p={'2017–25':'full','2019':'T2019','03.02':'extended'}[period];target=dict(zip((1,5,22),(.207,.293,.310) if p=='T2019' else (.292,.469,.678)))[h];value=rez.loc[(p,h,rule),'m17']
   assert float(goal)==target and fact==f'{value:.6f}' and delta.replace('−','-')==f'{value-target:+.6f}' and hit==('да' if value<=target else 'нет');count+=1
  rows=re.findall(r'^\s*(1|5|22)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s*$',section,re.M);assert len(rows)==3
  for h,*tokens in rows:
   h=int(h);full=table.loc[('full',h)];expected=[full.p2,full.p2_holm3_harj,full.p2_holm9,table.loc[('full_bez2022',h),'p2'],z.loc[('extended',h,rule),'p2']];assert tokens==[f'{v:.4g}' for v in expected];cells+=5
 for b in re.findall(r'```(.*?)```',text,re.S):
  for line in b.splitlines():assert len(line)<=60
 print('PASS 502 report',count,'goal/fact/delta/status rows;',cells,'p/Holm cells; width<=60')
 narrative=(ROOT/'deep_502/ANALIZ.md').read_text();s=read(ROOT/'deep_502/SUMMARY.csv').set_index(['rule','period','h']);g=read(ROOT/'deep_502/GROUPS.csv');g['key']=g['key'].astype(str);q=g.loc[g.rule.eq('H502_P22')];h22=q.loc[q.h.eq(22)]
 for period in ('T2019','full_bez2022'):
  ref=read(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo']).loc[(period,22,'H152_P22'),'m17']
  for k in (5,22,63):assert rez.loc[(period,22,f'H502_P{k}'),'m17']>ref
 for k in (5,22,63):
  for h,goal in zip((1,5,22),(.292,.469,.678)):assert rez.loc[('full',h,f'H502_P{k}'),'m17']<=goal
 channels=read(ROOT/'deep_502/CHANNELS.csv').set_index(['h','channel'])
 for j in (1,2):assert token(channels.loc[(22,f'x{j}'),'mean_x'],5) in narrative
 assert channels.loc[(22,'x3'),'mean_x']==0
 test=s.loc[('H502_P22','T2019',22)];full=s.loc[('H502_P22','full',22)]
 assert int(test.fixed)==7 and int(test.new)==51
 assert token(test.dq,6) in narrative
 for axis,num in [('month',2),('ticker',1)]:
  table=h22.loc[h22.period.eq('T2019')&h22.axis.eq(axis)];assert (table.dq<0).sum()==num
 assert h22.loc[h22.period.eq('T2019')&h22.axis.eq('ticker')&h22.dq.lt(0),'key'].tolist()==['MTSS']
 for axis,num in [('year',2),('month',38),('ticker',1)]:assert (h22.loc[h22.period.eq('full')&h22.axis.eq(axis),'dq']<0).sum()==num
 assert h22.loc[h22.period.eq('full')&h22.axis.eq('ticker')&h22.dq.lt(0),'key'].tolist()==['VTBR']
 def group(period,axis,key):return h22.loc[h22.period.eq(period)&h22.axis.eq(axis)&h22.key.eq(key)].iloc[0]
 for value,n in [(group('T2019','direction','down').dq,6),(group('T2019','month','2019-04').dq,5),(group('T2019','ticker','IRAO').dq,5),(group('T2019','state','0').dq,5),(-group('full','shock','many').dq,5),(group('full','shock','rest').dq,5),(-group('full','year','2022').dq,5),(group('full','year','2023').dq,5),((full.rmse-full.rmse0)*1e4,3),((full.mae-full.mae0)*1e4,3),(full.dm0-full.dm,3)]:assert token(value,n) in narrative,(value,n)
 for h,fixed,new in [(1,0,9),(5,2,20)]:
  row=s.loc[('H502_P22','T2019',h)];assert row.fixed==fixed and row.new==new and row.mae<row.mae0 and row.rmse>row.rmse0
 print('PASS 502 registered narrative: goals, channels, failure criterion, concentration, tails, DM and absolute errors; no new cuts')
if __name__=='__main__':audit()
