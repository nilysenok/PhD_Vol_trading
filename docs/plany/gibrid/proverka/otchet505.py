"""Independent checks of registered505 report and DEEP narrative, no new cuts."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def read(p):return pd.read_csv(p,float_precision='round_trip')
def token(x,n):return f'{x:.{n}f}'.replace('.',',')
def audit():
 text=(ROOT/'krug_505/OTCHET.md').read_text();rez=read(ROOT/'krug_505/REZ.csv').set_index(['period','h','pravilo']);dm=read(ROOT/'krug_505/DM_BENCHMARKS.csv');z=read(ROOT/'krug_505/ZNACH.csv').set_index(['period','h','pravilo'])
 sections=re.split(r'^### (H505_P(?:5|22|63))\s*$',text,flags=re.M);assert len(sections)==7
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
 print('PASS 505 report',count,'goal/fact/delta/status rows;',cells,'p/Holm cells; width<=60')

 print('No additional cuts or metrics')
def registered_prose():
 text=(ROOT/'deep_505/ANALIZ.md').read_text();summary=read(ROOT/'deep_505/SUMMARY.csv').set_index(['rule','period','h']);groups=read(ROOT/'deep_505/GROUPS.csv');groups['key']=groups['key'].astype(str);g=groups.loc[groups.rule.eq('H505_P22')&groups.h.eq(22)]
 test=summary.loc[('H505_P22','T2019',22)];full=summary.loc[('H505_P22','full',22)]
 channels=read(ROOT/'deep_505/CHANNELS.csv').set_index(['h','channel'])
 assert f"{channels.loc[(22,'x2'),'mean_abs']:.6f}".replace('.',',') in text
 for h in (1,5):assert channels.loc[(h,'x2'),'mean_abs']<.000003
 assert test.dq<0 and test.fixed==test.new==0 and test.rmse<test.rmse0 and test.mae>test.mae0
 def group(period,axis,key):return g.loc[g.period.eq(period)&g.axis.eq(axis)&g.key.eq(key)].iloc[0]
 for period,axis,count in [('T2019','ticker',9),('T2019','month',4),('full','year',2),('full','month',18),('full','ticker',3)]:assert (g.loc[g.period.eq(period)&g.axis.eq(axis),'dq']<0).sum()==count,(period,axis)
 vals=[(test.dq,6),((test.rmse0-test.rmse)*1e4,6),((test.mae-test.mae0)*1e4,6),(group('T2019','state','0').dq,6),(group('T2019','month','2019-12').dq,6),(group('T2019','month','2019-11').dq,6),(group('T2019','ticker','HYDR').dq,6),(group('T2019','ticker','TATN').dq,6),(full.dq,6),(group('full','shock','rest').dq,6),(group('full','shock','many').dq,6),(group('full','year','2022').dq,6),(group('full','year','2023').dq,6),(group('full','ticker','AFLT').dq,6),(group('full','ticker','SBER').dq,6),(group('full','state','0').dq,6),((full.rmse-full.rmse0)*1e4,4),((full.mae-full.mae0)*1e4,4),(100*(1-full['mean']/full.mean0),2),(full.dm0-full.dm,4)]
 for value,n in vals:assert f'{value:.{n}f}'.replace('.',',').replace('-','−') in text,(value,n)
 assert full.fixed==24 and full.new==0
 assert 100*(full.lrv/full.lrv0-1)<1.5 and 100*(full.lrv/full.lrv0-1)>=.5
 ref=read(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo']);rez=read(ROOT/'krug_505/REZ.csv').set_index(['period','h','pravilo'])
 assert rez.loc[('T2019',22,'H505_P63'),'m17']<ref.loc[('T2019',22,'H152_P22'),'m17']
 for rule in ('P5','P22','P63'):assert rez.loc[('full_bez2022',22,'H505_'+rule),'m17']>ref.loc[('full_bez2022',22,'H152_P22'),'m17']
 print('PASS505 registered prose: channels, signs, failure criterion, concentration, tails, DM, RMSE/MAE; no new cuts')
if __name__=='__main__':audit();registered_prose()
