"""Registered ANALIZ506/report504–506 arithmetic only, no extra cuts."""
from pathlib import Path
import math,re
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT.parents[2]/'data/regen/gl3v_gibrid'
def audit():
 text=(ROOT/'deep_506/ANALIZ.md').read_text();report=(ROOT/'OTCHET_krugi_504_506.md').read_text();summary=pd.read_csv(ROOT/'deep_506/SUMMARY.csv').set_index(['rule','period','h']);groups=pd.read_csv(ROOT/'deep_506/GROUPS.csv',dtype={'key':str});score=pd.read_csv(ROOT/'krug_506/REZ.csv').set_index(['period','h','pravilo']);base=pd.read_csv(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo'])
 def shown(v,digits,where=text):assert f'{abs(v):.{digits}f}'.replace('.',',') in where,(v,digits)
 for h,expected in [(1,.00416),(5,.01727),(22,.01202)]:
  p=pd.read_parquet(DATA/f'krug_506/H506_P22_T2019_h{h}.parquet',columns=['H152_P22','H506_P22']);value=float((p.H506_P22/p.H152_P22-1).mean());assert round(value,5)==expected;shown(value,5)
 t=summary.loc[('H506_P22','T2019',22)];full=summary.loc[('H506_P22','full',22)];assert t['fixed']==2 and t['new']==0 and full['fixed']==49
 def dq(period,axis,key):return float(groups.loc[groups.rule.eq('H506_P22')&groups.period.eq(period)&groups.h.eq(22)&groups.axis.eq(axis)&groups.key.eq(key),'dq'].iloc[0])
 for period,year,month,ticker in [('T2019',None,3,3),('full',2,29,0)]:
  g=groups.loc[groups.rule.eq('H506_P22')&groups.period.eq(period)&groups.h.eq(22)]
  for axis,count in [('year',year),('month',month),('ticker',ticker)]:
   if count is not None:assert int((g.loc[g.axis.eq(axis),'dq']<0).sum())==count
 for period,axis,key in [('T2019','shock','few'),('T2019','shock','rest'),('T2019','state','1'),('T2019','state','2'),('T2019','month','2019-12'),('T2019','month','2019-11'),('T2019','ticker','VTBR'),('T2019','ticker','RTKM'),('full','year','2022'),('full','year','2023'),('full','shock','many'),('full','shock','rest')]:shown(dq(period,axis,key),6)
 assert dq('T2019','shock','few')<0 and dq('T2019','shock','rest')>0 and dq('T2019','state','1')<0 and dq('T2019','state','2')>0
 assert dq('T2019','month','2019-12')<0 and dq('T2019','month','2019-11')>0 and dq('T2019','ticker','VTBR')<0 and dq('T2019','ticker','RTKM')>0
 assert dq('full','year','2022')<0 and dq('full','year','2023')>0 and dq('full','shock','many')<0 and dq('full','shock','rest')>0
 shown((t.rmse-t.rmse0)*1e4,5);shown((t.mae-t.mae0)*1e4,5);shown((full.rmse-full.rmse0)*1e4,4);shown((full.mae-full.mae0)*1e4,4);shown(100*(1-full['mean']/full.mean0),1);shown(100*(full.lrv/full.lrv0-1),2);shown(full.dm0-full.dm,4)
 h1=summary.loc[('H506_P22','full',1)];assert h1.rmse<h1.rmse0 and h1.mae>h1.mae0;shown((h1.rmse0-h1.rmse)*1e4,4);shown((h1.mae-h1.mae0)*1e4,4)
 assert summary.loc[('H506_P5','T2019',1),'dq']<0;shown(score.loc[('T2019',22,'H506_P5'),'m17'],6)
 confirmations=[]
 for rule in ['P5','P22','P63']:
  name='H506_'+rule;test=score.loc[('T2019',22,name),'m17']<base.loc[('T2019',22,'H152_P22'),'m17'];without=score.loc[('full_bez2022',22,name),'m17']<base.loc[('full_bez2022',22,'H152_P22'),'m17'];assert not(test and without);confirmations.append(dict(rule=rule,test2019_improves=bool(test),without2022_improves=bool(without),confirmed=bool(test and without)))
 pd.DataFrame(confirmations).to_csv(ROOT/'proverka/MECHANISM506_STATUS.csv',index=False)
 for n in (504,505,506):
  p=pd.read_csv(ROOT/f'krug_{n}/REZ.csv');shown(p.loc[p.period.eq('T2019')&p.h.eq(22),'m17'].min(),6,report)
  for row in p.loc[p.period.eq('full')].itertuples():assert row.m17<={1:.292,5:.469,22:.678}[row.h]
  for row in p.loc[p.period.eq('T2019')].itertuples():assert row.m17>{1:.207,5:.293,22:.310}[row.h]
 joint=pd.read_csv(ROOT/'deep_506/JOINT.csv').set_index(['k','period','h']);p22=joint.loc[(22,'T2019',22)]
 for col in ['c12','c13','c23']:shown(p22[col],3,report)
 gap=float(base.loc[('T2019',22,'H152_P22'),'m17']-.310);shown(gap,6,report)
 for k in (5,22,63):
  oracle=joint.loc[(k,'T2019',22),'oracle'];shown(oracle,6,report);assert oracle<gap
 shown(.25*(1.2-math.log(1.2)-1),4,report)
 for block in re.findall(r'```(.*?)```',report,re.S):
  for line in block.splitlines():assert len(line)<=60
 print('PASS ANALIZ506 registered summaries/groups/relative increases and mechanism criteria; report504–506 minima/targets/oracles/correlations/scenario;tables<=60;no additional cuts or forecasts')
if __name__=='__main__':audit()
