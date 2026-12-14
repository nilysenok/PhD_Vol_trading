"""Arithmetic of already registered ANALIZ503/report501–503; no new cuts."""
from pathlib import Path
import re
import math
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def audit():
 report=(ROOT/'OTCHET_krugi_501_503.md').read_text();text=(ROOT/'deep_503/ANALIZ.md').read_text();summary=pd.read_csv(ROOT/'deep_503/SUMMARY.csv').set_index(['rule','period','h']);groups=pd.read_csv(ROOT/'deep_503/GROUPS.csv',dtype={'key':str});base=pd.read_csv(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo']);score=pd.read_csv(ROOT/'krug_503/REZ.csv').set_index(['period','h','pravilo'])
 def shown(value,digits,where=text):assert f'{value:.{digits}f}'.replace('.',',') in where,(value,digits)
 t=summary.loc[('H503_P5','T2019',22)];full=summary.loc[('H503_P5','full',22)]
 shown(-t.dq,6);shown((t.rmse-t.rmse0)*1e4,5);shown((t.mae-t.mae0)*1e4,5);assert t['fixed']==3 and t['new']==0
 for period,ny,nm,nt in [('T2019',None,4,5),('full',3,27,2)]:
  g=groups.loc[groups.rule.eq('H503_P5')&groups.period.eq(period)&groups.h.eq(22)]
  for axis,count in [('year',ny),('month',nm),('ticker',nt)]:
   if count is not None:assert int((g.loc[g.axis.eq(axis),'dq']<0).sum())==count
 def dq(period,axis,key):return float(groups.loc[groups.rule.eq('H503_P5')&groups.period.eq(period)&groups.h.eq(22)&groups.axis.eq(axis)&groups.key.eq(key),'dq'].iloc[0])
 for value,digits in [(-dq('T2019','shock','few'),5),(dq('T2019','shock','rest'),5),(dq('T2019','state','0'),5),(dq('T2019','month','2019-12'),5),(dq('T2019','month','2019-11'),5),(dq('T2019','ticker','RTKM'),5),(dq('T2019','ticker','IRAO'),5),(dq('full','year','2022'),5),(dq('full','year','2023'),5),(dq('full','shock','many'),5),(dq('full','shock','rest'),5)]:
  # Prose sometimes explicitly writes signed values with Unicode minus.
  assert f'{abs(value):.{digits}f}'.replace('.',',') in text
 shown((full.rmse-full.rmse0)*1e4,3);shown((full.mae-full.mae0)*1e4,3);shown(100*(1-full['mean']/full.mean0),0);shown(100*(full.lrv/full.lrv0-1),1);shown(full.dm0-full.dm,4)
 for h,fixed in [(1,9),(5,20)]:
  row=summary.loc[('H503_P5','full',h)];assert row['fixed']==fixed
  assert row.dq>0 and summary.loc[('H503_P5','T2019',h)].dq>0
 shown(score.loc[('full_bez2022',22,'H503_P5'),'m17'],6);shown(base.loc[('full_bez2022',22,'H152_P22'),'m17'],4)
 numerical=pd.read_csv(ROOT/'proverka/SPILLOVER503_NUMERICS.csv');at=numerical.loc[numerical.period.eq('T2019')&numerical.h.eq(22)].set_index('rule')
 for rule,percent in [('P5',35.85),('P22',.16),('P63',.61)]:assert round(100*at.loc[rule,'active']/at.loc[rule,'n'],2)==percent;shown(percent,2)
 for h in (1,5,22):assert summary.loc[('H503_P22','T2019',h),'dq']==0
 shown(-summary.loc[('H503_P63','T2019',22),'dq'],6)
 confirmations=[]
 for rule in ['P5','P22','P63']:
  name='H503_'+rule;test=score.loc[('T2019',22,name),'m17']<base.loc[('T2019',22,'H152_P22'),'m17'];without=score.loc[('full_bez2022',22,name),'m17']<base.loc[('full_bez2022',22,'H152_P22'),'m17'];assert not(test and without);confirmations.append(dict(rule=rule,test2019_improves=bool(test),without2022_improves=bool(without),confirmed=bool(test and without)))
 pd.DataFrame(confirmations).to_csv(ROOT/'proverka/MECHANISM503_STATUS.csv',index=False)
 for n in (502,503):
  q=pd.read_csv(ROOT/f'krug_{n}/REZ.csv');shown(q.loc[q.period.eq('T2019')&q.h.eq(22),'m17'].min(),6,report)
  for row in q.loc[q.period.eq('full')].itertuples():assert row.m17<={1:.292,5:.469,22:.678}[row.h]
  for row in q.loc[q.period.eq('T2019')].itertuples():assert row.m17>{1:.207,5:.293,22:.310}[row.h]
 joint=pd.read_csv(ROOT/'deep_503/JOINT.csv').set_index(['k','period','h']);all6=joint.loc[(0,'T2019',22)];three502=joint.loc[(502,'T2019',22)];three503=joint.loc[(503,'T2019',22)]
 assert min(three502.c12,three502.c13,three502.c23)>.995
 assert pd.isna(three503.c12) and pd.isna(three503.c23);shown(all6.c14,3,report);shown(all6.oracle,6,report);gap=float(base.loc[('T2019',22,'H152_P22'),'m17']-.310);shown(gap,6,report);shown(gap-all6.oracle,5,report)
 bounds=pd.read_csv(ROOT/'krug_501/REZ.csv');assert len(bounds)==18 and bounds.diagnostic_only.all()
 for name in ['LB501_POOL','LB501_ADD','LB501_BAND']:shown(bounds.loc[bounds.period.eq('T2019')&bounds.h.eq(22)&bounds.pravilo.eq(name),'m17'].iloc[0],6,report)
 shown(.05*(1.5-math.log(1.5)-1),4,report)
 for block in re.findall(r'```(.*?)```',report,re.S):
  for line in block.splitlines():assert len(line)<=60
 print('PASS ANALIZ503 registered summaries/groups and all3 mechanism criteria; report501–503 bounds/flags/losses/oracles/correlations/scenarios;tables<=60;no additional cuts or forecasts')
if __name__=='__main__':audit()
