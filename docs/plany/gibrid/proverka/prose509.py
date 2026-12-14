"""Registered ANALIZ509/report507–509 arithmetic, no additional cuts."""
from pathlib import Path
import math,re
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT.parents[2]/'data/regen/gl3v_gibrid'
def audit():
 text=(ROOT/'deep_509/ANALIZ.md').read_text();report=(ROOT/'OTCHET_krugi_507_509.md').read_text();summary=pd.read_csv(ROOT/'deep_509/SUMMARY.csv').set_index(['rule','period','h']);groups=pd.read_csv(ROOT/'deep_509/GROUPS.csv',dtype={'key':str});score=pd.read_csv(ROOT/'krug_509/REZ.csv').set_index(['period','h','pravilo']);base=pd.read_csv(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo'])
 def shown(v,digits,where=text):assert f'{abs(v):.{digits}f}'.replace('.',',') in where,(v,digits)
 p=pd.read_parquet(DATA/'krug_509/H509_P22_T2019_h22.parquet',columns=['x1','x2']);shown(float(p.x2.mean()),8);shown(float(p.x1.mean()),8)
 t=summary.loc[('H509_P22','T2019',22)];full=summary.loc[('H509_P22','full',22)];assert t['fixed']==9 and t['new']==6 and full['fixed']==230 and full['new']==33;shown(t.dq,6);assert t.dq>0
 for period,year,month,ticker in [('T2019',None,3,3),('full',4,46,13)]:
  g=groups.loc[groups.rule.eq('H509_P22')&groups.period.eq(period)&groups.h.eq(22)]
  for axis,count in [('year',year),('month',month),('ticker',ticker)]:
   if count is not None:assert int((g.loc[g.axis.eq(axis),'dq']<0).sum())==count
 def dq(period,axis,key):return float(groups.loc[groups.rule.eq('H509_P22')&groups.period.eq(period)&groups.h.eq(22)&groups.axis.eq(axis)&groups.key.eq(key),'dq'].iloc[0])
 for period,axis,key in [('T2019','shock','rest'),('T2019','state','0'),('T2019','month','2019-01'),('T2019','month','2019-07'),('T2019','ticker','MGNT'),('T2019','ticker','OGKB'),('full','shock','many'),('full','shock','rest'),('full','state','0'),('full','year','2022'),('full','year','2020')]:shown(dq(period,axis,key),6)
 assert dq('T2019','shock','rest')>0 and dq('T2019','state','0')>0 and dq('T2019','month','2019-01')>0 and dq('T2019','month','2019-07')<0 and dq('T2019','ticker','MGNT')>0 and dq('T2019','ticker','OGKB')<0
 for direction in ['up','down']:assert dq('T2019','direction',direction)>0
 assert dq('full','shock','many')<0 and dq('full','shock','rest')>0 and dq('full','state','0')<0 and dq('full','year','2022')<0 and dq('full','year','2020')>0
 shown((t.rmse-t.rmse0)*1e4,5);shown((t.mae-t.mae0)*1e4,5);shown((full.rmse0-full.rmse)*1e4,5);shown((full.mae-full.mae0)*1e4,5);assert full.rmse<full.rmse0 and full.mae>full.mae0
 shown(100*(full['mean']/full.mean0-1),2);shown(100*(full.lrv/full.lrv0-1),2);shown(full.dm0-full.dm,5)
 for h in (1,5):assert summary.loc[('H509_P22','T2019',h),'dq']>0
 h5=summary.loc[('H509_P22','full',5)];assert h5.dq<0 and h5.rmse<h5.rmse0 and h5.mae>h5.mae0;assert summary.loc[('H509_P22','full',1),'dq']>0
 confirmations=[]
 for rule in ['P5','P22','P63']:
  name='H509_'+rule;test=score.loc[('T2019',22,name),'m17']<base.loc[('T2019',22,'H152_P22'),'m17'];without=score.loc[('full_bez2022',22,name),'m17']<base.loc[('full_bez2022',22,'H152_P22'),'m17'];assert not(test and without)
  if rule in ['P5','P63']:assert without and not test
  confirmations.append(dict(rule=rule,test2019_improves=bool(test),without2022_improves=bool(without),confirmed=bool(test and without)))
 pd.DataFrame(confirmations).to_csv(ROOT/'proverka/MECHANISM509_STATUS.csv',index=False)
 full_hits=0
 for n in (507,508,509):
  p=pd.read_csv(ROOT/f'krug_{n}/REZ.csv');shown(p.loc[p.period.eq('T2019')&p.h.eq(22),'m17'].min(),6,report)
  for rule in ['P5','P22','P63']:
   q=p.loc[p.pravilo.eq(f'H{n}_{rule}')];full_hits+=all(row.m17<={1:.292,5:.469,22:.678}[row.h] for row in q.loc[q.period.eq('full')].itertuples())
   for row in q.loc[q.period.eq('T2019')].itertuples():assert row.m17>{1:.207,5:.293,22:.310}[row.h]
   if n==508 and rule=='P22':
    for row in q.loc[q.period.isin(['full','T2019'])].itertuples():assert row.m17>base.loc[(row.period,row.h,'H152_P22'),'m17']
  if n==507:
   row=p.loc[p.pravilo.eq('H507_P22')&p.period.eq('T2019')&p.h.eq(1)].iloc[0];shown(row.m17,6,report)
   fullrow=p.loc[p.pravilo.eq('H507_P22')&p.period.eq('full')&p.h.eq(22)].iloc[0];no22=p.loc[p.pravilo.eq('H507_P22')&p.period.eq('full_bez2022')&p.h.eq(22)].iloc[0];assert fullrow.m17<base.loc[('full',22,'H152_P22'),'m17'] and no22.m17>base.loc[('full_bez2022',22,'H152_P22'),'m17']
 assert full_hits==8
 joint=pd.read_csv(ROOT/'deep_509/JOINT.csv').set_index(['k','period','h']);gap=float(base.loc[('T2019',22,'H152_P22'),'m17']-.310);shown(gap,6,report)
 for k in (5,22,63):
  p=joint.loc[(k,'T2019',22)];shown(p.c13,3,report);shown(p.oracle,6,report);assert p.oracle<gap
 shown(.05*(1.3-math.log(1.3)-1),5,report)
 for block in re.findall(r'```(.*?)```',report,re.S):
  for line in block.splitlines():assert len(line)<=60
 print('PASS ANALIZ509 registered amplitudes/summaries/groups and mechanism criteria; report507–509 full8of9/targets/minima/oracles/correlations/scenario;tables<=60;no additional cuts or forecasts')
if __name__=='__main__':audit()
