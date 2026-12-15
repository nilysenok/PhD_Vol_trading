"""Independent checks of every new numerical ANALIZ claim, no extra cuts."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
read=lambda p,key:pd.read_csv(p,float_precision='round_trip').set_index(key).sort_index()
def main():
 text=(R/'deep_583/ANALIZ.md').read_text().replace('−','-')
 errors=[]
 def token(value,st):
  if st.replace('.',',') not in text:errors.append((st,'claim absent'))
  if f'{value:.{len(st.split(".")[1])}f}'!=st:errors.append((value,st,'rounding'))
 import decision583
 v=read(P/'early_583/validation.csv',['branch','block','h','k']);parts=read(P/'early_583/decomposition.csv',['branch','h','rule']);gate=pd.read_csv(P/'ADMISSION_583.csv')
 assert not gate.passed.any()
 z=gate[(gate.h==1)&(gate.k==5)].iloc[0];assert z.full_positive==z.T2019_positive==17
 assert z.full_quarters==0 and z.T2019_quarters==1
 for branch in ('full','T2019'):
  for k in (5,22,63):assert parts.loc[(branch,22,f'P{k}'),'personal']>parts.loc[(branch,22,'I'),'personal']
 scores={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,582,583)}
 token(scores[582]['full',1,'H582_P22']-scores[583]['full',1,'H583_P5'],'0.004504')
 token(scores[582]['T2019',1,'H582_P22']-scores[583]['T2019',1,'H583_P5'],'0.001913')
 token(scores[582]['full',22,'H582_P22']-scores[583]['full',22,'H583_P22'],'0.002415')
 token(scores[583]['T2019',22,'H583_P22']-scores[582]['T2019',22,'H582_P22'],'0.000983')
 assert scores[583]['full_bez2022',22,'H583_P22']>scores[582]['full_bez2022',22,'H582_P22']
 delta=pd.read_csv(R/'deep_583/DELTA_GROUPS.csv',dtype={'key':str},float_precision='round_trip')
 for h,rule,counts in [(1,'H583_P5',[('full','year',9),('full','ticker',17),('T2019','month',10),('T2019','ticker',11)]),(22,'H583_P22',[('T2019','month',4),('T2019','ticker',5)])]:
  z=delta[delta.rule.eq(rule)&delta.h.eq(h)]
  for period,axis,n in counts:assert z[z.period.eq(period)&z.axis.eq(axis)].dq.lt(0).sum()==n,(h,period,axis)
 def claim(h,rule,period,axis,key,st):
  z=delta[delta.rule.eq(rule)&delta.h.eq(h)&delta.period.eq(period)&delta.axis.eq(axis)&delta.key.eq(key)];assert len(z)==1;(token(z.dq.item(),st))
 claim(1,'H583_P5','T2019','shock','rest','-0.002875')
 claim(1,'H583_P5','T2019','shock','single','0.001016')
 claim(22,'H583_P22','full','year','2022','-0.002694')
 for axis,key,st in [('ticker','RTKM','0.000849'),('ticker','IRAO','-0.000375'),('shock','few','-0.000879'),('shock','rest','0.002741')]:claim(22,'H583_P22','T2019',axis,key,st)
 summary=read(R/'deep_583/SUMMARY.csv',['rule','period','h']);z=summary.loc[('H583_P22','full',22)]
 token(-z.dq,'0.01049');token(summary.loc[('H583_P22','T2019',22),'dq'],'0.01557')
 token((z.rmse-z.rmse0)*10000,'1.89213');token((z.mae-z.mae0)*10000,'1.26086')
 token(z['mean']/z.mean0,'1.03531');token(z.lrv/z.lrv0,'1.20008')
 dm=read(P/'SUMMARY_583.csv',['rule','period','h']).loc[('H583_P22','full',22)]
 token(dm.p2,'0.222732');token(dm.p2_hln,'0.227162');token(dm.p_boot,'0.1041')
 goals={('full',1):.292,('full',5):.469,('full',22):.678,('T2019',1):.207,('T2019',5):.293,('T2019',22):.310}
 for k in (5,22,63):
  hits={key:scores[583][key[0],key[1],f'H583_P{k}']<=goal for key,goal in goals.items()}
  assert sum(hits.values())==2 and hits['full',5] and hits['full',22]
  assert all(scores[583]['full',h,f'H583_P{k}']<=v for h,v in [(1,.300),(5,.600),(22,.700)])
 assert not errors,errors
 print('PASS all new numerical ANALIZ claims, early gates, years/names/months, shock groups, metrics, ratios and uncertainty; interpretive claims remain descriptive',flush=True)
if __name__=='__main__':main()
