"""Independent numerical ANALIZ check, K588, only registered published cuts."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1];P=R/'proverka'
read=lambda p,key:pd.read_csv(p,float_precision='round_trip').set_index(key).sort_index()
def main():
 text=(R/'deep_585/ANALIZ.md').read_text();errors=[]
 def token(value,st):
  if st.replace('.',',').replace('-','−') not in text:errors.append((st,'absent'))
  if f'{value:.{len(st.split(".")[1])}f}'!=st:errors.append((value,st,'rounding'))
 import decision585
 v=read(P/'early_585/validation.csv',['branch','block','h','k']);d=pd.read_csv(P/'early_585/diagnostics.csv');gate=pd.read_csv(P/'ADMISSION_585.csv')
 assert not gate.passed.any() and gate.full_quarters.max()==0 and gate.T2019_quarters.max()==1
 assert d[d.branch.eq('full')&d.h.eq(22)&d.k.eq(63)].sign.eq(0).sum()==2
 for branch,year,st in [('full','2016','0.000971'),('T2019','2018','0.000253')]:
  z=v.loc[(branch,year,5,22)];token(z.diagonal-z.model,st)
 scores={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,584,585)}
 for period,st in [('full','0.000934'),('full_bez2022','0.000821'),('T2019','0.000096')]:token(scores[584][period,22,'H584_P22']-scores[585][period,22,'H585_P63'],st)
 token(scores[585]['T2019',22,'H585_P22']-scores[584]['T2019',22,'H584_P22'],'0.001399')
 delta=pd.read_csv(R/'deep_585/DELTA_GROUPS.csv',dtype={'key':str},float_precision='round_trip')
 for rule,counts in [('H585_P63',[('full','year',7),('full','ticker',11),('T2019','month',9),('T2019','ticker',10)]),('H585_P22',[('T2019','ticker',11)])]:
  z=delta[delta.rule.eq(rule)&delta.h.eq(22)]
  for period,axis,n in counts:assert z[z.period.eq(period)&z.axis.eq(axis)].dq.lt(0).sum()==n,(rule,period,axis)
 def claim(rule,axis,key,st):
  z=delta[delta.rule.eq(rule)&delta.h.eq(22)&delta.period.eq('T2019')&delta.axis.eq(axis)&delta.key.eq(key)];assert len(z)==1;token(z.dq.item(),st)
 for axis,key,st in [('ticker','HYDR','-0.000866'),('ticker','MTLR','0.000560'),('shock','few','-0.000589'),('shock','single','0.000587')]:claim('H585_P63',axis,key,st)
 for axis,key,st in [('ticker','MTLR','0.001168'),('month','2019-12','0.001145')]:claim('H585_P22',axis,key,st)
 summary=read(R/'deep_585/SUMMARY.csv',['rule','period','h']);z=summary.loc[('H585_P22','full',22)]
 token(-z.dq,'0.01012');token(summary.loc[('H585_P22','T2019',22),'dq'],'0.01561')
 token(scores[585]['full_bez2022',22,'H585_P22'],'0.503082');token(scores[152]['full_bez2022',22,'H152_P22'],'0.501325')
 token((z.rmse-z.rmse0)*10000,'1.94824');token((z.mae-z.mae0)*10000,'1.26413');token(z['mean']/z.mean0,'1.03407');token(z.lrv/z.lrv0,'1.19487')
 dm=read(P/'SUMMARY_585.csv',['rule','period','h']).loc[('H585_P22','full',22)]
 token(dm.p2,'0.222281');token(dm.p2_hln,'0.22671');token(dm.p_boot,'0.1038')
 goals={('full',1):.292,('full',5):.469,('full',22):.678,('T2019',1):.207,('T2019',5):.293,('T2019',22):.310}
 for k in (5,22,63):
  hits={key:scores[585][key[0],key[1],f'H585_P{k}']<=goal for key,goal in goals.items()}
  assert sum(hits.values())==2 and hits['full',5] and hits['full',22]
  assert all(scores[585]['full',h,f'H585_P{k}']<=value for h,value in [(1,.300),(5,.600),(22,.700)])
 assert not errors,errors
 print('PASS all numerical ANALIZ585 statements; gates, source support, named/monthly/shock contributions and final uncertainty; only descriptive inference',flush=True)
if __name__=='__main__':main()
