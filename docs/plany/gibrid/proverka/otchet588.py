"""K591 numerical text claims from independently verified registered tables only."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
def run():
 text=(R/'deep_588/ANALIZ.md').read_text();norm=' '.join(text.split())
 read=lambda path,keys:pd.read_csv(path,float_precision='round_trip').set_index(keys)
 def claim(x,literal):
  digits=len(literal.split('.')[1]);assert f'{float(x):.{digits}f}'==literal,(x,literal)
  assert literal.replace('.',',').replace('-','−') in text,literal
 v=read(P/'early_588_repeat/validation.csv',['branch','block','h','k']);t=read(P/'early_588_repeat/transfer.csv',['branch','block','h','k']);co=pd.read_csv(P/'early_588_repeat/coef.csv');d=read(P/'early_588_repeat/decomposition.csv',['branch','h','rule'])
 for b,y,count,donor in [('full','2016',4921,4569),('T2019','2018',13489,13137)]:
  c=co.loc[co.cut.eq(y+'-01-01')&co.h.eq(22)&co.model.eq('P')]
  for k in (5,22):assert c[c.k.eq(k)].available.sum()==count
  assert c[c.k.eq(63)].available.sum()==donor and count-donor==352
  assert not c[[f'b{i}' for i in range(4)]].eq(0).any().any()
  for k in (5,22,63):assert d.loc[b,22,f'P{k}'].personal>d.loc[b,22,'I'].personal
  for k,ct,cv,c5,c22 in ([(5,'0.008411','0.009805','0.045452','0.024995'),(22,'0.001622','0.003016','0.012699','0.009315'),(63,'-0.000793','-0.000690','-0.001890','0.000224')] if b=='full' else [(5,'0.006774','0.006491','0.014080','0.009441'),(22,'0.003661','0.003378','-0.001380','0.006099'),(63,'0.001035','0.000391','-0.000097','0.000254')]):
   x=v.loc[b,y,22,k];z=t.loc[b,y,22,k]
   for val,lit in [(x.model-x.diagonal,ct),(x.model-x.unbounded,cv),(z.new5-z.a5,c5),(z.new22-z.a22,c22)]:claim(val,lit)
  z=t.loc[b,y,22,63];assert z.moment5>0 and z.moment22>0 and z.p5<z.t5 and z.p22<z.t22 and z.new22>z.a22
  claim(z.worst,'0.005393' if b=='full' else '0.006853')
  z=t.loc[b,y,22,5];assert z.moment5<0 and z.moment22<0
 z=t.loc['T2019','2018',22,22];assert z.moment5>0 and z.moment22<0
 adm=pd.read_csv(P/'ADMISSION_588.csv');assert not adm.passed.any() and adm.full_quarters.max()==adm.T2019_quarters.max()==0
 rz={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,587,588)}
 def score(n,p,h,k=22):return rz[n].loc[p,h,f'H{n}_P{k}']
 for per,lit in [('T2019','-0.005626'),('full','0.014199'),('full_bez2022','0.003018')]:
  z=score(588,per,22)-score(587,per,22);assert np.sign(z)==np.sign(float(lit));claim(abs(z),lit.lstrip('-'))
 delta=pd.read_csv(R/'deep_588/DELTA_GROUPS.csv',dtype={'key':str},float_precision='round_trip');delta=delta[delta.rule.eq('H588_P22')&delta.h.eq(22)]
 for per,axis,n in [('T2019','month',7),('T2019','ticker',8),('full','year',3),('full','ticker',4)]:assert delta[delta.period.eq(per)&delta.axis.eq(axis)].dq.lt(0).sum()==n
 for per,ax,key,lit in [('T2019','month','2019-04','-0.003975'),('T2019','month','2019-06','0.002025'),('T2019','ticker','IRAO','-0.003040'),('T2019','ticker','PHOR','0.001079'),('full','shock','many','0.026143'),('full','shock','rest','-0.023956')]:claim(delta[delta.period.eq(per)&delta.axis.eq(ax)&delta.key.eq(key)].dq.item(),lit)
 summary=read(R/'deep_588/SUMMARY.csv',['rule','period','h']);x=summary.loc['H588_P22','full',22];test=summary.loc['H588_P22','T2019',22]
 claim(x.dq,'0.00609');claim(test.dq,'0.00639');claim(score(588,'full_bez2022',22),'0.506874');claim(score(152,'full_bez2022',22),'0.501325')
 dividend=read(R/'deep_588/DIVIDEND.csv',['period','h','rule','positive']);claim(dividend.loc['full',22,'H588_P22',1].dq,'-0.000007');claim(dividend.loc['T2019',22,'H588_P22',1].dq,'0.000046')
 claim((x.rmse-x.rmse0)*10000,'0.01037');claim((x.mae-x.mae0)*10000,'0.03501');claim(x['mean']/x.mean0,'0.97950');claim(x.lrv/x.lrv0,'0.99035');assert x['mean']/x.mean0<x.lrv/x.lrv0
 groups=pd.read_csv(R/'deep_588/GROUPS.csv',dtype={'key':str});g=groups[groups.rule.eq('H588_P22')&groups.h.eq(22)&groups.period.eq('full')&groups.axis.eq('year')];assert g.dq.gt(0).sum()==8
 dm=read(P/'SUMMARY_588.csv',['rule','period','h']).loc['H588_P22','full',22];claim(dm.p2,'0.204135');claim(dm.p2_hln,'0.20848');claim(dm.p_boot,'0.0889')
 for k in (5,22):
  for h,goal in [(1,.292),(5,.469),(22,.678)]:assert score(588,'full',h,k)<=goal
 for per,best in [('full',{1:.3598,5:.6255,22:.8010}),('T2019',{1:.2676,5:.3711,22:.3969})]:
  for h,b in best.items():assert score(588,per,h,63)<b
 claim(score(588,'T2019',22,63),'0.392232');assert score(588,'T2019',22,63)>score(152,'T2019',22) and score(588,'T2019',22,63)>.310
 print('PASS588 ANALIZ all registered counts, signs, rounded figures, relative DM scales, component comparison and transfer limits')
if __name__=='__main__':run()
