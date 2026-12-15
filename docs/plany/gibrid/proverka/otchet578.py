"""K581 published numerical claims; JOINT requires separate prior-archive release."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
def main(joint_approved):
 text=(R/'deep_578/ANALIZ.md').read_text().replace('−','-')
 def token(v,s):
  assert s.replace('.',',') in text,(s,'claim absent')
  assert f'{v:.{len(s.split(".")[1])}f}'==s,(v,s)
 read=lambda file,key:pd.read_csv(file,float_precision='round_trip').set_index(key).sort_index()
 co=pd.read_csv(P/'early_578/coef.csv',float_precision='round_trip')
 for cut,low,high,total in [('2016-01-01',167,195,3285),('2018-01-01',550,578,9796)]:
  z=co[(co.cut==cut)&(co.h==22)&(co.k==5)&(co.model=='P')]
  n=z.b0+z.b1;assert len(z)==17 and n.min()==low and n.max()==high and n.sum()==total
 v=read(P/'early_578/validation.csv',['branch','block','h','k']);parts=read(P/'early_578/decomposition.csv',['branch','h','rule'])
 for branch,year,signs,gain,delta5,delta22,delta63,person,baseperson in [('full','2016',0,'0.000927','-0.000944','0.000715','0.000909','0.240547','0.237905'),('T2019','2018',4,'0.001195','0.000558','-0.001972','0.001694','0.251541','0.250613')]:
  z=co[(co.cut==('2016-01-01' if branch=='full' else '2018-01-01'))&(co.h==22)&(co.k==5)&(co.model=='P')]
  assert (z.b5>0).sum()==signs
  a=v.loc[(branch,year,22,5)];token(a.v0-a.model,gain)
  for k,s in [(5,delta5),(22,delta22),(63,delta63)]:
   a=v.loc[(branch,year,22,k)];token(a.model-a.diagonal,s)
   assert parts.loc[(branch,22,f'P{k}'),'personal']>parts.loc[(branch,22,'I'),'personal']
  token(parts.loc[(branch,22,'P5'),'personal'],person);token(parts.loc[(branch,22,'I'),'personal'],baseperson)
 gate=pd.read_csv(P/'ADMISSION_578.csv');assert not gate.passed.any() and gate.full_quarters.max()==0 and gate.T2019_quarters.max()==1
 print('PASS early numerical claims, signs, support and personal loss',flush=True)
 scores={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,577,578)}
 token(scores[577]['T2019',22,'H577_P22']-scores[578]['T2019',22,'H578_P22'],'0.001015')
 token(scores[578]['full',22,'H578_P22']-scores[577]['full',22,'H577_P22'],'0.002218')
 d=pd.read_csv(R/'deep_578/DELTA_GROUPS.csv',dtype={'key':str});d=d[(d.rule=='H578_P22')&(d.h==22)]
 for period,axis,count in [('T2019','month',8),('T2019','ticker',7),('full','ticker',1),('full','year',4),('full','month',45)]:assert d[(d.period==period)&(d.axis==axis)].dq.lt(0).sum()==count
 f=d[(d.period=='full')&(d.axis=='ticker')];assert list(f.loc[f.dq<0,'key'])==['LSRG']
 for key,s in [('2019-12','-0.000779'),('MTLR','-0.000744'),('2019-03','0.000295'),('LSRG','0.000261')]:token(d[(d.period=='T2019')&(d.key==key)].dq.item(),s)
 token(d[(d.period=='full')&(d.key=='2022')].dq.item(),'0.001246')
 summary=read(R/'deep_578/SUMMARY.csv',['rule','period','h']);token(summary.loc[('H578_P22','T2019',22),'dq'],'0.01297')
 token(-summary.loc[('H578_P22','full',22),'dq'],'0.00676')
 g=pd.read_csv(R/'deep_578/GROUPS.csv',dtype={'key':str});g=g[(g.rule=='H578_P22')&(g.h==22)&(g.period=='T2019')]
 assert g[g.axis=='month'].dq.lt(0).sum()==3 and g[g.axis=='ticker'].dq.lt(0).sum()==5
 token(scores[578]['full_bez2022',22,'H578_P22'],'0.504130');token(scores[152]['full_bez2022',22,'H152_P22'],'0.501325')
 a=summary.loc[('H578_P22','full',22)];token((a.rmse-a.rmse0)*10000,'3.22803');token((a.mae-a.mae0)*10000,'1.51378')
 token(a['mean']/a.mean0,'1.02276');token(a.lrv/a.lrv0,'1.18985')
 dm=read(P/'SUMMARY_578.csv',['rule','period','h']).loc[('H578_P22','full',22)]
 token(dm.p2,'0.226399');token(dm.p2_hln,'0.230845');token(dm.p_boot,'0.1082')
 goals={('full',1):.292,('full',5):.469,('full',22):.678,('T2019',1):.207,('T2019',5):.293,('T2019',22):.310}
 assert sum(scores[578][period,h,'H578_P22']<=goal for (period,h),goal in goals.items())==2
 print('PASS evaluation numerical claims, groups, DM and rounding',flush=True)
 if not joint_approved:
  print('JOINT PENDING: no JOINT data opened',flush=True);return
 j=read(R/'deep_578/JOINT.csv',['k','period','h']).loc[(22,'T2019',22)]
 for col,s in [('c12','0.9966'),('c13','0.9454'),('c23','0.9441')]:token(j[col],s)
 oracle_loss=scores[152]['T2019',22,'H152_P22']-j.oracle
 token(oracle_loss,'0.368836');assert oracle_loss>.310
 print('PASS JOINT numerical claims after archive577 release',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive577-approved',action='store_true');main(p.parse_args().archive577_approved)
