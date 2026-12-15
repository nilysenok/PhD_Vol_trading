"""Independent K582 published numerical prose, no extra diagnostics."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
def main():
 text=(R/'deep_579/ANALIZ.md').read_text().replace('−','-')
 def token(v,s):
  assert s.replace('.',',') in text,(s,'claim absent')
  assert f'{v:.{len(s.split(".")[1])}f}'==s,(v,s)
 read=lambda file,key:pd.read_csv(file,float_precision='round_trip').set_index(key).sort_index()
 co=pd.read_csv(P/'early_579/coef.csv',float_precision='round_trip')
 for cut,total,minimum in [('2016-01-01',3347,1),('2018-01-01',11286,3)]:
  z=co[(co.cut==cut)&(co.h==22)&(co.k==5)&co.model.eq('P')];cells=z[['b0','b1','b2','b3']]
  assert len(z)==17 and cells.sum().sum()==total and cells.min().min()==minimum and (cells>0).all().all()
  assert str(total) in text
 v=read(P/'early_579/validation.csv',['branch','block','h','k']);parts=read(P/'early_579/decomposition.csv',['branch','h','rule'])
 a=v.loc[('full','2016',22,5)]
 token(a.model-a.v0,'-0.028404');token(a.unbounded-a.v0,'-0.028973');token(a.diagonal-a.v0,'-0.029568')
 yr=v.xs(('full','2016'),level=['branch','block']);assert yr.model.gt(yr.diagonal).all()
 a=v.loc[('T2019','2018',22,5)];token(a.diagonal-a.model,'0.001340');token(a.unbounded-a.model,'0.000406')
 a=v.loc[('T2019','2018',22,22)];token(a.diagonal-a.model,'0.000105');token(a.model-a.unbounded,'0.000828')
 a=v.loc[('T2019','2018',22,63)];assert a.model>a.diagonal and a.model>a.unbounded
 for branch,new,old in [('full','0.234834','0.237905'),('T2019','0.249908','0.250613')]:
  token(parts.loc[(branch,22,'P5'),'personal'],new);token(parts.loc[(branch,22,'I'),'personal'],old)
 gate=pd.read_csv(P/'ADMISSION_579.csv');assert not gate.passed.any() and gate.full_quarters.max()==0 and gate.T2019_quarters.max()==1
 print('PASS early numerical prose and limits',flush=True)
 scores={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,578,579)}
 token(scores[578]['full',22,'H578_P22']-scores[579]['full',22,'H579_P22'],'0.000948')
 token(scores[578]['full_bez2022',22,'H578_P22']-scores[579]['full_bez2022',22,'H579_P22'],'0.000906')
 token(scores[579]['T2019',22,'H579_P22']-scores[578]['T2019',22,'H578_P22'],'0.001969')
 d=pd.read_csv(R/'deep_579/DELTA_GROUPS.csv',dtype={'key':str});d=d[d.rule.eq('H579_P22')&d.h.eq(22)]
 for period,axis,count in [('full','ticker',13),('full','month',70),('full','year',7),('T2019','ticker',9),('T2019','month',7)]:assert d[d.period.eq(period)&d.axis.eq(axis)].dq.lt(0).sum()==count,(period,axis)
 z=d[d.period.eq('full')&d.axis.eq('shock')].set_index('key');token(z.loc['rest','dq'],'-0.002735');assert z.drop(index='rest').dq.sum()>0
 for key,s in [('2019-12','0.001802'),('IRAO','0.001132')]:token(d[d.period.eq('T2019')&d.key.eq(key)].dq.item(),s)
 assert d[d.period.eq('T2019')&d.axis.eq('state')].dq.gt(0).sum()==6
 summary=read(R/'deep_579/SUMMARY.csv',['rule','period','h']);token(summary.loc[('H579_P22','T2019',22),'dq'],'0.01494');token(-summary.loc[('H579_P22','full',22),'dq'],'0.00771')
 groups=pd.read_csv(R/'deep_579/GROUPS.csv',dtype={'key':str});g=groups[groups.rule.eq('H579_P22')&groups.h.eq(22)]
 assert g[g.period.eq('T2019')&g.axis.eq('ticker')].dq.lt(0).sum()==4
 yy=g[g.period.eq('full')&g.axis.eq('year')].set_index('key');assert yy.dq.idxmin()=='2022'
 token(scores[579]['full_bez2022',22,'H579_P22'],'0.503224');token(scores[152]['full_bez2022',22,'H152_P22'],'0.501325')
 a=summary.loc[('H579_P22','full',22)];token((a.rmse-a.rmse0)*10000,'2.73281');token((a.mae-a.mae0)*10000,'1.41345');token(a['mean']/a.mean0,'1.02595');token(a.lrv/a.lrv0,'1.18736')
 dm=read(P/'SUMMARY_579.csv',['rule','period','h']).loc[('H579_P22','full',22)];token(dm.p2,'0.224468');token(dm.p2_hln,'0.228906');token(dm.p_boot,'0.1065')
 goals={('full',1):.292,('full',5):.469,('full',22):.678,('T2019',1):.207,('T2019',5):.293,('T2019',22):.310}
 assert sum(scores[579][period,h,'H579_P22']<=goal for (period,h),goal in goals.items())==2
 print('PASS evaluation numerical prose, groups, DM and rounding; no JOINT required by K582',flush=True)
if __name__=='__main__':main()
