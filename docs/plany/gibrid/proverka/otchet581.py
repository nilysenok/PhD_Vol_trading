"""K584 numerical claims; no new model evaluations; JOINT580 is diagnostic."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
def main():
 text=(R/'deep_581/ANALIZ.md').read_text().replace('−','-');decision=(R/'early_581/DECISION.md').read_text().replace('−','-')
 def token(v,s,where=text):
  assert s.replace('.',',') in where,(s,'claim absent')
  assert f'{v:.{len(s.split(".")[1])}f}'==s,(v,s)
 read=lambda file,key:pd.read_csv(file,float_precision='round_trip').set_index(key).sort_index()
 co=pd.read_csv(P/'early_581/coef.csv',float_precision='round_trip')
 for cut,masslo,masshi,limits in [('2016-01-01','5.147','6.535',{5:('-0.023005','0.019279'),22:('0.003606','0.004689'),63:('-0.014737','0.026484')}),('2018-01-01','15.000','16.388',{5:('-0.035450','0.022778'),22:('-0.004338','0.004778'),63:('-0.029119','0.016988')})]:
  z=co[(co.cut==cut)&(co.h==22)&(co.k==5)&(co.model=='P')];assert len(z)==17
  token((z.b3+z.b4).min(),masslo);token((z.b3+z.b4).max(),masshi)
  for k,(lo,hi) in limits.items():
   z=co[(co.cut==cut)&(co.h==22)&(co.k==k)&(co.model=='P')]
   token(z.b10.min(),lo,decision);token(z.b10.max(),hi,decision)
   if k==22:token(z.b10.min(),lo);token(z.b10.max(),hi)
 v=read(P/'early_581/validation.csv',['branch','block','h','k'])
 for branch,year,dF,dT,dV in [('full','2016','-0.000061','-0.000099','-0.000004'),('T2019','2018','0.000113','0.000242','0.000034')]:
  z=v.loc[(branch,year,22,5)];token(z.model-z.v0,dF);token(z.model-z.diagonal,dT)
  z=v.loc[(branch,year,22,22)];token(z.model-z.unbounded,dV)
  z=v.loc[(branch,year,22,63)];token(z.model-z.diagonal,'0.000039')
 gate=pd.read_csv(P/'ADMISSION_581.csv');assert not gate.passed.any() and gate.full_quarters.max()==1 and gate.T2019_quarters.max()==2
 # Both historical comparators are required in each joint win by compare581.
 print('PASS early text, mass, theta ranges and full gate',flush=True)
 scores={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,580,581)}
 token(scores[580]['T2019',22,'H580_P22']-scores[581]['T2019',22,'H581_P22'],'0.000652')
 token(scores[580]['full',22,'H580_P22']-scores[581]['full',22,'H581_P22'],'0.000875')
 token(scores[581]['full_bez2022',22,'H581_P22']-scores[580]['full_bez2022',22,'H580_P22'],'0.000005')
 d=pd.read_csv(R/'deep_581/DELTA_GROUPS.csv',dtype={'key':str});d=d[(d.rule=='H581_P22')&(d.h==22)]
 for period,axis,count in [('T2019','ticker',7),('T2019','month',4),('full','ticker',13),('full','year',5)]:assert d[(d.period==period)&(d.axis==axis)].dq.lt(0).sum()==count
 for key,s in [('IRAO','-0.000681'),('2019-05','-0.000945'),('PHOR','0.000277'),('2019-01','0.000687'),('few','-0.001448'),('rest','0.001919')]:token(d[(d.period=='T2019')&(d.key==key)].dq.item(),s)
 summary=read(R/'deep_581/SUMMARY.csv',['rule','period','h']);token(summary.loc[('H581_P22','T2019',22),'dq'],'0.01393')
 token(-summary.loc[('H581_P22','full',22),'dq'],'0.00895')
 g=pd.read_csv(R/'deep_581/GROUPS.csv',dtype={'key':str});g=g[(g.rule=='H581_P22')&(g.h==22)&(g.period=='T2019')]
 assert g[g.axis=='ticker'].dq.lt(0).sum()==5 and g[g.axis=='month'].dq.lt(0).sum()==3
 token(scores[581]['full_bez2022',22,'H581_P22'],'0.503053');token(scores[152]['full_bez2022',22,'H152_P22'],'0.501325')
 z=summary.loc[('H581_P22','full',22)];token((z.rmse-z.rmse0)*10000,'2.70096');token((z.mae-z.mae0)*10000,'1.43085')
 token(z['mean']/z.mean0,'1.03011');token(z.lrv/z.lrv0,'1.19304')
 dm=read(P/'SUMMARY_581.csv',['rule','period','h']).loc[('H581_P22','full',22)]
 token(dm.p2,'0.223700');token(dm.p2_hln,'0.228134');token(dm.p_boot,'0.1061')
 goals={('full',1):.292,('full',5):.469,('full',22):.678,('T2019',1):.207,('T2019',5):.293,('T2019',22):.310}
 for k in (5,22,63):
  hits={key for key,goal in goals.items() if scores[581][key[0],key[1],f'H581_P{k}']<=goal}
  assert hits=={('full',5),('full',22)}
 assert (R/'g006/knowledge/BOUNDARY580.md').exists()
 j=read(R/'deep_581/JOINT.csv',['k','period','h']).loc[(22,'T2019',22)]
 for col,s in [('c12','0.9964'),('c13','0.9619'),('c23','0.9671')]:token(j[col],s)
 token(scores[152]['T2019',22,'H152_P22']-j.oracle,'0.368843')
 print('PASS evaluation text, DM, JOINT including diagnostic580 and rounding',flush=True)
if __name__=='__main__':main()
