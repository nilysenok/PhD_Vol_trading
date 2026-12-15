"""Independent K583 published numerical prose, no extra diagnostics."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
def main():
 text=(R/'deep_580/ANALIZ.md').read_text().replace('−','-')
 def token(v,s):
  assert s.replace('.',',') in text,(s,'claim absent')
  assert f'{v:.{len(s.split(".")[1])}f}'==s,(v,s)
 read=lambda file,key:pd.read_csv(file,float_precision='round_trip').set_index(key).sort_index()
 val=read(P/'early_580/validation.csv',['branch','block','h','k'])
 for b,y,u,g,c,d in [('full','2016','0.352302','0.352884','-0.000029',['-0.000321','0.000932','-0.000326']),('T2019','2018','0.482274','0.482187','-0.000007',['0.000096','-0.000177','0.000109'])]:
  r=val.loc[b,y,22];q=read(P/'early_580/interaction.csv','year').loc[int(y)]
  for f in ('n','active'):assert str(int(q[f])) in text
  token(r.unbounded.iloc[0],u);token(r.diagonal.iloc[0],g);token(q.cross,c)
  assert q.identity_max<1e-13
  for k,change in zip((5,22,63),d):token(r.model.loc[k]-r.unbounded.loc[k],change)
 assert not pd.read_csv(P/'ADMISSION_580.csv').all_positive_gate.any()
 scores={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,579,580)}
 for p,h,diff in [('full',22,'0.000361'),('T2019',22,'0.000357'),('full_bez2022',22,'0.000176'),('T2019',1,'0.000190'),('T2019',5,'0.000442')]:
  token((1 if h==22 else -1)*(scores[579][p,h,'H579_P22']-scores[580][p,h,'H580_P22']),diff)
 d=pd.read_csv(R/'deep_580/DELTA_GROUPS.csv',dtype={'key':str});d=d[d.rule.eq('H580_P22')&d.h.eq(22)]
 for p,ax,n in [('full','ticker',15),('full','year',6),('full','month',65),('T2019','ticker',14),('T2019','month',6),('T2019','state',5),('T2019','shock',3)]:
  assert d[d.period.eq(p)&d.axis.eq(ax)].dq.lt(0).sum()==n,(p,ax)
 for key,s in [('2022','-0.000202'),('2019-12','-0.000209'),('LSRG','-0.000110')]:
  token(d[d.period.eq('full' if key=='2022' else 'T2019')&d.key.eq(key)].dq.item(),s)
 summary=read(R/'deep_580/SUMMARY.csv',['rule','period','h']);token(summary.loc[('H580_P22','T2019',22),'dq'],'0.01459');token(-summary.loc[('H580_P22','full',22),'dq'],'0.00807')
 groups=pd.read_csv(R/'deep_580/GROUPS.csv',dtype={'key':str});g=groups[groups.rule.eq('H580_P22')&groups.h.eq(22)]
 assert g[g.period.eq('T2019')&g.axis.eq('ticker')].dq.lt(0).sum()==4
 assert g[g.period.eq('full')&g.axis.eq('year')].set_index('key').dq.idxmin()=='2022'
 token(scores[580]['full_bez2022',22,'H580_P22'],'0.503048');token(scores[152]['full_bez2022',22,'H152_P22'],'0.501325')
 a=summary.loc[('H580_P22','full',22)];token((a.rmse-a.rmse0)*10000,'2.71774');token((a.mae-a.mae0)*10000,'1.40935');token(a['mean']/a.mean0,'1.02717');token(a.lrv/a.lrv0,'1.18795')
 dm=read(P/'SUMMARY_580.csv',['rule','period','h']).loc[('H580_P22','full',22)];token(dm.p2,'0.224037');token(dm.p2_hln,'0.228472');token(dm.p_boot,'0.1062')
 for k in (5,22,63):
  for p,goals in [('full',[.292,.469,.678]),('T2019',[.207,.293,.310])]:
   for h,goal in zip((1,5,22),goals):assert (scores[580][p,h,f'H580_P{k}']<=goal)==(p=='full' and h!=1)
 print('PASS 580 text, DEEP, D0, H579_P22, targets, controls, early coverage')
if __name__=='__main__':main()
