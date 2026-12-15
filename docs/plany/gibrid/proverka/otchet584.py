"""Independent K587 published numerical prose, no extra diagnostics."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
def main():
 text=(R/'deep_584/ANALIZ.md').read_text().replace('−','-')
 def token(v,s):
  assert s.replace('.',',') in text,(s,'claim absent')
  assert f'{v:.{len(s.split(".")[1])}f}'==s,(v,s)
 read=lambda file,key:pd.read_csv(file,float_precision='round_trip').set_index(key).sort_index()
 val=read(P/'early_584/validation.csv',['branch','block','h','k'])
 for b,y in [('full','2016'),('T2019','2018')]:
  r=val.loc[b,y,22]
  for k in (5,22,63):token(r.model.loc[k]-r.diagonal.loc[k],f'{r.model.loc[k]-r.diagonal.loc[k]:.6f}')
 scores={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,583,584)}
 token(scores[584]['full',22,'H584_P22']-scores[583]['full',22,'H583_P22'],'0.001143')
 token(scores[583]['T2019',22,'H583_P22']-scores[584]['T2019',22,'H584_P22'],'0.001362')
 token(scores[584]['T2019',5,'H584_P5']-scores[583]['T2019',5,'H583_P22'],'0.002516')
 for p in ('T2019','full'):assert scores[584][p,22,'H584_P5']<scores[583][p,22,'H583_P22']
 d=pd.read_csv(R/'deep_584/DELTA_GROUPS.csv',dtype={'key':str});d=d[d.rule.eq('H584_P22')&d.h.eq(22)]
 for p,ax,n in [('full','ticker',5),('full','year',3),('T2019','ticker',7),('T2019','month',5)]:
  assert d[d.period.eq(p)&d.axis.eq(ax)].dq.lt(0).sum()==n,(p,ax)
 for key,s in [('2022','0.000822'),('2019-12','-0.001121'),('MTLR','-0.001138'),('rest','0.000252'),('single','-0.001104')]:
  token(d[d.period.eq('full' if key=='2022' else 'T2019')&d.key.eq(key)].dq.item(),s)
 summary=read(R/'deep_584/SUMMARY.csv',['rule','period','h']);token(summary.loc[('H584_P22','T2019',22),'dq'],'0.01421');token(-summary.loc[('H584_P22','full',22),'dq'],'0.00935')
 token(scores[584]['full_bez2022',22,'H584_P22'],'0.503715');token(scores[152]['full_bez2022',22,'H152_P22'],'0.501325')
 a=summary.loc[('H584_P22','full',22)];token((a.rmse-a.rmse0)*10000,'1.94283');token((a.mae-a.mae0)*10000,'1.27846');token(a['mean']/a.mean0,'1.03146');token(a.lrv/a.lrv0,'1.19837')
 dm=read(P/'SUMMARY_584.csv',['rule','period','h']).loc[('H584_P22','full',22)];token(dm.p2,'0.224125');token(dm.p2_hln,'0.228561');token(dm.p_boot,'0.1046')
 joint=read(R/'deep_584/JOINT.csv',['period','h','k']).loc['T2019',22]
 cor=joint.loc[22,['c12','c13','c23']]
 token(cor.min(),'0.8897');token(cor.max(),'0.9584')
 for k,mm in [(5,'0.366770'),(22,'0.366879'),(63,'0.366240')]:
  bound=scores[152]['T2019',22,'H152_P22']-joint.loc[k,'oracle']
  token(bound,mm);assert bound>0.366
  assert all(scores[584]['full',h,f'H584_P{k}']<=goal for h,goal in ((1,.300),(5,.600),(22,.700)))
  for p,goals in [('full',[.292,.469,.678]),('T2019',[.207,.293,.310])]:
   for h,goal in zip((1,5,22),goals):assert (scores[584][p,h,f'H584_P{k}']<=goal)==(p=='full' and h!=1)
 print('PASS 584 prose, DEEP, D0, H583_P22, targets, controls, JOINT')
if __name__=='__main__':main()
