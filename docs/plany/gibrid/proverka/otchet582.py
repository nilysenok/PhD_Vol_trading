"""Independent K585 published numerical prose, no extra diagnostics."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
def main():
 text=(R/'deep_582/ANALIZ.md').read_text().replace('−','-')
 def token(v,s):
  assert s.replace('.',',') in text,(s,'claim absent')
  assert f'{v:.{len(s.split(".")[1])}f}'==s,(v,s)
 read=lambda file,key:pd.read_csv(file,float_precision='round_trip').set_index(key).sort_index()
 val=read(P/'early_582/validation.csv',['branch','block','h','k'])
 diff=pd.read_csv(P/'DIFF580_582.csv')
 assert len(diff)==459 and diff.n.sum()==752043 and diff.changed.sum()==2202
 assert (diff.groupby('ticker').changed.sum()>0).sum()==17
 token(diff.max_abs.max(),'0.000637519')
 for p in ['full','extended','T2019']:
  assert list(diff[diff.period.eq(p)].groupby('h').changed.sum())==([0]*3 if p=='T2019' else [363,369,369])
 for b,y,c,d in [('full','2016','-0.0000290',['0.000321','-0.000326']),('T2019','2018','-0.0000066',['0.000096','0.000109'])]:
  r=val.loc[b,y,22];q=read(P/'early_582/interaction.csv','year').loc[int(y)]
  for f in ('n','active'):assert str(int(q[f])) in text
  token(q.cross,c);token(abs(r.model.loc[5]-r.unbounded.loc[5]),d[0]);token(r.model.loc[63]-r.unbounded.loc[63],d[1])
  assert (r.model.loc[5]-r.unbounded.loc[5])*(r.model.loc[22]-r.unbounded.loc[22])<0
  if y=='2016':assert (r.v0-r.unbounded).min()>(r.model-r.unbounded).abs().max()
 scores={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,580,581,582)}
 token(scores[582]['full',22,'H582_P22'],'0.596224')
 token(scores[580]['full',22,'H580_P22'],'0.596229')
 for p,diff in [('full','0.000870'),('T2019','0.000652')]:
  token(scores[582][p,22,'H582_P22']-scores[581][p,22,'H581_P22'],diff)
 d=pd.read_csv(R/'deep_582/DELTA_GROUPS.csv',dtype={'key':str});d=d[d.rule.eq('H582_P22')&d.h.eq(22)]
 for p,ax,n in [('full','ticker',4),('full','month',63),('T2019','ticker',10),('T2019','month',8)]:
  assert d[d.period.eq(p)&d.axis.eq(ax)].dq.lt(0).sum()==n,(p,ax)
 for key,s in [('2022','0.000875'),('2019-05','0.000945'),('2019-01','-0.000687'),('rest','-0.001919'),('few','0.001448')]:
  token(d[d.period.eq('full' if key=='2022' else 'T2019')&d.key.eq(key)].dq.item(),s)
 m=d[d.period.eq('T2019')&d.axis.eq('month')].set_index('key')
 assert m.dq.idxmax()=='2019-05' and m.dq.idxmin()=='2019-01'
 summary=read(R/'deep_582/SUMMARY.csv',['rule','period','h']);token(summary.loc[('H582_P22','T2019',22),'dq'],'0.01459');token(summary.loc[('H582_P22','full',22),'dq'],'-0.00808')
 groups=pd.read_csv(R/'deep_582/GROUPS.csv',dtype={'key':str});g=groups[groups.rule.eq('H582_P22')&groups.h.eq(22)]
 for ax in ('ticker','month'):assert g[g.period.eq('T2019')&g.axis.eq(ax)].dq.lt(0).sum()==4
 assert scores[582]['full_bez2022',22,'H582_P22']>scores[152]['full_bez2022',22,'H152_P22']
 a=summary.loc[('H582_P22','full',22)];token((a.rmse-a.rmse0)*10000,'2.71713');token((a.mae-a.mae0)*10000,'1.40893');token(a['mean']/a.mean0,'1.02718');token(a.lrv/a.lrv0,'1.18795')
 dm=read(P/'SUMMARY_582.csv',['rule','period','h']).loc[('H582_P22','full',22)];token(dm.p2,'0.224029');token(dm.p2_hln,'0.228465');token(dm.p_boot,'0.1062')
 for k in (5,22,63):
  for p,goals in [('full',[.292,.469,.678]),('T2019',[.207,.293,.310])]:
   for h,goal in zip((1,5,22),goals):assert (scores[582][p,h,f'H582_P{k}']<=goal)==(p=='full' and h!=1)
 print('PASS 582 prose, DEEP, D0, H581_P22, targets, controls, coverage, DIFF580')
if __name__=='__main__':main()
