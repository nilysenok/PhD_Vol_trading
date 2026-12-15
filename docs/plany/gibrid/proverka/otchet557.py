"""Verify already published ANALIZ claims without new cuts or model assessments."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];text=(ROOT/'deep_557/ANALIZ.md').read_text().replace('−','-')
def token(x,n=6):
 value=f'{x:.{n}f}'.replace('.',',');assert value in text,(value,n)
def read(n,name):return pd.read_csv(ROOT/f'deep_{n}/{name}.csv',dtype={'key':str},float_precision='round_trip')
cal=pd.read_csv(ROOT/'proverka/early_557/calendar.csv',float_precision='round_trip');mech=pd.read_csv(ROOT/'proverka/MECHANISM_557.csv',float_precision='round_trip').set_index(['branch','h']);v=pd.read_csv(ROOT/'proverka/early_557/validation.csv',dtype={'block':str},float_precision='round_trip')
for branch,fx in [('full',904),('T2019',889)]:
 q=cal[cal.branch.eq(branch)&cal.h.eq(22)];token(q.brier_p.mean());token(q.brier_q.mean());assert q.false.sum()==fx and q.qx.sum()==q.px.sum()==0 and mech.loc[(branch,22),'months']==0
assert cal[cal.branch.eq('full')&cal.h.eq(1)].brier_q.eq(0).all()
for h in (1,5):
 assert mech.loc[('full',h),'months']==12 and mech.loc[('full',h),'economic']
 assert mech.loc[('T2019',h),'months']==11 and mech.loc[('T2019',h),'uc']>0 and mech.loc[('T2019',h),'ec']<0 and mech.loc[('T2019',h),'reverse']<0
z=mech.loc[('T2019',1)];token(z.uc);token(-z.ec)
q=v[v.block.eq('2016')];assert len(q)==9 and q.model.gt(q.control).all() and q.model.gt(q.diagonal).all()
q=v[v.branch.eq('T2019')&~v.block.eq('2018')&v.h.eq(1)&v.k.eq(5)];wins=q.model.lt(q.control)&q.model.lt(q.diagonal)&q.model.lt(q.unbounded);assert wins.sum()==3 and len(q)==12
q=v[v.h.eq(22)&v.k.eq(63)&v.block.isin(['2016','2018'])].set_index('block');assert q.loc['2016','model']<q.loc['2016','v0'] and q.loc['2018','model']>q.loc['2018','v0']
z=read(557,'DELTA_GROUPS');z=z[z.rule.eq('H557_P22')];total=z[z.axis.eq('year')].groupby(['period','h']).dq.sum()
for p,h,sign in [('full',22,-1),('full',5,-1),('full',1,1),('T2019',1,-1),('T2019',5,1),('T2019',22,-1)]:token(sign*total.loc[(p,h)])
score=pd.read_csv(ROOT/'krug_557/REZ.csv').set_index(['period','h','pravilo']);old=pd.read_csv(ROOT/'krug_556/REZ.csv').set_index(['period','h','pravilo'])
ex={h:score.loc[('full_bez2022',h,'H557_P22'),'m17']-old.loc[('full_bez2022',h,'H556_P22'),'m17'] for h in (5,22)}
for h in (5,22):assert ex[h]>0
q=z[z.h.eq(22)&z.period.eq('full')&z.axis.eq('year')].set_index('key');token(q.loc['2022','dq']);token(ex[22])
for p,counts in [('full',dict(month=52,ticker=10,state=3)),('T2019',dict(month=4,ticker=6,state=4))]:
 q=z[z.h.eq(22)&z.period.eq(p)]
 for axis,n in counts.items():assert q[q.axis.eq(axis)].dq.lt(0).sum()==n
q=z[z.h.eq(22)&z.period.eq('T2019')&z.axis.eq('shock')].set_index('key');token(q.loc[q.index!='rest','dq'].sum());token(q.loc['rest','dq'])
g=read(557,'GROUPS');g=g[g.rule.eq('H557_P22')&g.h.eq(22)&g.period.eq('T2019')&g.axis.eq('shock')];assert g.n.sum()==4284 and g.loc[g.key.ne('rest'),'n'].sum()==114 and g.loc[g.key.eq('rest'),'n'].item()==4170
q=z[z.h.eq(22)&z.period.eq('T2019')&z.axis.eq('month')].set_index('key');assert q.dq.idxmin()=='2019-12' and q.dq.idxmax()=='2019-01';token(q.loc['2019-12','dq'])
q=z[z.h.eq(22)&z.period.eq('T2019')&z.axis.eq('ticker')].set_index('key');assert q.dq.idxmin()=='MTLR' and q.dq.idxmax()=='SBER'
s=read(557,'SUMMARY').set_index(['rule','period','h']);q=s.loc[('H557_P22','full',22)];assert q.fixed==185 and q.new==62;token(q.gain);token(q.harm);token((q.rmse-q.rmse0)*1e4,3);token((q.mae-q.mae0)*1e4,3)
token(-100*(q['mean']/q.mean0-1),1);token(100*(q.lrv/q.lrv0-1),1)
dm=pd.read_csv(ROOT/'krug_557/ZNACH.csv').set_index(['period','h','pravilo']);d0=pd.read_csv(ROOT/'g006/significance/r557/summary.csv').set_index(['period','h','rule']);token(dm.loc[('full',22,'H557_P22'),'p2']);token(dm.loc[('full',22,'H557_P22'),'p2_hln']);token(d0.loc[('full',22,'H557_P22'),'p_boot'],4)
q=s.loc[('H557_P22','T2019',22)];token((q.rmse-q.rmse0)*1e4,5);token((q.mae-q.mae0)*1e4,5)
print('PASS557 published ANALIZ all early/calendar/mechanism,DELTA_GROUPS,DEEP,D0 and DM claims; no new cuts')
