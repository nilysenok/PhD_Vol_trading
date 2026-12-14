"""Verify already published ANALIZ claims; no new diagnostic cuts."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_553/ANALIZ.md').read_text().replace('−','-')
def read(n,name):return pd.read_csv(ROOT/f'deep_{n}/{name}.csv',dtype={'key':str},float_precision='round_trip')
def token(x,precision=6):
 value=f'{x:.{precision}f}'.replace('.',',');assert value in text,(value,precision)
p=pd.read_csv(ROOT/'proverka/early_553/phase.csv',float_precision='round_trip').set_index(['branch','h'])
d=pd.read_csv(ROOT/'proverka/early_553/diagnostics.csv',float_precision='round_trip')
v=pd.read_csv(ROOT/'proverka/early_553/validation.csv',dtype={'block':str},float_precision='round_trip')
c=pd.read_csv(ROOT/'proverka/early_553/decomposition.csv',float_precision='round_trip').set_index(['branch','h','rule'])
for branch,grid,unstable in [('full',3229,210),('T2019',3599,208)]:
 assert p.loc[(branch,22),'grid']==grid and p.loc[(branch,22),'unstable']==unstable
 token(abs(p.loc[(branch,22),'regret']));assert p.loc[(branch,22),'stable_regret']>0
for branch,year in [('full','2016'),('T2019','2018')]:
 z=v.loc[v.branch.eq(branch)&v.block.eq(year)&v.h.eq(22)&v.k.eq(22)].iloc[0]
 token(z.diagonal-z.model);assert z.model>z.control
 expected=1 if branch=='full' else -1;assert expected*(z.model-z.unbounded)>0
 diff=c.loc[(branch,22,'P22')]-c.loc[(branch,22,'I')];assert diff.market<0 and (diff.personal<0)==(branch=='T2019')
 q=d.loc[d.branch.eq(branch)&d.h.eq(22)&d.k.eq(22)];assert q.other.sum()==(7 if branch=='full' else 10)
 for h in (1,5):
  z1=v.loc[v.block.eq('2016')&v.h.eq(h)&v.k.eq(22)].iloc[0];z2=v.loc[v.block.eq('2018')&v.h.eq(h)&v.k.eq(22)].iloc[0]
  assert (z1.model-z1.diagonal)*(z2.model-z2.diagonal)<0
q=d.loc[d.branch.eq('full')&d.h.eq(22)&d.k.eq(63)];assert q.n_pre.eq(23).all() and q.n_post.min()==0 and q.n_post.max()==21 and p.loc[('full',22),'active']==0
q=d.loc[d.branch.eq('T2019')&d.h.eq(22)&d.k.eq(63)].set_index('ticker');assert p.loc[('T2019',22),'active']==3001
assert set(q[q.changed.gt(0)].index)=={'HYDR','RTKM'} and set(q[q.other.gt(0)].index)=={'HYDR'} and q.other.sum()==2
assert q.loc['LSRG','grid']==69 and q.loc['LSRG','n_post']==0
score=pd.read_csv(ROOT/'krug_553/REZ.csv').set_index(['period','h','pravilo']);old=pd.read_csv(ROOT/'krug_552/REZ.csv').set_index(['period','h','pravilo'])
z=read(553,'DELTA_GROUPS');z=z.loc[z.rule.eq('H553_P22')&z.h.eq(22)]
for period,counts in [('full',dict(year=4,month=39,ticker=8,state=4)),('T2019',dict(ticker=5,month=5,state=2))]:
 q=z[z.period.eq(period)]
 for axis,n in counts.items():assert q.loc[q.axis.eq(axis),'dq'].lt(0).sum()==n
 token(abs(q.loc[q.axis.eq('year'),'dq'].sum()))
q=z[z.period.eq('full')&z.axis.eq('shock')].set_index('key');token(q.loc['many','dq']);token(q.loc['rest','dq'])
q=z[z.period.eq('T2019')&z.axis.eq('shock')];assert q.dq.gt(0).all()
q=z[z.period.eq('T2019')&z.axis.eq('ticker')].set_index('key');token(q.loc['MTLR','dq'])
q=z[z.period.eq('T2019')&z.axis.eq('month')].set_index('key');token(q.loc['2019-12','dq'])
for period in ('full','T2019'):
 for k in (5,22,63):assert score.loc[(period,1,f'H553_P{k}'),'m17']>old.loc[(period,1,'H552_P63'),'m17']
for k in (5,22,63):assert score.loc[('full',5,f'H553_P{k}'),'m17']<old.loc[('full',5,'H552_P63'),'m17'] and score.loc[('full_bez2022',5,f'H553_P{k}'),'m17']>old.loc[('full_bez2022',5,'H552_P63'),'m17']
token(score.loc[('full_bez2022',22,'H553_P22'),'m17']-old.loc[('full_bez2022',22,'H552_P63'),'m17'])
s=read(553,'SUMMARY').set_index(['rule','period','h']);f=s.loc[('H553_P22','full',22)];test=s.loc[('H553_P22','T2019',22)]
assert f.fixed==227 and f.new==68;token(-f.dq);token(test.dq)
for key in ('rmse0','rmse','mae0','mae'):token(f[key])
token(100*(f['mean']/f.mean0-1),2);token(100*(f.lrv/f.lrv0-1),2);token(f.dm0,3);token(f.dm,3)
print('PASS553 ANALIZ all registered early,group,DEEP and DM claims; no new cuts')
